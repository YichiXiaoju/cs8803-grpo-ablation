"""Run a single-GPU PR #5 ablation at the 1B E0 completion-token budget."""

import argparse
import csv
import json
import random
import shutil
import time
from bisect import bisect_right
from pathlib import Path

import torch
import trl
import yaml
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from grpo_ablation.overlong import DEFAULT_CACHE, OverlongShapedReward, completion_token_counts
from grpo_ablation.rewards import first_answer_end
from grpo_ablation.treatments import validate_treatment
from train_ice_grpo import build_splits, latest_complete_checkpoint, reward_func
from gsm8k_split import load_split, write_manifest

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 3_453_024
SPLIT_SHA = "709281297b46dab371e027be973bf7de17d17fbccfbc33c3e5a07607cff31d94"


class BudgetReached(Exception):
    """The final attempted group used the budget without an optimizer update."""


class AttemptLedger:
    def __init__(self, path, target, max_group_tokens=4 * 192):
        self.path = path
        self.target = target
        self.max_group_tokens = max_group_tokens
        self.tokens = 0
        self.rejected_tokens = 0
        self.attempts = 0
        if path.exists():
            with path.open() as handle:
                for line in handle:
                    record = json.loads(line)
                    self._count(record["completion_tokens"], record["accepted"])

    def _count(self, tokens, accepted):
        self.tokens += tokens
        self.attempts += 1
        if not accepted:
            self.rejected_tokens += tokens

    def record(self, step, tokens, accepted):
        if not 4 <= tokens <= self.max_group_tokens:
            raise ValueError(f"Invalid token count for a four-answer group: {tokens}")
        self._count(tokens, accepted)
        entry = {"optimizer_step_before": step, "completion_tokens": tokens,
                 "accepted": accepted, "cumulative_completion_tokens": self.tokens}
        with self.path.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")


class StopOnBudget(TrainerCallback):
    def __init__(self, ledger, deadline):
        self.ledger = ledger
        self.deadline = deadline

    def on_step_end(self, args, state, control, **kwargs):
        if self.ledger.tokens >= self.ledger.target or time.monotonic() >= self.deadline:
            control.should_save = True
            control.should_training_stop = True
        return control


class AblationTrainer(GRPOTrainer):
    def __init__(self, *args, ledger, dynamic_sampling, e0_tokens, shaped=None, groups_per_rollout=1,
                 tail_mask=False, overlong_gate=False, **kwargs):
        super().__init__(*args, **kwargs)
        if self.accelerator.num_processes != 1 or self.args.generation_batch_size != 4 * groups_per_rollout:
            raise ValueError("The rollout protocol requires one process and four completions per sampled prompt.")
        self.groups_per_rollout = groups_per_rollout
        if tail_mask and (groups_per_rollout > 1 or dynamic_sampling):
            raise ValueError("The answer-tail mask is a single-change check on E0.")
        self.tail_mask = tail_mask
        if overlong_gate and (shaped is None or dynamic_sampling or groups_per_rollout > 1):
            raise ValueError("The overlong gate is a single-change check on E0 with the overlong penalty.")
        self.overlong_gate = overlong_gate
        self.ledger = ledger
        self.dynamic_sampling = dynamic_sampling
        self.e0_tokens = e0_tokens
        self.shaped = shaped  # OverlongShapedReward, used to judge groups by correctness

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is None:
            # E0 used a linear 7034-step decay. Its logged token boundaries give
            # the equivalent LR at the same generation budget for each variant.
            def factor(_step):
                e0_step = bisect_right(self.e0_tokens, self.ledger.tokens) - 1
                return max(0.0, 1.0 - e0_step / (len(self.e0_tokens) - 1))

            self.lr_scheduler = LambdaLR(optimizer or self.optimizer, factor)
            self._created_lr_scheduler = True
        return self.lr_scheduler

    def _generate_and_score_completions(self, inputs):
        if not self.model.training:
            return super()._generate_and_score_completions(inputs)
        if self.ledger.tokens >= self.ledger.target:
            raise BudgetReached
        step = self.state.global_step
        groups = [inputs[i:i + 4] for i in range(0, len(inputs), 4)]
        if len(groups) != self.groups_per_rollout or any(
                len(g) != 4 or len({row["prompt"] for row in g}) != 1 for g in groups):
            raise ValueError("A rollout must contain four completions for each of its prompts.")
        if self.groups_per_rollout > 1:
            return self._mini_batch_rollout(inputs, step)
        # Replacement prompts come from the same frozen training split. The
        # attempt number is durable across a Slurm continuation.
        rng = random.Random((self.args.seed << 32) + self.ledger.attempts)
        while True:
            result = super()._generate_and_score_completions(inputs)
            # Count from completion_ids: completion_mask is zeroed for truncated answers when
            # mask_truncated_completions=True, which would undercount attempted tokens.
            tokens = int(completion_token_counts(result["completion_ids"], self.eos_token_id).sum().item())
            if self.shaped is not None:
                # Shaped rewards make advantages nonzero even for all-correct groups; use correctness.
                correct = sum(self.shaped.last_correct)
                informative = 0 < correct < len(self.shaped.last_correct)
            else:
                informative = bool(result["advantages"].ne(0).any().item())
            accepted = not self.dynamic_sampling or informative
            self.ledger.record(step, tokens, accepted)
            if accepted:
                if getattr(self, "overlong_gate", False) and not informative:
                    # Uniform correctness: the shaped rewards differ only by length, so drop the
                    # group's gradient instead of training on the length penalty alone.
                    result["advantages"] = torch.zeros_like(result["advantages"])
                if getattr(self, "tail_mask", False):
                    self._mask_answer_tail(result)
                return result
            if self.ledger.tokens >= self.ledger.target:
                raise BudgetReached
            inputs = [self.train_dataset[rng.randrange(len(self.train_dataset))]] * 4


    def _mask_answer_tail(self, result):
        """Drop the loss on tokens after the first final answer, keeping the next token.

        That next token is where the policy stops (EOS) or continues, so stopping can still be
        learned. Generation, reward and the token budget are unchanged.
        """
        mask = result["completion_mask"]
        kept_before = int(mask.sum().item())
        for row, ids in enumerate(result["completion_ids"].tolist()):
            cut = answer_tail_start(ids, self.processing_class.decode)
            if cut is not None:
                mask[row, cut:] = 0
        metrics = getattr(self, "_metrics", None)
        if metrics is not None:
            metrics["train"]["answer_tail/masked_frac"].append(1 - int(mask.sum().item()) / max(1, kept_before))

    def _mini_batch_rollout(self, inputs, step):
        """DAPO-style rollout: M groups sampled together and spent over M optimizer steps.

        TRL keeps the sampling policy's log-probs, so later mini-batches see ratios away from 1.
        With Dynamic Sampling, groups whose four answers agree are dropped and new prompts are
        sampled until M informative groups are collected, as in DAPO; every attempted group
        still counts toward the token budget.
        """
        m = self.groups_per_rollout
        rng = random.Random((self.args.seed << 32) + self.ledger.attempts)
        kept, batch = [], inputs
        while True:
            result = super()._generate_and_score_completions(batch)
            counts = completion_token_counts(result["completion_ids"], self.eos_token_id)
            for g in range(len(batch) // 4):
                rows = slice(4 * g, 4 * g + 4)
                if self.shaped is not None:
                    # Shaped rewards make advantages nonzero even for all-correct groups.
                    informative = 0 < sum(self.shaped.last_correct[rows]) < 4
                else:
                    informative = bool(result["advantages"][rows].ne(0).any().item())
                accepted = not self.dynamic_sampling or informative
                self.ledger.record(step, int(counts[rows].sum().item()), accepted)
                if accepted:
                    kept.append(_take_rows(result, rows))
            if len(kept) == m:
                break
            if self.ledger.tokens >= self.ledger.target:
                raise BudgetReached
            need = m - len(kept)
            batch = [row for _ in range(need)
                     for row in [self.train_dataset[rng.randrange(len(self.train_dataset))]] * 4]
        merged = _merge_rows(kept, self.pad_token_id)
        # TRL normalizes the DAPO token-level loss by the completion tokens of the whole
        # generation batch, so each of the M optimizer steps would get about 1/M of the usual
        # gradient. Normalize by the average tokens per optimizer step instead.
        total = completion_token_counts(merged["completion_ids"], self.eos_token_id).sum()
        merged["num_items_in_batch"] = total.float() / m
        return merged


def answer_tail_start(ids, decode):
    """First completion position to mask: two past the last token of the first final answer.

    The answer is located in the fully decoded text (the marker pattern needs the end of its
    line, so prefixes can match a truncated number), then mapped to the shortest token prefix
    that covers it. Returns None without a marker or when nothing follows the kept token.
    """
    end = first_answer_end(decode(ids, skip_special_tokens=True))
    if end is None:
        return None
    lo, hi = 1, len(ids)
    while lo < hi:  # shortest prefix whose decoded text reaches the answer's end
        mid = (lo + hi) // 2
        if len(decode(ids[:mid], skip_special_tokens=True)) >= end:
            hi = mid
        else:
            lo = mid + 1
    cut = lo + 1  # keep the token after the answer: the stop-or-continue decision
    return cut if cut < len(ids) else None


def _take_rows(result, rows):
    out = {}
    for key, value in result.items():
        if isinstance(value, torch.Tensor) and value.ndim >= 1:
            out[key] = value[rows]
        elif value is None or (isinstance(value, torch.Tensor) and value.ndim == 0):
            out[key] = value
        else:
            raise ValueError(f"Cannot split rollout field {key!r} of type {type(value).__name__}")
    return out


def _merge_rows(parts, pad_id):
    """Concatenate per-group rollout dicts, padding token dimensions to a common width.

    Prompt tensors are left-padded and completion-side tensors right-padded, as TRL pads them.
    """
    merged = {}
    for key, first in parts[0].items():
        if first is None or (isinstance(first, torch.Tensor) and first.ndim == 0):
            merged[key] = first
            continue
        values = [p[key] for p in parts]
        if first.ndim == 1:
            merged[key] = torch.cat(values)
            continue
        if first.ndim != 2:
            raise ValueError(f"Unexpected rollout field {key!r} with shape {tuple(first.shape)}")
        width = max(v.shape[1] for v in values)
        fill = pad_id if key.endswith("_ids") else 0
        left = key.startswith("prompt")
        merged[key] = torch.cat([
            torch.nn.functional.pad(v, (width - v.shape[1], 0) if left else (0, width - v.shape[1]), value=fill)
            for v in values])
    return merged


def token_curve(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    steps = [int(row["optimizer_step"]) for row in rows]
    counts = [int(row["cumulative_completion_tokens"]) for row in rows]
    if steps != list(range(7035)) or counts[0] != 0 or counts[-1] != BUDGET:
        raise ValueError("The token curve must match the audited E0 run.")
    if any(not 4 <= right - left <= 768 for left, right in zip(counts, counts[1:])):
        raise ValueError("The token curve contains invalid completion counts.")
    return counts


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segment-seconds", type=int, default=52_200)
    parser.add_argument("--smoke", action="store_true", help="Use a small rollout budget for integration validation.")
    parser.add_argument("--seed", type=int, help="Override the training seed (default: the baseline config seed).")
    cli = parser.parse_args()
    if trl.__version__ != "0.28.0":
        raise RuntimeError("This rollout hook requires the PR #5 pin, TRL 0.28.0.")
    cfg = yaml.safe_load((ROOT / "configs/ice_olmo_grpo.yaml").read_text())
    overrides = yaml.safe_load(cli.config.read_text())
    name = overrides["experiment"]
    treatment = validate_treatment(overrides)
    loss, scale, dynamic = overrides["loss_type"], overrides["scale_rewards"], overrides["dynamic_sampling"]
    if cli.seed is not None:
        cfg["seed"] = cli.seed
    if treatment["learning_rate"] is not None:
        cfg["learning_rate"] = treatment["learning_rate"]
    if treatment["max_completion_length"] is not None:
        cfg["max_completion_length"] = treatment["max_completion_length"]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Run inside a BF16-capable ICE GPU allocation.")
    target = 8192 if cli.smoke else BUDGET
    counts = token_curve(ROOT / "configs/e0_completion_tokens.csv")
    deadline = time.monotonic() + cli.segment_seconds
    output = cli.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source, split, split_manifest = load_split(cfg)
    if split_manifest["sha256"] != SPLIT_SHA:
        raise ValueError("The dataset split differs from the audited 1B E0.")
    write_manifest(output / "split_manifest.json", split_manifest)
    train, evaluation = build_splits(source, split)
    manifest = {
        "pr_head": "d958c98ae12383199912ae72f152a90a83c60ecd",
        "baseline_config": {**cfg, "max_steps": 7034},
        "treatment": overrides, "split_sha256": SPLIT_SHA,
        "target_completion_tokens": target, "learning_rate_schedule": "E0 linear schedule mapped to audited token boundaries",
    }
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Output already belongs to a different configuration.")
    write_json(path, manifest)

    trainer_dir = output / "trainer"
    checkpoint = latest_complete_checkpoint(trainer_dir)
    ledger = AttemptLedger(output / "rollout_tokens.jsonl", target,
                           cfg["group_size"] * cfg["max_completion_length"])
    if ledger.attempts and not checkpoint:
        raise RuntimeError("Previous attempts exist without a complete checkpoint. Use a new output directory.")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["model_revision"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    args = GRPOConfig(
        output_dir=str(trainer_dir), run_name=f"olmo-1b-{name}",
        seed=cfg["seed"], max_steps=target // 4 + 1,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        num_generations=cfg["group_size"], max_completion_length=cfg["max_completion_length"],
        temperature=cfg["temperature"], top_p=cfg["top_p"], learning_rate=cfg["learning_rate"],
        beta=cfg["beta"], epsilon=cfg["epsilon"], epsilon_high=treatment["epsilon_high"],
        num_iterations=treatment["num_iterations"], loss_type=loss, scale_rewards=scale,
        steps_per_generation=4 * treatment["groups_per_rollout"],
        mask_truncated_completions=treatment["overlong_filtering"], bf16=True, gradient_checkpointing=True,
        logging_steps=1, save_strategy="steps", save_steps=100, save_total_limit=1,
        report_to="none", remove_unused_columns=False,
        model_init_kwargs={"revision": cfg["model_revision"], "dtype": torch.float32},
    )
    shaped = None
    if treatment["overlong_penalty"]:
        shaped = OverlongShapedReward(reward_func, cfg["max_completion_length"], DEFAULT_CACHE)
    trainer = AblationTrainer(
        model=cfg["model"], reward_funcs=shaped or reward_func, args=args, shaped=shaped,
        train_dataset=train, eval_dataset=evaluation, processing_class=tokenizer,
        callbacks=[StopOnBudget(ledger, deadline)], ledger=ledger,
        dynamic_sampling=dynamic, e0_tokens=counts, groups_per_rollout=treatment["groups_per_rollout"],
        tail_mask=treatment["tail_mask"], overlong_gate=treatment["overlong_gate"],
    )
    try:
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    except BudgetReached:
        # No group crossed into an optimizer update when the last attempt was rejected.
        pass
    finished = ledger.tokens >= target
    if finished:
        trainer.save_model(str(output / "model"))
        # Keep the full training log, then drop the resumable checkpoints (about 17 GB each).
        trainer.state.save_to_json(str(output / "trainer_state-final.json"))
        for stale in trainer_dir.glob("checkpoint-*"):
            shutil.rmtree(stale)
    summary = {
        "experiment": name, "status": "budget_reached" if finished else "continue",
        "optimizer_steps": trainer.state.global_step,
        "target_completion_tokens": target, "attempted_completion_tokens": ledger.tokens,
        "rejected_completion_tokens": ledger.rejected_tokens, "attempted_groups": ledger.attempts,
        "overshoot_completion_tokens": max(0, ledger.tokens - target),
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
