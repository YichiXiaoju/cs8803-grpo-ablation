"""AblationTrainer rollout hook with TRL's generation stubbed out (needs trl, datasets, yaml)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("trl")
pytest.importorskip("datasets")
pytest.importorskip("yaml")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from trl import GRPOTrainer  # noqa: E402
from train_ice_ablation import AblationTrainer, AttemptLedger, BudgetReached  # noqa: E402
from grpo_ablation.overlong import OverlongShapedReward  # noqa: E402

EOS = 7
ROW = {"prompt": "p", "ground_truth": "1"}


def make(tmp_path, monkeypatch, outputs, shaped=None, dynamic=True, target=10**6, groups=1):
    t = AblationTrainer.__new__(AblationTrainer)
    t.groups_per_rollout = groups
    t.pad_token_id = EOS
    t.model = SimpleNamespace(training=True)
    t.accelerator = SimpleNamespace(num_processes=1)
    t.args = SimpleNamespace(seed=42, generation_batch_size=4 * groups)
    t.state = SimpleNamespace(global_step=3)
    t.train_dataset = [dict(prompt=f"q{i}", ground_truth=str(i)) for i in range(20)]
    t.eos_token_id = EOS
    t.ledger = AttemptLedger(tmp_path / "t.jsonl", target)
    t.dynamic_sampling, t.shaped = dynamic, shaped
    queue = iter(outputs)

    def fake(self, inputs):
        out = next(queue)
        if shaped is not None:
            shaped.last_correct = out.pop("correct")
        return out
    monkeypatch.setattr(GRPOTrainer, "_generate_and_score_completions", fake)
    return t


def out(lengths, adv, correct=None, masked=False):
    ids = torch.full((len(lengths), max(lengths)), EOS)
    for i, n in enumerate(lengths):
        ids[i, :n - 1] = 1                      # n tokens including the EOS
    o = {"completion_ids": ids, "completion_mask": torch.zeros_like(ids) if masked else torch.ones_like(ids),
         "advantages": torch.tensor(adv)}
    if correct is not None:
        o["correct"] = correct
    return o


def test_masked_completions_still_count(tmp_path, monkeypatch):
    t = make(tmp_path, monkeypatch, [out([10, 20, 30, 40], [0.0] * 4, masked=True), out([5, 5, 5, 5], [1, -1, 1, -1], masked=True)])
    t._generate_and_score_completions([ROW] * 4)
    assert t.ledger.tokens == 100 + 20 and t.ledger.rejected_tokens == 100 and t.ledger.attempts == 2


def test_overlong_arm_judges_group_by_correctness(tmp_path, monkeypatch):
    shaped = OverlongShapedReward(lambda c, ground_truth: [], 192, 40)
    # all-correct group: shaped rewards differ so advantages are nonzero, but there is no learning signal
    outputs = [out([100, 172, 100, 100], [0.7, -1.5, 0.4, 0.4], correct=[1.0] * 4),
               out([100] * 4, [1, -1, 1, -1], correct=[1.0, 0.0, 1.0, 0.0])]
    t = make(tmp_path, monkeypatch, outputs, shaped=shaped)
    res = t._generate_and_score_completions([ROW] * 4)
    assert t.ledger.attempts == 2 and t.ledger.rejected_tokens == 472
    assert res["advantages"].tolist() == [1, -1, 1, -1]


def test_plain_dynamic_sampling_uses_advantages(tmp_path, monkeypatch):
    t = make(tmp_path, monkeypatch, [out([9] * 4, [0.0] * 4), out([9] * 4, [1, -1, 1, -1])])
    t._generate_and_score_completions([ROW] * 4)
    assert t.ledger.attempts == 2


def test_disabled_dynamic_sampling_accepts_first_group(tmp_path, monkeypatch):
    t = make(tmp_path, monkeypatch, [out([9] * 4, [0.0] * 4)], dynamic=False)
    t._generate_and_score_completions([ROW] * 4)
    assert t.ledger.attempts == 1 and t.ledger.rejected_tokens == 0


def test_budget_stops_rejection_loop(tmp_path, monkeypatch):
    t = make(tmp_path, monkeypatch, [out([100] * 4, [0.0] * 4)], target=300)
    with pytest.raises(BudgetReached):
        t._generate_and_score_completions([ROW] * 4)
        t._generate_and_score_completions([ROW] * 4)


def test_ledger_group_cap_follows_length_cap(tmp_path):
    default = AttemptLedger(tmp_path / "a.jsonl", 10**6)
    with pytest.raises(ValueError):
        default.record(0, 806, True)
    long_cap = AttemptLedger(tmp_path / "b.jsonl", 10**6, max_group_tokens=4 * 512)
    long_cap.record(0, 806, True)
    long_cap.record(1, 2048, True)
    assert long_cap.tokens == 2854
    with pytest.raises(ValueError):
        long_cap.record(2, 2049, True)


def test_mini_batch_rollout_records_each_group_once(tmp_path, monkeypatch):
    rows = [dict(prompt=f"q{g}", ground_truth="1") for g in range(3) for _ in range(4)]
    lengths = [10] * 4 + [20] * 4 + [30] * 4
    t = make(tmp_path, monkeypatch, [out(lengths, [0.0] * 12)], dynamic=False, groups=3)
    res = t._generate_and_score_completions(rows)
    assert res["completion_ids"].shape[0] == 12
    assert t.ledger.attempts == 3 and t.ledger.tokens == 40 + 80 + 120 and t.ledger.rejected_tokens == 0
    # Zero-advantage groups are still trained on: this schedule never resamples.


def test_mini_batch_rollout_checks_group_layout(tmp_path, monkeypatch):
    t = make(tmp_path, monkeypatch, [], dynamic=False, groups=2)
    with pytest.raises(ValueError):
        t._generate_and_score_completions([ROW] * 4)  # one group where two were sampled
    mixed = [dict(prompt=f"q{i % 2}", ground_truth="1") for i in range(8)]
    with pytest.raises(ValueError):
        t._generate_and_score_completions(mixed)  # prompts are not in blocks of four


def test_mini_batch_dynamic_sampling_refills_informative_groups(tmp_path, monkeypatch):
    rows = [dict(prompt=f"q{g}", ground_truth="1") for g in range(2) for _ in range(4)]
    first = out([10] * 4 + [20] * 4, [1, -1, 1, -1] + [0.0] * 4)   # group 2 has no signal
    refill = out([30] * 4, [-1, 1, -1, 1])                          # wider: forces padding
    t = make(tmp_path, monkeypatch, [first, refill], dynamic=True, groups=2)
    res = t._generate_and_score_completions(rows)
    assert t.ledger.attempts == 3 and t.ledger.rejected_tokens == 80
    assert t.ledger.tokens == 40 + 80 + 120
    assert res["completion_ids"].shape == (8, 30)
    assert res["advantages"].tolist() == [1, -1, 1, -1, -1, 1, -1, 1]
    # Right padding keeps the first group's ten tokens in front, then EOS padding.
    assert res["completion_ids"][0, :9].tolist() == [1] * 9 and res["completion_ids"][0, 9:].eq(EOS).all()
    # The DAPO normalizer is the average completion tokens per optimizer step.
    assert res["num_items_in_batch"].item() == (40 + 120) / 2


def test_mini_batch_overlong_arm_judges_groups_by_correctness(tmp_path, monkeypatch):
    shaped = OverlongShapedReward(lambda c, ground_truth: [], 192, 40)
    rows = [dict(prompt=f"q{g}", ground_truth="1") for g in range(2) for _ in range(4)]
    first = out([100] * 8, [0.7, -1.5, 0.4, 0.4, 1, -1, 1, -1], correct=[1.0] * 4 + [1.0, 0.0, 1.0, 0.0])
    refill = out([50] * 4, [1, -1, 1, -1], correct=[0.0, 1.0, 0.0, 1.0])
    t = make(tmp_path, monkeypatch, [first, refill], shaped=shaped, groups=2)
    res = t._generate_and_score_completions(rows)
    assert t.ledger.attempts == 3 and t.ledger.rejected_tokens == 400
    assert res["advantages"].tolist() == [1, -1, 1, -1, 1, -1, 1, -1]


def test_merge_pads_prompts_left_and_completions_right():
    from train_ice_ablation import _merge_rows
    a = {"prompt_ids": torch.tensor([[5, 6]]), "completion_ids": torch.tensor([[1, 2, 3]]),
         "old_per_token_logps": torch.tensor([[0.5, 0.5, 0.5]]), "num_items_in_batch": torch.tensor(3)}
    b = {"prompt_ids": torch.tensor([[4, 5, 6]]), "completion_ids": torch.tensor([[1]]),
         "old_per_token_logps": torch.tensor([[0.5]]), "num_items_in_batch": torch.tensor(1)}
    m = _merge_rows([a, b], pad_id=0)
    assert m["prompt_ids"].tolist() == [[0, 5, 6], [4, 5, 6]]
    assert m["completion_ids"].tolist() == [[1, 2, 3], [1, 0, 0]]
    assert m["old_per_token_logps"].tolist() == [[0.5, 0.5, 0.5], [0.5, 0.0, 0.0]]


VOCAB = ["Sol: ", "2+3=5", "\nFinal answer: ", "1", "2", "\n", "Question: x", "<eos>", "\nFinal answer: 9", "!"]
assert VOCAB[EOS] == "<eos>"


def fake_decode(ids, skip_special_tokens=True):
    return "".join(VOCAB[i] for i in ids if not (skip_special_tokens and i == EOS))


def test_answer_tail_start_covers_multi_token_numbers():
    from train_ice_ablation import answer_tail_start
    ids = [0, 1, 2, 3, 4, 5, 6, 8, 9]
    # "Final answer: 1" alone would match at a prefix end; the cut must wait for "2".
    assert answer_tail_start(ids, fake_decode) == 6          # keep "\n" (index 5), mask from "Question"
    assert answer_tail_start([0, 1, 2, 3, 4], fake_decode) is None   # nothing after the answer
    assert answer_tail_start([0, 1, 2, 3, 4, 5], fake_decode) is None  # only the decision token follows
    assert answer_tail_start([0, 1, 6], fake_decode) is None          # no marker


def test_tail_mask_keeps_the_stop_decision_token(tmp_path, monkeypatch):
    ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 8, 9], [0, 1, 2, 3, 4, EOS, EOS, EOS, EOS]])
    o = {"completion_ids": ids, "completion_mask": (ids != EOS).long(), "advantages": torch.tensor([1.0, -1.0])}
    t = make(tmp_path, monkeypatch, [o], dynamic=False)
    t.tail_mask, t.processing_class = True, SimpleNamespace(decode=fake_decode)
    t._metrics = {"train": __import__("collections").defaultdict(list)}
    res = t._generate_and_score_completions([ROW] * 4)
    assert res["completion_mask"][0].tolist() == [1, 1, 1, 1, 1, 1, 0, 0, 0]
    assert res["completion_mask"][1].tolist() == [1, 1, 1, 1, 1, 0, 0, 0, 0]  # EOS follows: untouched
    assert round(t._metrics["train"]["answer_tail/masked_frac"][0], 4) == round(3 / 14, 4)


def test_overlong_gate_zeroes_length_only_groups(tmp_path, monkeypatch):
    shaped = OverlongShapedReward(lambda c, ground_truth: [], 192, 40)
    # All wrong, different lengths: shaped advantages are nonzero but carry only the penalty.
    length_only = out([20, 192, 20, 192], [0.9, -0.9, 0.9, -0.9], correct=[0.0] * 4)
    mixed = out([20, 192, 20, 192], [1.2, -1.2, 0.3, -0.3], correct=[1.0, 0.0, 0.0, 1.0])
    t = make(tmp_path, monkeypatch, [length_only, mixed], shaped=shaped, dynamic=False)
    t.overlong_gate = True
    assert t._generate_and_score_completions([ROW] * 4)["advantages"].tolist() == [0.0] * 4
    assert t._generate_and_score_completions([ROW] * 4)["advantages"].tolist() == pytest.approx([1.2, -1.2, 0.3, -0.3])
    assert t.ledger.attempts == 2 and t.ledger.rejected_tokens == 0  # both groups still count
