"""Tabulate and plot every 1B ablation run from an unpacked collect_ice_1b_results.sh archive.

    python scripts/analyze_ice_1b_results.py --collection <dir> --output studies/ice_1b_ablation/results

Writes runs.csv (one row per run and split), arms.csv (mean and spread over seeds),
claims.csv / claims.md (each paper's claim next to the matching measurement here)
and PNG figures. Runs whose files are missing are skipped, so the script can be
re-run as new results arrive. Run with PYTHONPATH=src.
"""

import argparse
import csv
import json
import math
import re
import statistics as st
from decimal import Decimal
from pathlib import Path

from grpo_ablation.rewards import extract_first_number, text_after_first_answer

RUN = re.compile(r"^(?P<arm>E\dC?|base)(?P<variant>-K2|-L512|-MB16)?(?:-s(?P<seed>\d+))?$")
LOCKED_IN_PCT = 90  # validation truncation above this = answer, then repeat until the cap
TREATMENT = {
    "base": "untrained model",
    "E0": "GRPO baseline",
    "E1": "fixed length denominator",
    "E2": "no reward std scaling",
    "E3": "E1 + E2 (Dr. GRPO core)",
    "E4C": "K reused updates with symmetric clip (control)",
    "E4": "K reused updates + Clip-Higher",
    "E5": "Dynamic Sampling",
    "E6": "E4 + Dynamic Sampling",
    "E7": "token-level loss mean",
    "E8": "DAPO-style full recipe",
}
# The archived seed-42 E0 was trained by scripts/train_ice_grpo.py, which kept no run summary here.
E0_ARCHIVED = {"optimizer_steps": 7034, "attempted_completion_tokens": 3_453_024,
               "rejected_completion_tokens": 0, "attempted_groups": 7034}
FINAL_ANSWER = re.compile(r"(?:final\s+answer|answer\s+is)\s*[:=]?", re.IGNORECASE)


def parse_run(name):
    m = RUN.match(name)
    if not m:
        return None
    return {"run": name, "arm": m["arm"], "variant": (m["variant"] or "").lstrip("-"),
            "seed": int(m["seed"] or 42)}


def label(info):
    return info["arm"] + (f"-{info['variant']}" if info["variant"] else "")


def repeated(text):
    """True when one non-empty line appears at least three times (answer looping)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return bool(lines) and max(lines.count(line) for line in set(lines)) >= 3


def eval_metrics(path):
    data = json.loads(path.read_text())
    summary, groups = data["summary"], data["groups"]
    completions = [c for g in groups for c in g["completions"]]
    n = len(completions)
    right = [c for c in completions if c["reward"] > 0]
    wrong = [c for c in completions if c["reward"] <= 0]
    first_correct = sum(extract_first_number(c["response"]) == Decimal(g["truth"])
                        for g in groups for c in g["completions"])
    mean_tokens = lambda xs: st.mean(c["generated_tokens"] for c in xs) if xs else None  # noqa: E731
    # Share of each answered response that comes after its first final answer. Token counts are
    # estimated from that character share, since the records keep text and a total token count.
    tails = []
    for c in completions:
        tail = text_after_first_answer(c["response"])
        if tail is not None:
            share = len(tail.strip()) / max(1, len(c["response"]))
            tails.append((share, share * c["generated_tokens"]))
    return {
        "questions": len(groups),
        "accuracy_pct": 100 * summary["completion_accuracy"],
        "first_sample_accuracy_pct": 100 * summary["first_sample_accuracy"],
        "pass_at_4_pct": 100 * summary["pass_at_4"],
        "parse_rate_pct": 100 * summary["parse_rate"],
        "truncation_rate_pct": 100 * summary["truncation_rate"],
        "mean_generated_tokens": sum(c["generated_tokens"] for c in completions) / n,
        "repetition_rate_pct": 100 * sum(repeated(c["response"]) for c in completions) / n,
        "multiple_answer_markers_pct": 100 * sum(len(FINAL_ANSWER.findall(c["response"])) > 1
                                                 for c in completions) / n,
        "first_marker_accuracy_pct": 100 * first_correct / n,
        "stopped_with_eos_pct": 100 * sum(c["finish_reason"] != "length" for c in completions) / n,
        "text_after_answer_pct": 100 * st.mean(t[0] for t in tails) if tails else None,
        "approx_tokens_after_answer": st.mean(t[1] for t in tails) if tails else None,
        "correct_mean_tokens": mean_tokens(right),
        "wrong_mean_tokens": mean_tokens(wrong),
        "wrong_truncation_pct": 100 * sum(c["finish_reason"] == "length" for c in wrong) / len(wrong)
        if wrong else None,
        "max_new_tokens": data["manifest"].get("max_new_tokens"),
    }


def training_metrics(run_dir, info):
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
    elif info["run"] == "E0":
        summary = dict(E0_ARCHIVED, status="budget_reached")
    else:
        return {}
    out = {
        "status": summary.get("status"),
        "optimizer_steps": summary.get("optimizer_steps"),
        "attempted_groups": summary.get("attempted_groups"),
        "attempted_completion_tokens": summary.get("attempted_completion_tokens"),
        "rejected_completion_tokens": summary.get("rejected_completion_tokens"),
    }
    tokens, rejected = out["attempted_completion_tokens"], out["rejected_completion_tokens"]
    if tokens and rejected is not None:
        out["rejected_token_pct"] = 100 * rejected / tokens
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        treatment = json.loads(manifest_path.read_text())["treatment"]
        out["num_iterations"] = treatment.get("num_iterations", 1)
        out["learning_rate"] = treatment.get("learning_rate", 1e-6)
        out["max_completion_length"] = treatment.get("max_completion_length", 192)
    history = load_history(run_dir)
    if history:
        out["train_hours"] = sum(x.get("step_time", 0) for x in history) / 3600
        tail = history[-max(1, len(history) // 10):]
        # Generation metrics appear only on steps that sampled (every 16th step under MB16).
        mean_of = lambda key: st.mean(v) if (v := [x[key] for x in tail if key in x]) else None  # noqa: E731
        out["final_train_reward"] = mean_of("reward")
        out["final_train_clipped_ratio"] = mean_of("completions/clipped_ratio")
        # Tokens whose importance ratio left the clip range. Clip-Higher can only change a run
        # if this is nonzero: with one update per rollout the ratio is exactly 1.
        for name, key in (("region", "clip_ratio/region_mean"), ("high", "clip_ratio/high_mean"),
                          ("low", "clip_ratio/low_mean")):
            vals = [x[key] for x in history if key in x]
            out[f"clipped_tokens_{name}_pct"] = 100 * st.mean(vals) if vals else None
        vals = [x["clip_ratio/region_mean"] for x in history if "clip_ratio/region_mean" in x]
        out["steps_with_clipping_pct"] = 100 * sum(v > 0 for v in vals) / len(vals) if vals else None
        head = history[:max(1, len(history) // 10)]
        for name, part in (("start", head), ("end", tail)):
            # Share of sampled groups whose four rewards are identical (no GRPO gradient).
            # Under Dynamic Sampling this averages every attempted group, rejected ones included.
            zero = [x["frac_reward_zero_std"] for x in part if "frac_reward_zero_std" in x]
            ent = [x["entropy"] for x in part if "entropy" in x]
            out[f"zero_std_groups_pct_{name}"] = 100 * st.mean(zero) if zero else None
            out[f"entropy_{name}"] = st.mean(ent) if ent else None
    return out


def load_history(run_dir):
    path = run_dir / "trainer_state-final.json"
    if not path.exists():
        return []
    return [x for x in json.loads(path.read_text())["log_history"] if "loss" in x]


def complete(path):
    """An evaluation file is written as it goes; use it only once every question is in."""
    data = json.loads(path.read_text())
    return len(data["groups"]) == len(data["manifest"]["indices"])


def collect(root):
    names = {p.name.rsplit(f"-{split}.json", 1)[0]
             for split in ("validation", "test") for p in (root / split).glob(f"*-{split}.json")}
    names |= {p.name for p in (root / "runs").glob("*") if p.is_dir()}
    rows = []
    for name in sorted(names):
        info = parse_run(name)
        if info is None:
            continue
        train = training_metrics(root / "runs" / name, info)
        for split in ("validation", "test"):
            path = root / split / f"{name}-{split}.json"
            if path.exists() and not complete(path):
                print(f"skipping {path.name}: evaluation still running")
                continue
            if path.exists():
                rows.append({**info, "label": label(info), "treatment": TREATMENT[info["arm"]],
                             "split": split, **eval_metrics(path), **train})
    return rows


def aggregate(rows):
    keys = ("accuracy_pct", "first_marker_accuracy_pct", "pass_at_4_pct", "truncation_rate_pct",
            "mean_generated_tokens", "correct_mean_tokens", "wrong_mean_tokens", "repetition_rate_pct",
            "text_after_answer_pct", "approx_tokens_after_answer",
            "optimizer_steps", "rejected_token_pct", "zero_std_groups_pct_start",
            "zero_std_groups_pct_end", "entropy_start", "entropy_end", "clipped_tokens_region_pct",
            "clipped_tokens_high_pct", "steps_with_clipping_pct", "train_hours")
    groups = {}
    for row in rows:
        groups.setdefault((row["label"], row["split"]), []).append(row)
    out = []
    for (name, split), members in sorted(groups.items()):
        agg = {"label": name, "split": split, "treatment": members[0]["treatment"],
               "seeds": " ".join(str(m["seed"]) for m in sorted(members, key=lambda m: m["seed"])),
               "n_seeds": len(members)}
        for key in keys:
            values = [m[key] for m in members if m.get(key) is not None]
            if values:
                agg[f"{key}_mean"] = st.mean(values)
                agg[f"{key}_sd"] = st.stdev(values) if len(values) > 1 else math.nan
                agg[f"{key}_min"], agg[f"{key}_max"] = min(values), max(values)
        agg["locked_in_seeds"] = sum((m.get("truncation_rate_pct") or 0) > LOCKED_IN_PCT for m in members)
        out.append(agg)
    return out


def _paired(rows, base, arm, key, split="validation"):
    """Per-seed values of base and arm on the seeds both have.

    A (start, end) key pair compares one arm with itself early and late in training.
    """
    base_key, arm_key = key if isinstance(key, tuple) else (key, key)
    pick = lambda name, k: {r["seed"]: r.get(k) for r in rows  # noqa: E731
                            if r["label"] == name and r["split"] == split and r.get(k) is not None}
    a, b = pick(base, base_key), pick(arm, arm_key)
    seeds = sorted(set(a) & set(b))
    return seeds, [a[s] for s in seeds], [b[s] for s in seeds]


def _num(v):
    return f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"


def _signed(v):
    return ("+" if v >= 0 else "") + _num(v)


# Roles: what the paper sets out to show ("main claim") vs. the reason it gives for why a
# component should work ("mechanism"); "our check" rows test our own setup, not a paper.
MAIN, KEEP, MECH, MINOR, OURS = ("main claim", "main claim: accuracy should not drop", "mechanism",
                                 "secondary claim", "our check")
# Roles follow the papers' own wording: DAPO Sec. 4.2 says the token-level loss "brings less
# performance improvement" but "enhances training stability"; Dr. GRPO's abstract claims better
# token efficiency "while maintaining reasoning performance".
# (paper, role, claim, baseline arm, treatment arm, metric, what the metric shows)
CLAIMS = [
    ("Dr. GRPO", MAIN, "Per-response length normalization makes wrong answers grow longer",
     "E0", "E1", "wrong_mean_tokens", "mean tokens of wrong answers"),
    ("Dr. GRPO", MAIN, "Per-response length normalization makes wrong answers grow longer",
     "E0", "E3", "wrong_mean_tokens", "mean tokens of wrong answers"),
    ("Dr. GRPO", KEEP, "Dividing by the group reward std biases training; removing it is safe",
     "E0", "E2", "accuracy_pct", "accuracy (%)"),
    ("Dr. GRPO", KEEP, "The unbiased objective (E1 + E2) keeps GRPO's accuracy",
     "E0", "E3", "accuracy_pct", "accuracy (%)"),
    ("DAPO", MECH, "Many groups have identical rewards and give no gradient",
     "E0", "E0", ("zero_std_groups_pct_start", "zero_std_groups_pct_end"),
     "groups with identical rewards (%), first vs last 10% of training"),
    ("DAPO", MAIN, "Dynamic Sampling (drop those groups, resample) improves accuracy",
     "E0", "E5", "accuracy_pct", "accuracy (%)"),
    ("DAPO", MECH, "Policy entropy collapses during GRPO training",
     "E0", "E0", ("entropy_start", "entropy_end"), "token entropy, first vs last 10% of training"),
    ("DAPO", MECH, "Clip-Higher needs ratios that reach the clip bounds (reuse, K=2)",
     "E4C-K2", "E4-K2", "clipped_tokens_region_pct", "tokens outside the clip range (%)"),
    ("DAPO", MECH, "Clip-Higher keeps entropy up",
     "E4C-K2", "E4-K2", "entropy_end", "token entropy, last 10% of training"),
    ("DAPO", MAIN, "Clip-Higher improves accuracy",
     "E4C-K2", "E4-K2", "accuracy_pct", "accuracy (%)"),
    ("DAPO", MECH, "Clip-Higher needs ratios that reach the clip bounds (DAPO's mini-batch schedule)",
     "E4C-MB16", "E4-MB16", "clipped_tokens_region_pct", "tokens outside the clip range (%)"),
    ("DAPO", MECH, "Clip-Higher keeps entropy up (DAPO's mini-batch schedule)",
     "E4C-MB16", "E4-MB16", "entropy_end", "token entropy, last 10% of training"),
    ("DAPO", MAIN, "Clip-Higher improves accuracy (DAPO's mini-batch schedule)",
     "E4C-MB16", "E4-MB16", "accuracy_pct", "accuracy (%)"),
    ("DAPO", MAIN, "Token-level loss mean prevents unhealthy length growth",
     "E0", "E7", "truncation_rate_pct", "answers cut off at the cap (%)"),
    ("DAPO", MINOR, "Token-level loss mean improves accuracy (paper: +1 on AIME)",
     "E0", "E7", "accuracy_pct", "accuracy (%)"),
    ("DAPO", MAIN, "The combined recipe beats GRPO",
     "E0", "E8-K2", "accuracy_pct", "accuracy (%)"),
    ("DAPO", MAIN, "The combined recipe beats GRPO (DAPO's mini-batch schedule)",
     "E0", "E8-MB16", "accuracy_pct", "accuracy (%)"),
    ("Length cap", OURS, "Lock-in at the cap is caused by the 192-token limit",
     "E0", "E0-L512", "truncation_rate_pct", "answers cut off at the cap (%)"),
    ("Length cap", OURS, "Token-level mean behaves differently with room for longer answers",
     "E7", "E7-L512", "accuracy_pct", "accuracy (%)"),
]


def claims(rows):
    """One row per claim: baseline and treatment values on shared seeds, and their difference.

    Rows with a (start, end) metric compare one arm early and late in training. No verdict is
    computed: with three seeds the reader should look at the per-seed numbers.
    """
    out = []
    for paper, role, claim, base, arm, key, metric in CLAIMS:
        seeds, b, a = _paired(rows, base, arm, key)
        if not seeds:
            continue
        diffs = [x - y for x, y in zip(a, b)]
        out.append({
            "paper": paper, "role": role, "claim": claim,
            "comparison": f"{arm}, start → end" if isinstance(key, tuple) else f"{arm} vs {base}",
            "metric": metric, "seeds": " ".join(map(str, seeds)),
            "baseline_mean": st.mean(b), "baseline_per_seed": " / ".join(_num(v) for v in b),
            "treatment_mean": st.mean(a), "treatment_per_seed": " / ".join(_num(v) for v in a),
            "diff_mean": st.mean(diffs), "diff_per_seed": " / ".join(_signed(d) for d in diffs),
            "seeds_with_positive_diff": f"{sum(d > 0 for d in diffs)}/{len(diffs)}",
        })
    return out


# DAPO adds its components one after another (its Table 1). These ladders do the same with our
# multi-update arms, once per update schedule. Each rung adds the components named to the one above.
LADDERS = {
    "reuse, K=2, peak LR 5e-7": [
        ("E4C-K2", "GRPO with two updates per rollout (control)"), ("E4-K2", "+ Clip-Higher"),
        ("E6-K2", "+ Dynamic Sampling"), ("E8-K2", "+ token-level mean, overlong filtering and penalty")],
    "16 mini-batches, peak LR 1e-6": [
        ("E4C-MB16", "GRPO with 16 mini-batches per rollout (control)"), ("E4-MB16", "+ Clip-Higher"),
        ("E6-MB16", "+ Dynamic Sampling"), ("E8-MB16", "+ token-level mean, overlong filtering and penalty")],
}


def ladders(rows):
    out = []
    for schedule, rungs in LADDERS.items():
        previous = {}
        for arm, adds in rungs:
            row = {"schedule": schedule, "arm": arm, "adds": adds}
            for split in ("validation", "test"):
                accs = {r["seed"]: r["accuracy_pct"] for r in rows if r["label"] == arm and r["split"] == split}
                if not accs:
                    continue
                row[f"{split}_mean"] = st.mean(accs.values())
                row[f"{split}_seeds"] = " ".join(map(str, sorted(accs)))
                before = previous.get(split, {})
                shared = sorted(set(accs) & set(before))
                if shared:  # change from the rung above, on the seeds both have
                    row[f"{split}_step_change"] = st.mean(accs[s] - before[s] for s in shared)
                previous[split] = accs
            out.append(row)
    return out


def write_ladders_md(path, rows):
    lines = ["Accuracy (%) as DAPO-style components are added one after another, per update schedule. "
             "Step change is measured on the seeds both rungs have; a missing value means the run "
             "has not finished.", ""]
    for schedule in LADDERS:
        lines += [f"**{schedule}**", "",
                  "| Arm | Adds | Validation (seeds) | Step change | Test (seeds) | Step change |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for r in (r for r in rows if r["schedule"] == schedule):
            cell = lambda split: (f"{r[split + '_mean']:.1f} ({r[split + '_seeds']})"  # noqa: E731
                                  if split + "_mean" in r else "—")
            step = lambda split: (_signed(r[split + "_step_change"])  # noqa: E731
                                  if split + "_step_change" in r else "—")
            lines.append(f"| {r['arm']} | {r['adds']} | {cell('validation')} | {step('validation')} | "
                         f"{cell('test')} | {step('test')} |")
        lines.append("")
    path.write_text("\n".join(lines))


def write_claims_md(path, rows):
    lines = ["| Paper | Role | Claim | Comparison (seeds) | Metric | Baseline / start | Treatment / end "
             "| Difference |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['paper']} | {r['role']} | {r['claim']} | {r['comparison']} ({r['seeds']}) | "
                     f"{r['metric']} | "
                     f"{_num(r['baseline_mean'])} ({r['baseline_per_seed']}) | "
                     f"{_num(r['treatment_mean'])} ({r['treatment_per_seed']}) | "
                     f"{_signed(r['diff_mean'])} ({r['diff_per_seed']}) |")
    path.write_text("Validation split. Values are means over the seeds both sides have; per-seed values "
                    "in brackets. Training-curve metrics need a training log, which seed-42 E0 lacks.\n\n"
                    "Role: *main claim* is what the paper sets out to show (for DAPO, accuracy; for Dr. GRPO, "
                    "shorter wrong answers with accuracy kept); *mechanism* is the paper's reason why a "
                    "component should work; *our check* tests our own setup.\n\n"
                    + "\n".join(lines) + "\n")


def write_csv(path, rows):
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})


# Plotting: light surface, fixed categorical order (first three slots are all-pairs safe).
SURFACE, INK, MUTED, FAINT, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e9e8e4"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SEED_COLOR = {42: SERIES[0], 43: SERIES[1], 44: SERIES[2]}
SEED_OFFSET = {42: -0.16, 43: 0.0, 44: 0.16}
SECTIONS = [
    ("Untrained", ["base"]),
    ("Baseline", ["E0"]),
    ("Dr. GRPO", ["E1", "E2", "E3"]),
    ("DAPO, one change", ["E5", "E7"]),
    ("DAPO, reused rollouts", ["E4C", "E4", "E4C-K2", "E4-K2", "E6", "E6-K2", "E8", "E8-K2"]),
    ("DAPO, mini-batch rollouts", ["E4C-MB16", "E4-MB16", "E6-MB16", "E8-MB16"]),
    ("192 → 512-token cap", ["E0-L512", "E7-L512"]),
]
SHORT = {
    "base": "OLMo 2 1B, no training", "E0": "GRPO baseline", "E1": "fixed length denominator", "E2": "no std scaling",
    "E3": "Dr. GRPO core (E1+E2)", "E5": "Dynamic Sampling", "E7": "token-level mean",
    "E4C": "K=4 control", "E4": "K=4 + Clip-Higher", "E4C-K2": "K=2 control",
    "E4-K2": "K=2 + Clip-Higher", "E4C-MB16": "16 mini-batches, control",
    "E4-MB16": "16 mini-batches + Clip-Higher", "E6-MB16": "16 mini-batches + Clip-Higher + DS",
    "E8-MB16": "DAPO-style, 16 mini-batches", "E6": "K=4 + Clip-Higher + DS", "E6-K2": "K=2 + Clip-Higher + DS",
    "E8": "DAPO-style, K=4", "E8-K2": "DAPO-style, K=2", "E0-L512": "GRPO, 512 cap",
    "E7-L512": "token-level mean, 512 cap",
}


def _rc():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.major.size": 0, "ytick.major.size": 0, "lines.solid_capstyle": "round",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "legend.frameon": False, "legend.fontsize": 8.5,
    })


def style(ax, title=None, ylabel=None, grid="y"):
    if title:
        ax.set_title(title, color=INK, loc="left", pad=8, fontweight="medium")
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def header(fig, title, subtitle):
    """Title and subtitle at fixed inch offsets from the top, whatever the figure height."""
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.10 / h, title, ha="left", va="top", fontsize=12, color=INK, fontweight="bold")
    fig.text(0.012, 1 - 0.38 / h, subtitle, ha="left", va="top", fontsize=9, color=MUTED)
    return 1 - 0.68 / h  # top of the plotting area


def binned(history, key, bins=40, x_key=None):
    """Average `key` in equal bins of training progress.

    Progress is the log index, or with x_key the share of that cumulative counter's final value
    (num_tokens counts every generation, so Dynamic Sampling's rejected groups move it too).
    """
    if x_key:
        total = max((x[x_key] for x in history if x.get(x_key) is not None), default=0)
        if not total:
            return [], []
        pts = [(x[x_key] / total, x[key]) for x in history
               if x.get(key) is not None and x.get(x_key) is not None]
        xs, ys = [], []
        for b in range(bins):
            vals = [v for f, v in pts if b / bins <= f < (b + 1) / bins or (b == bins - 1 and f == 1)]
            if vals:
                xs.append(100 * (b + 0.5) / bins)
                ys.append(sum(vals) / len(vals))
        return xs, ys
    pts = [(i, x[key]) for i, x in enumerate(history) if x.get(key) is not None]
    if not pts:
        return [], []
    n = len(history)
    xs, ys = [], []
    for b in range(bins):
        lo, hi = b * n / bins, (b + 1) * n / bins
        vals = [v for i, v in pts if lo <= i < hi]
        if vals:
            xs.append(100 * (lo + hi) / 2 / n)
            ys.append(sum(vals) / len(vals))
    return xs, ys


def plot_curves(root, out, panels, key, ylabel, filename, title, subtitle, scale=1.0, ylim=None,
                x_key=None, xlabel="training progress"):
    import matplotlib.pyplot as plt
    _rc()
    fig, axes = plt.subplots(1, len(panels), figsize=(2.75 * len(panels) + 0.4, 3.4), sharey=True,
                             squeeze=False)
    axes = axes[0]
    drawn = False
    for ax, (panel, runs) in zip(axes, panels):
        style(ax, panel, ylabel if ax is axes[0] else None)
        by_seed = len({parse_run(r)["arm"] + parse_run(r)["variant"] for r in runs}) == 1
        for i, run in enumerate(runs):
            info = parse_run(run)
            xs, ys = binned(load_history(root / "runs" / run), key, x_key=x_key)
            if not xs:
                continue
            color = SEED_COLOR.get(info["seed"], SERIES[3]) if by_seed else SERIES[i % len(SERIES)]
            name = f"seed {info['seed']}" if by_seed else label(info)
            ys = [y * scale for y in ys]
            ax.plot(xs, ys, color=color, linewidth=1.8, label=name, solid_joinstyle="round")
            ax.scatter(xs[-1:], ys[-1:], s=22, color=color, edgecolors=SURFACE, linewidths=1.5, zorder=3)
            drawn = True
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xlabel(xlabel)
        ax.legend(loc="best", handlelength=1.2)
    if drawn:
        top = header(fig, title, subtitle)
        fig.tight_layout(rect=(0, 0, 1, top), w_pad=1.6)
        fig.savefig(out / filename, dpi=220)
    plt.close(fig)


def plot_accuracy(rows, out, split):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _rc()
    rows = [r for r in rows if r["split"] == split]
    if not rows:
        return
    present = {r["label"] for r in rows}
    layout, y, ticks = [], 0, []
    for section, names in SECTIONS:
        names = [n for n in names if n in present]
        if not names:
            continue
        layout.append(("section", section, y))
        y += 0.9
        for n in names:
            layout.append(("arm", n, y))
            ticks.append((y, f"{n}  {SHORT.get(n, '')}"))
            y += 1
        y += 0.35
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * y + 1.3))
    style(ax, grid="x")
    e0 = [r["accuracy_pct"] for r in rows if r["label"] == "E0"]
    if e0:
        ref = st.mean(e0)
        ax.axvline(ref, color=FAINT, linewidth=1, zorder=1)
        ax.text(ref + 0.8, -0.45, f"E0 mean {ref:.1f}", ha="left", va="center", fontsize=8, color=MUTED)
    for kind, name, yy in layout:
        if kind == "section":
            ax.text(-0.02, yy, name.upper(), ha="right", va="center", fontsize=7.5, color=FAINT,
                    fontweight="bold", transform=ax.get_yaxis_transform())
            continue
        vals = sorted((r["seed"], r["accuracy_pct"]) for r in rows if r["label"] == name)
        accs = [v for _, v in vals]
        if len(accs) > 1:
            ax.hlines(yy, min(accs), max(accs), color="#d6d5d0", linewidth=7, zorder=2, capstyle="round")
        for seed, v in vals:
            ax.scatter(v, yy, s=46, color=SEED_COLOR.get(seed, SERIES[3]), edgecolors=SURFACE,
                       linewidths=2, zorder=4)
        mean = st.mean(accs)
        ax.text(max(accs) + 3, yy, f"{mean:.1f}" + (f"  (n={len(accs)})" if len(accs) > 1 else "") + ("  diverged" if mean < 1 else ""),
                va="center", fontsize=8.5, color=INK)
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=8.5, color=INK)
    ax.set_ylim(y - 0.2, -0.9)
    ax.set_xlim(-1.5, 72)
    ax.set_xlabel("per-answer accuracy (%)")
    handles = [Line2D([], [], marker="o", linestyle="", markersize=6.5, color=c, label=f"seed {s}")
               for s, c in SEED_COLOR.items()]
    fig.legend(handles=handles, loc="upper right", ncol=3, bbox_to_anchor=(0.995, 0.985))
    header(fig, f"GSM8K {split} accuracy by arm",
           "879 questions × 4 samples · dots are training seeds, grey bar spans their range, number is the mean")
    height = 0.36 * y + 1.3
    fig.subplots_adjust(left=0.37, right=0.9, top=1 - 1.0 / height, bottom=0.55 / height)
    fig.savefig(out / f"accuracy_{split}.png", dpi=220)
    plt.close(fig)


def plot_length_by_correctness(rows, out, split="validation"):
    """Mean length of correct vs wrong answers, one row per arm, one pair of dots per seed."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _rc()
    rows = [r for r in rows if r["split"] == split and r.get("wrong_mean_tokens") is not None
            and r.get("correct_mean_tokens") is not None and r["accuracy_pct"] > 1]
    if not rows:
        return
    present = {r["label"] for r in rows}
    order = [n for _, names in SECTIONS for n in names if n in present]
    right_c, wrong_c = SERIES[0], SERIES[1]
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(order) + 1.9))
    style(ax, grid="x")
    cap = max(r.get("max_new_tokens") or 192 for r in rows)
    for yy, name in enumerate(order):
        members = sorted((r for r in rows if r["label"] == name), key=lambda r: r["seed"])
        for k, r in enumerate(members):
            y = yy + (k - (len(members) - 1) / 2) * 0.22
            a, b = r["correct_mean_tokens"], r["wrong_mean_tokens"]
            if r["truncation_rate_pct"] > LOCKED_IN_PCT:
                # Correct and wrong answers both run to the cap; one marker stands for both.
                ax.scatter([b], [y], s=40, marker="D", color=INK, edgecolors=SURFACE, linewidths=1.6, zorder=4)
                continue
            ax.plot([a, b], [y, y], color="#d6d5d0", linewidth=2.2, zorder=2, solid_capstyle="round")
            ax.scatter([a], [y], s=34, color=right_c, edgecolors=SURFACE, linewidths=1.6, zorder=4)
            ax.scatter([b], [y], s=34, color=wrong_c, edgecolors=SURFACE, linewidths=1.6, zorder=4)
        locked = sum(r["truncation_rate_pct"] > LOCKED_IN_PCT for r in members)
        note = f"{len(members)} seed{'s' if len(members) > 1 else ''}"
        if locked:
            note += f", {locked} locked in at cap"
        ax.text(cap + 14, yy, note, va="center", fontsize=8, color=MUTED)
    ax.axvline(192, color=FAINT, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    ax.text(192, -0.85, "192 cap", ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(order)), [f"{n}  {SHORT.get(n, '')}" for n in order], fontsize=8.5, color=INK)
    ax.set_ylim(len(order) - 0.4, -1.0)
    ax.set_xlim(0, cap + 85)
    ax.set_xlabel("mean generated tokens per answer")
    handles = [Line2D([], [], marker="o", linestyle="", markersize=6, color=right_c, label="correct answers"),
               Line2D([], [], marker="o", linestyle="", markersize=6, color=wrong_c, label="wrong answers"),
               Line2D([], [], marker="D", linestyle="", markersize=5.5, color=INK,
                      label="both at the cap (locked in)")]
    height = 0.42 * len(order) + 1.9
    fig.set_figheight(height)
    header(fig, "Length of correct vs. wrong answers",
           f"GSM8K {split} · one pair of dots per training seed · diverged K=4 arms omitted")
    fig.legend(handles=handles, loc="upper left", ncol=3, bbox_to_anchor=(0.004, 1 - 0.62 / height),
               columnspacing=1.6, handletextpad=0.4)
    fig.subplots_adjust(left=0.33, right=0.97, top=1 - 1.3 / height, bottom=0.6 / height)
    fig.savefig(out / f"length_by_correctness_{split}.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = collect(args.collection)
    if not rows:
        raise SystemExit("No evaluation records found under " + str(args.collection))
    write_csv(args.output / "runs.csv", rows)
    write_csv(args.output / "arms.csv", aggregate(rows))
    claim_rows = claims(rows)
    write_csv(args.output / "claims.csv", claim_rows)
    write_claims_md(args.output / "claims.md", claim_rows)
    ladder_rows = ladders(rows)
    write_csv(args.output / "ladders.csv", ladder_rows)
    write_ladders_md(args.output / "ladders.md", ladder_rows)
    if args.no_figures:
        return
    for split in ("validation", "test"):
        plot_accuracy(rows, args.output, split)
    plot_length_by_correctness(rows, args.output)
    have = {p.name for p in (args.collection / "runs").glob("*")}
    pick = lambda names: [n for n in names if n in have]  # noqa: E731
    seeds = lambda arm: pick([arm, f"{arm}-s43", f"{arm}-s44"])  # noqa: E731
    length_panels = [(f"{a}: {TREATMENT[a]}", seeds(a)) for a in ("E0", "E5", "E7")]
    length_panels.append(("single-seed normalization arms", pick(["E1", "E2", "E3"])))
    length_panels = [p for p in length_panels if p[1]]
    plot_curves(args.collection, args.output, length_panels, "completions/clipped_ratio",
                "rollouts truncated (%)", "truncation_curves.png",
                "Share of training rollouts cut off at the 192-token cap",
                "Runs either stay near 10% or lock in at 100% (answer, then repeat until the cap); "
                "seed-42 E0 kept no training log", scale=100, ylim=(-3, 105))
    dynamics = [p for p in [("E0: GRPO baseline", seeds("E0")),
                            ("E5: Dynamic Sampling", seeds("E5")),
                            ("E2 and E3: no std scaling", pick(["E2", "E2-s43", "E2-s44", "E3"]))] if p[1]]
    if dynamics:
        plot_curves(args.collection, args.output, dynamics, "frac_reward_zero_std",
                    "groups with identical rewards (%)", "zero_gradient_groups.png",
                    "Groups that give GRPO no gradient",
                    "All four answers right or all wrong · Dynamic Sampling curves include the groups it rejects",
                    scale=100, ylim=(-3, 103))
        plot_curves(args.collection, args.output, dynamics, "entropy", "token entropy",
                    "entropy_curves.png", "Policy entropy during training (K=1)",
                    "With one update per rollout the PPO ratio stays at 1, so clipping never acts here")
    length_panels = [p for p in [("E0: GRPO baseline", seeds("E0")),
                                 ("E1, E2, E3 (seed 42)", pick(["E1", "E2", "E3"])),
                                 ("E3: Dr. GRPO core", seeds("E3")),
                                 ("E7: token-level mean", seeds("E7"))] if p[1]]
    if length_panels:
        plot_curves(args.collection, args.output, length_panels, "completions/mean_length",
                    "mean completion tokens", "length_curves.png",
                    "Completion length during training",
                    "All answers together: the training logs do not split length by correctness, "
                    "as Dr. GRPO's Fig. 5 does", ylim=(0, 200))
    ds = [p for p in [("E0: GRPO baseline", seeds("E0")), ("E5: Dynamic Sampling", seeds("E5"))] if p[1]]
    if ds:
        plot_curves(args.collection, args.output, ds, "rewards/reward_func/mean", "mean training reward",
                    "reward_vs_budget.png", "Training reward against the generation budget used",
                    "Rejected Dynamic Sampling groups count toward the budget; "
                    "x is the share of all tokens generated", ylim=(0, 1), x_key="num_tokens",
                    xlabel="share of generation budget used")
    multi = [p for p in [("K=4, peak LR 1e-6", pick(["E4C", "E4"])),
                         ("K=2, peak LR 5e-7", pick(["E4C-K2", "E4-K2"])),
                         ("16 mini-batches, peak LR 1e-6", pick(["E4C-MB16", "E4-MB16", "E6-MB16", "E8-MB16"])),
                         ("with Dynamic Sampling", pick(["E6", "E8", "E6-K2", "E8-K2"]))] if p[1]]
    if multi:
        plot_curves(args.collection, args.output, multi, "reward", "mean training reward",
                    "multi_update_reward.png", "Training reward when each rollout is reused K times",
                    "E8 reward includes the overlong penalty; Dynamic Sampling curves average all attempted groups")
        plot_curves(args.collection, args.output, multi, "entropy", "token entropy",
                    "multi_update_entropy.png", "Policy entropy when each rollout is reused K times",
                    "Rising entropy marks the drift into unreadable text")
    caps = [p for p in [("E0 vs E0-L512", pick(["E0-s43", "E0-L512"])),
                        ("E7 vs E7-L512", pick(["E7", "E7-L512"]))] if len(p[1]) == 2]
    if caps:
        plot_curves(args.collection, args.output, caps, "completions/mean_length",
                    "mean completion tokens", "length_cap_sensitivity.png",
                    "Completion length with a 192- vs 512-token cap",
                    "Same token budget; only the cap differs")


if __name__ == "__main__":
    main()
