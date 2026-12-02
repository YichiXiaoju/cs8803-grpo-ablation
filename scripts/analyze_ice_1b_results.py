"""Tabulate and plot every 1B ablation run from an unpacked collect_ice_1b_results.sh archive.

    python scripts/analyze_ice_1b_results.py --collection <dir> --output studies/ice_1b_ablation/results

Writes runs.csv (one row per run and split), arms.csv (mean and spread over seeds),
and PNG figures. Runs whose files are missing are skipped, so the script can be
re-run as new results arrive.
"""

import argparse
import csv
import json
import math
import re
import statistics as st
from pathlib import Path

RUN = re.compile(r"^(?P<arm>E\dC?)(?P<variant>-K2|-L512)?(?:-s(?P<seed>\d+))?$")
TREATMENT = {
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
        out["final_train_reward"] = st.mean(x["reward"] for x in tail if "reward" in x)
        out["final_train_clipped_ratio"] = st.mean(
            x["completions/clipped_ratio"] for x in tail if "completions/clipped_ratio" in x)
    return out


def load_history(run_dir):
    path = run_dir / "trainer_state-final.json"
    if not path.exists():
        return []
    return [x for x in json.loads(path.read_text())["log_history"] if "loss" in x]


def collect(root):
    names = {p.name.rsplit("-validation.json", 1)[0] for p in (root / "validation").glob("*-validation.json")}
    names |= {p.name for p in (root / "runs").glob("*") if p.is_dir()}
    rows = []
    for name in sorted(names):
        info = parse_run(name)
        if info is None:
            continue
        train = training_metrics(root / "runs" / name, info)
        for split in ("validation", "test"):
            path = root / split / f"{name}-{split}.json"
            if path.exists():
                rows.append({**info, "label": label(info), "treatment": TREATMENT[info["arm"]],
                             "split": split, **eval_metrics(path), **train})
    return rows


def aggregate(rows):
    keys = ("accuracy_pct", "pass_at_4_pct", "truncation_rate_pct", "mean_generated_tokens",
            "repetition_rate_pct", "optimizer_steps", "rejected_token_pct", "train_hours")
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
        out.append(agg)
    return out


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
    ("Baseline", ["E0"]),
    ("Dr. GRPO", ["E1", "E2", "E3"]),
    ("DAPO, one change", ["E5", "E7"]),
    ("DAPO, reused rollouts", ["E4C", "E4", "E4C-K2", "E4-K2", "E6", "E6-K2", "E8", "E8-K2"]),
    ("192 → 512-token cap", ["E0-L512", "E7-L512"]),
]
SHORT = {
    "E0": "GRPO baseline", "E1": "fixed length denominator", "E2": "no std scaling",
    "E3": "Dr. GRPO core (E1+E2)", "E5": "Dynamic Sampling", "E7": "token-level mean",
    "E4C": "K=4 control", "E4": "K=4 + Clip-Higher", "E4C-K2": "K=2 control",
    "E4-K2": "K=2 + Clip-Higher", "E6": "K=4 + Clip-Higher + DS", "E6-K2": "K=2 + Clip-Higher + DS",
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


def binned(history, key, bins=40):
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


def plot_curves(root, out, panels, key, ylabel, filename, title, subtitle, scale=1.0, ylim=None):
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
            xs, ys = binned(load_history(root / "runs" / run), key)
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
        ax.set_xlabel("training progress")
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
    if args.no_figures:
        return
    for split in ("validation", "test"):
        plot_accuracy(rows, args.output, split)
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
    multi = [p for p in [("K=4, peak LR 1e-6", pick(["E4C", "E4"])),
                         ("K=2, peak LR 5e-7", pick(["E4C-K2", "E4-K2"])),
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
