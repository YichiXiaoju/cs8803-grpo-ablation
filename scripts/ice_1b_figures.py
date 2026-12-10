"""Publication-style figures for the 1B ablation study.

Called by scripts/analyze_ice_1b_results.py. Every figure is written as a vector PDF (for the
report) and a 300-dpi PNG (for the README). Figures carry no titles: panel letters (a, b, ...)
and short panel headings only, with the full explanation in the caption text of FIGURES.md.

Conventions: the baseline of each comparison is dark grey and treatments take the categorical
colours in a fixed order. With several training seeds, each seed is a thin line and their mean a
thick line, so a seed that behaves differently stays visible.
"""

import statistics as st

from analyze_ice_1b_results import add_completion_budget_progress, binned, load_history, parse_run

BASE = "#3b3b3b"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated categorical order
INK, MUTED, FAINT, RULE = "#111111", "#555555", "#8c8c8c", "#d9d9d9"
SINGLE, DOUBLE = 3.4, 7.0  # column widths in inches

SECTIONS = [
    ("Untrained", ["base"]),
    ("Baseline", ["E0"]),
    ("Dr. GRPO", ["E1", "E2", "E3"]),
    ("DAPO, one change", ["E5", "E7"]),
    ("DAPO, reused rollouts", ["E4C", "E4", "E6", "E8", "E4C-K2", "E4-K2", "E6-K2", "E8-K2"]),
    ("DAPO, mini-batches", ["E4C-MB16", "E4-MB16", "E6-MB16", "E8-MB16"]),
    ("Lock-in checks", ["E0-OP", "E0-OPG", "E0-TM"]),
    ("512-token cap", ["E0-L512", "E7-L512"]),
]
FAMILY = {"Untrained": FAINT, "Baseline": BASE, "Dr. GRPO": SERIES[0], "DAPO, one change": SERIES[1],
          "DAPO, reused rollouts": SERIES[2], "DAPO, mini-batches": SERIES[3], "Lock-in checks": SERIES[1], "512-token cap": FAINT}
NAME = {
    "base": "OLMo 2 1B, untrained", "E0": "E0  GRPO", "E1": "E1  fixed length denominator",
    "E2": "E2  no std scaling", "E3": "E3  Dr. GRPO (E1 + E2)", "E5": "E5  Dynamic Sampling",
    "E7": "E7  token-level mean", "E4C": "E4C  K=4, control", "E4": "E4  K=4, Clip-Higher",
    "E6": "E6  K=4, + DS", "E8": "E8  K=4, DAPO-style", "E4C-K2": "E4C  K=2, control",
    "E4-K2": "E4  K=2, Clip-Higher", "E6-K2": "E6  K=2, + DS", "E8-K2": "E8  K=2, DAPO-style",
    "E4C-MB16": "E4C  MB16, control", "E4-MB16": "E4  MB16, Clip-Higher", "E6-MB16": "E6  MB16, + DS",
    "E8-MB16": "E8  MB16, DAPO-style", "E0-L512": "E0  512 cap", "E7-L512": "E7  512 cap",
    "E0-OP": "E0 + overlong penalty", "E0-OPG": "E0, overlong penalty in mixed groups", "E0-TM": "E0, no gradient on answer tail",
}
CAPTIONS = {}


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
        "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.2,
        "lines.solid_capstyle": "round", "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def _save(fig, out, name, caption):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    CAPTIONS[name] = caption
    import matplotlib.pyplot as plt
    plt.close(fig)


def _letter(ax, letter, heading=None):
    ax.text(-0.02, 1.07, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    if heading:
        ax.text(0.02, 1.07, heading, transform=ax.transAxes, fontsize=7.5, ha="left", va="bottom", color=INK)


def _traces(root, runs, keys, completion_budget, scale):
    traces = []
    for run in runs:
        run_dir = root / "runs" / run
        history = load_history(run_dir)
        if completion_budget:
            history = add_completion_budget_progress(run_dir, history)
        key = next((k for k in keys if any(k in x for x in history)), None)
        if key is None:
            continue
        xs, ys = binned(history, key, bins=50,
                        progress_key="completion_budget_fraction" if completion_budget else None)
        if xs:
            traces.append(dict(zip(xs, [y * scale for y in ys])))
    return traces


def _curve_panel(ax, root, series, keys, completion_budget=False, scale=1.0):
    """series: (label, runs, colour). Thin line per seed and a thick mean when there are several."""
    keys = keys if isinstance(keys, tuple) else (keys,)
    drawn = False
    for label, runs, color in series:
        traces = _traces(root, runs, keys, completion_budget, scale)
        if not traces:
            continue
        drawn = True
        if len(traces) == 1:
            xs = sorted(traces[0])
            ax.plot(xs, [traces[0][x] for x in xs], color=color, lw=1.3, label=label)
            continue
        for t in traces:
            xs = sorted(t)
            ax.plot(xs, [t[x] for x in xs], color=color, lw=0.6, alpha=0.35)
        grid = sorted(set().union(*traces))
        ax.plot(grid, [st.mean(t[g] for t in traces if g in t) for g in grid], color=color, lw=1.5,
                label=f"{label} (mean of {len(traces)})")
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    return drawn


def _curves(root, out, name, panels, keys, ylabel, caption, ylim=None, scale=1.0, completion_budget=False,
            xlabel="Training progress (%)", width=DOUBLE, height=2.05, legend_loc="best"):
    import matplotlib.pyplot as plt
    panels = [p for p in panels if any(runs for _, runs, _ in p[1])]
    if not panels:
        return
    _style()
    fig, axes = plt.subplots(1, len(panels), figsize=(width, height), sharey=True, squeeze=False)
    any_drawn, shown = False, None
    for i, (ax, (heading, series)) in enumerate(zip(axes[0], panels)):
        any_drawn |= _curve_panel(ax, root, series, keys, completion_budget, scale)
        if len(panels) > 1 or heading:
            _letter(ax, "abcdef"[i], heading)
        ax.set_xlabel(xlabel)
        if i == 0:
            ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        labels = [label for label, runs, _ in series if runs]
        if labels != shown:  # panels with the same series share the first panel's legend
            ax.legend(loc=legend_loc)
            shown = labels
    if any_drawn:
        fig.tight_layout(w_pad=1.2)
        _save(fig, out, name, caption)
    else:
        plt.close(fig)


def _rows_layout(present):
    layout, y = [], 0.0
    for section, names in SECTIONS:
        names = [n for n in names if n in present]
        if not names:
            continue
        layout.append(("section", section, y))
        y += 0.85
        for n in names:
            layout.append(("arm", n, y, FAMILY[section]))
            y += 1.0
        y += 0.3
    return layout, y


def plot_accuracy(rows, out, split, floor=30):
    """Dot plot of accuracy per arm. The axis starts at `floor`; lower values (diverged arms, the
    untrained model) are marked at the left edge with their value, so small differences stay legible."""
    import math
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rows = [r for r in rows if r["split"] == split]
    if not rows:
        return
    _style()
    layout, height = _rows_layout({r["label"] for r in rows})
    on_scale = [r["accuracy_pct"] for r in rows if r["accuracy_pct"] >= floor]
    hi = 5 * math.ceil((max(on_scale) + 2) / 5)
    h = 0.155 * height + 0.55
    fig, ax = plt.subplots(figsize=(DOUBLE, h))
    e0 = [r["accuracy_pct"] for r in rows if r["label"] == "E0"]
    if e0:
        ax.axvline(st.mean(e0), color=FAINT, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ticks = []
    for item in layout:
        if item[0] == "section":
            ax.text(-0.005, item[2], item[1], transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=7, fontweight="bold", color=INK)
            continue
        _, name, y, color = item
        accs = [v for _, v in sorted((r["seed"], r["accuracy_pct"]) for r in rows if r["label"] == name)]
        mean = st.mean(accs)
        ticks.append((y, NAME.get(name, name)))
        if mean < floor:
            ax.scatter([floor + 0.35], [y], s=14, marker="<", color=color, lw=0, zorder=3, clip_on=False)
            ax.text(floor + 1.0, y, f"{mean:.1f}" + ("  diverged" if mean < 1 else "  (off scale)"),
                    va="center", fontsize=6.8, color=MUTED)
            continue
        if len(accs) > 1:
            ax.plot([min(accs), max(accs)], [y, y], color=color, lw=1.0, alpha=0.45, zorder=2)
            ax.scatter(accs, [y] * len(accs), s=13, facecolor="white", edgecolor=color, lw=0.8, zorder=3)
            ax.plot([mean, mean], [y - 0.32, y + 0.32], color=INK, lw=1.4, zorder=4)
            note = f"{mean:.1f}  (n = {len(accs)})"
        else:
            ax.scatter(accs, [y], s=15, color=color, lw=0, zorder=3)
            note = f"{mean:.1f}"
        ax.text(max(accs) + 0.8, y, note, va="center", fontsize=6.8, color=INK)
    ax.set_yticks([t for t, _ in ticks], [lab for _, lab in ticks])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(height - 0.1, -0.7)
    ax.set_xlim(floor, hi)
    ax.set_xticks(range(floor, hi + 1, 5))
    ax.set_xlabel(f"Per-answer accuracy on the {split} split (%)")
    handles = [Line2D([], [], marker="o", ls="", ms=3.6, mfc="white", mec=MUTED, mew=0.8, label="training seed"),
               Line2D([], [], marker="|", ls="", ms=7, mec=INK, mew=1.4, label="mean over seeds"),
               Line2D([], [], marker="o", ls="", ms=3.8, color=MUTED, label="single seed"),
               Line2D([], [], color=FAINT, lw=0.6, ls=(0, (3, 2)), label="E0 mean")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4)
    fig.subplots_adjust(left=0.30, right=0.97, top=1 - 0.25 / h, bottom=0.35 / h)
    _save(fig, out, f"accuracy_{split}", (
        f"GSM8K {split} accuracy of every arm (879 questions, 4 samples each). Open circles are training "
        "seeds, the vertical bar is their mean and the shaded line their range; filled circles are arms with "
        f"one seed. The dashed line marks the E0 mean. Values below {floor}% are shown at the left edge. "
        "K: updates per rollout; MB16: DAPO's mini-batch schedule; DS: Dynamic Sampling."))


def plot_length_by_correctness(rows, out, split="validation", locked_pct=90):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rows = [r for r in rows if r["split"] == split and r.get("wrong_mean_tokens") is not None
            and r.get("correct_mean_tokens") is not None and r["accuracy_pct"] > 1]
    if not rows:
        return
    _style()
    layout, height = _rows_layout({r["label"] for r in rows})
    fig, ax = plt.subplots(figsize=(DOUBLE, 0.17 * height + 0.6))
    ticks = []
    for item in layout:
        if item[0] == "section":
            ax.text(-0.005, item[2], item[1], transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=7, fontweight="bold", color=INK)
            continue
        _, name, y0, _ = item
        members = sorted((r for r in rows if r["label"] == name), key=lambda r: r["seed"])
        for k, r in enumerate(members):
            y = y0 + (k - (len(members) - 1) / 2) * 0.26
            a, b = r["correct_mean_tokens"], r["wrong_mean_tokens"]
            if r["truncation_rate_pct"] > locked_pct:
                ax.scatter([b], [y], s=11, marker="D", color=INK, lw=0, zorder=4)
                continue
            ax.plot([a, b], [y, y], color=RULE, lw=1.0, zorder=2)
            ax.scatter([a], [y], s=12, color=SERIES[0], lw=0, zorder=3)
            ax.scatter([b], [y], s=12, color=SERIES[1], lw=0, zorder=3)
        locked = sum(r["truncation_rate_pct"] > locked_pct for r in members)
        ax.text(cap_x(rows) + 6, y0, f"{locked}/{len(members)} locked in", va="center", fontsize=6.6,
                color=INK if locked else FAINT)
        ticks.append((y0, NAME.get(name, name)))
    cap = cap_x(rows)
    ax.axvline(cap, color=FAINT, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks([t for t, _ in ticks], [lab for _, lab in ticks])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(height - 0.1, -0.7)
    lo = 20 * int(min(min(r["correct_mean_tokens"], r["wrong_mean_tokens"]) for r in rows) // 20) - 10
    ax.set_xlim(lo, cap + 45)
    ax.set_xticks([x for x in range(0, cap, 20) if x >= lo + 5] + [cap])
    ax.set_xlabel("Mean generated tokens per answer")
    handles = [Line2D([], [], marker="o", ls="", ms=3.4, color=SERIES[0], label="correct answers"),
               Line2D([], [], marker="o", ls="", ms=3.4, color=SERIES[1], label="wrong answers"),
               Line2D([], [], marker="D", ls="", ms=3.0, color=INK, label="both at the cap (locked in)")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3)
    h = 0.17 * height + 0.6
    fig.subplots_adjust(left=0.30, right=0.99, top=1 - 0.25 / h, bottom=0.35 / h)
    _save(fig, out, f"length_by_correctness_{split}", (
        f"Mean length of correct and of wrong answers on the {split} split, one pair per training seed. "
        "Diamonds mark seeds whose answers run to the token cap (dashed line) whether right or wrong; "
        "diverged K=4 arms are omitted. The axis starts above zero."))


# DAPO Table 1 (Yu et al., 2025): AIME 2024 avg@32 as components are added in the paper's order.
DAPO_TABLE1 = [("GRPO", 30), ("+ overlong filtering", 36), ("+ Clip-Higher", 38), ("+ soft overlong penalty", 41),
               ("+ token-level loss", 42), ("+ Dynamic Sampling", 50)]
OUR_LADDER = [("E4C-MB16", "GRPO, 16 mini-batches"), ("E4-MB16", "+ Clip-Higher"), ("E6-MB16", "+ Dynamic Sampling"),
              ("E8-MB16", "+ token-level loss,\n  overlong filtering and penalty")]


def plot_dapo_ladder(rows, out, split="validation"):
    """DAPO's Table 1 next to the same cumulative ladder run here under DAPO's update schedule."""
    import matplotlib.pyplot as plt
    accs = {name: sorted((r["seed"], r["accuracy_pct"]) for r in rows
                         if r["label"] == name and r["split"] == split) for name, _ in OUR_LADDER}
    if not all(accs.values()):
        return
    _style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), gridspec_kw={"width_ratios": [1, 1.15]})
    ys = range(len(DAPO_TABLE1))
    vals = [v for _, v in DAPO_TABLE1]
    colors = [FAINT] + [SERIES[1] if "Dynamic" in n else (SERIES[0] if "Clip" in n else BASE)
                        for n, _ in DAPO_TABLE1[1:]]
    left.barh(list(ys), vals, color=colors, height=0.62)
    for y, v in zip(ys, vals):
        left.text(v + 0.8, y, f"{v}", va="center", fontsize=7)
    left.set_yticks(list(ys), [n for n, _ in DAPO_TABLE1])
    left.set_ylim(len(DAPO_TABLE1) - 0.5, -0.6)
    left.set_xlim(0, 58)
    left.set_xlabel("AIME 2024 avg@32 (%)")
    left.tick_params(axis="y", length=0)
    left.spines["left"].set_visible(False)
    _letter(left, "a", "DAPO, Qwen2.5-32B (paper, Table 1)")
    lo = 5 * int(min(v for a in accs.values() for _, v in a) // 5) - 5
    for y, (name, label) in enumerate(OUR_LADDER):
        vals_ = [v for _, v in accs[name]]
        color = SERIES[1] if name.startswith("E6") else (SERIES[0] if name.startswith("E4-") else BASE)
        mean = st.mean(vals_)
        right.plot([min(vals_), max(vals_)], [y, y], color=color, lw=1.0, alpha=0.5, zorder=2)
        right.scatter(vals_, [y] * len(vals_), s=14, facecolor="white", edgecolor=color, lw=0.9, zorder=3)
        right.scatter([mean], [y], s=34, marker="D", color=color, lw=0, zorder=4)
        step = "" if y == 0 else f"  ({mean - st.mean(v for _, v in accs[OUR_LADDER[y - 1][0]]):+.1f})"
        right.text(max(vals_) + 0.4, y, f"{mean:.1f}{step}", va="center", fontsize=7)
    right.set_yticks(range(len(OUR_LADDER)), [lab for _, lab in OUR_LADDER])
    right.set_ylim(len(OUR_LADDER) - 0.5, -0.6)
    right.set_xlim(lo, lo + 18)
    right.set_xlabel(f"GSM8K {split} accuracy (%), mean of 3 seeds")
    right.tick_params(axis="y", length=0)
    right.spines["left"].set_visible(False)
    _letter(right, "b", "Ours, OLMo 2 1B, DAPO's update schedule")
    fig.tight_layout(w_pad=2.0)
    _save(fig, out, "dapo_ladder", (
        "Adding DAPO's components one after another. (a) DAPO's Table 1. (b) The same idea here, three seeds "
        "per rung (open circles; diamond = mean), under DAPO's 16-mini-batch schedule; numbers in brackets are the change "
        "from the rung above. In both, Dynamic Sampling gives the largest step; here Clip-Higher does not "
        "help. Panel (b) is a dot plot, so its axis need not start at zero."))


def cap_x(rows):
    return max(r.get("max_new_tokens") or 192 for r in rows if (r.get("max_new_tokens") or 192) <= 192)


def make_figures(rows, root, out):
    """Write every figure and FIGURES.md (suggested captions) into `out`."""
    CAPTIONS.clear()
    have = {p.name for p in (root / "runs").glob("*")}
    seeds = lambda arm: [n for n in (arm, f"{arm}-s43", f"{arm}-s44") if n in have and parse_run(n)]  # noqa: E731
    pick = lambda *names: [n for n in names if n in have]  # noqa: E731
    s = lambda label, runs, color: (label, runs, color)  # noqa: E731

    for split in ("validation", "test"):
        plot_accuracy(rows, out, split)
    plot_dapo_ladder(rows, out)
    plot_length_by_correctness(rows, out)

    _curves(root, out, "zero_gradient_groups", [
        ("Dynamic Sampling", [s("E0", seeds("E0"), BASE), s("E5", seeds("E5"), SERIES[1])]),
        ("No std scaling", [s("E0", seeds("E0"), BASE), s("E2", seeds("E2"), SERIES[0]),
                            s("E3", seeds("E3"), SERIES[2])]),
    ], "frac_reward_zero_std", "Groups with identical rewards (%)", (
        "Share of sampled groups whose four answers are all right or all wrong, so GRPO gets no gradient "
        "from them. For E5 the curve averages every attempted group, including those Dynamic Sampling "
        "rejects. Seed-42 E0 kept no training log."), ylim=(0, 102), scale=100, width=DOUBLE * 0.72)

    _curves(root, out, "reward_vs_budget", [
        (None, [s("E0", seeds("E0"), BASE), s("E5 Dynamic Sampling", seeds("E5"), SERIES[1])]),
    ], "rewards/reward_func/mean", "Mean training reward", (
        "Training reward against the share of the completion-token budget used. The rollout ledger counts "
        "accepted and rejected groups. Curves show seeds with both training logs and rollout ledgers."),
        ylim=(0, 0.8), completion_budget=True, xlabel="Completion-token budget used (%)", width=SINGLE, height=2.2,
        legend_loc="lower right")

    _curves(root, out, "entropy_curves", [
        ("One update per rollout", [s("E0", seeds("E0"), BASE), s("E5", seeds("E5"), SERIES[1]),
                                    s("E7", seeds("E7"), SERIES[0])]),
        ("Reuse, K=2", [s("E4C-K2 control", pick("E4C-K2"), BASE), s("E4-K2 Clip-Higher", pick("E4-K2"), SERIES[1])]),
        ("16 mini-batches", [s("E4C-MB16 control", seeds("E4C-MB16"), BASE),
                             s("E4-MB16 Clip-Higher", seeds("E4-MB16"), SERIES[1])]),
    ], "entropy", "Token entropy", (
        "Policy entropy during training. (a) With one update per rollout the importance ratio is 1 and "
        "clipping never acts. (b, c) Clip-Higher against its symmetric-clip control when each rollout is "
        "reused twice (b) or spent over 16 mini-batches as in DAPO (c)."), ylim=(0, None))

    _curves(root, out, "length_curves", [
        ("Dr. GRPO", [s("E0", seeds("E0"), BASE), s("E2", seeds("E2"), SERIES[0]), s("E3", seeds("E3"), SERIES[2])]),
        ("Loss aggregation", [s("E0", seeds("E0"), BASE), s("E1", pick("E1"), SERIES[2]),
                              s("E7", seeds("E7"), SERIES[1])]),
    ], "completions/mean_length", "Mean completion tokens", (
        "Mean completion length during training, all answers together (the training logs do not separate "
        "correct and wrong answers). Seeds that jump to the 192-token cap have locked in: they answer, then "
        "keep writing until the cap."), ylim=(0, 200), width=DOUBLE * 0.72)

    _curves(root, out, "truncation_curves", [
        ("Dr. GRPO", [s("E0", seeds("E0"), BASE), s("E2", seeds("E2"), SERIES[0]), s("E3", seeds("E3"), SERIES[2])]),
        ("Loss aggregation", [s("E0", seeds("E0"), BASE), s("E1", pick("E1"), SERIES[2]),
                              s("E7", seeds("E7"), SERIES[1])]),
    ], "completions/clipped_ratio", "Rollouts cut at the cap (%)", (
        "Share of training rollouts cut off at the 192-token cap. Runs either stay near 10% or lock in at "
        "100%."), ylim=(0, 102), scale=100, width=DOUBLE * 0.72)

    reward_keys = ("rewards/reward_func/mean", "reward")
    ladder = lambda tag: [s("control", seeds(f"E4C{tag}"), BASE), s("+ Clip-Higher", seeds(f"E4{tag}"), SERIES[0]),  # noqa: E731
                          s("+ DS", seeds(f"E6{tag}"), SERIES[1]), s("DAPO-style", seeds(f"E8{tag}"), SERIES[2])]
    schedules = [("Reuse, K=4, LR 1e-6", ladder("")), ("Reuse, K=2, LR 5e-7", ladder("-K2")),
                 ("16 mini-batches, LR 1e-6", ladder("-MB16"))]
    _curves(root, out, "multi_update_reward", schedules, reward_keys, "Mean training reward", (
        "Training reward of the multi-update arms under three update schedules. The DAPO-style arm (E8) is "
        "shown with its overlong penalty included; Dynamic Sampling curves average all attempted groups."),
        ylim=(0, 0.8))
    _curves(root, out, "multi_update_entropy", schedules, "entropy", "Token entropy", (
        "Policy entropy of the multi-update arms. Under K=4 reuse at the E0 learning rate entropy rises to "
        "2-3 nats and the policy produces unreadable text; K=2 and the mini-batch schedule stay stable."),
        ylim=(0, None))

    _curves(root, out, "lock_in_checks", [
        ("Overlong penalty", [s("E0", seeds("E0"), BASE), s("penalty alone", seeds("E0-OP"), SERIES[1]),
                              s("penalty in mixed groups", seeds("E0-OPG"), SERIES[2])]),
        ("No gradient on the answer tail", [s("E0", seeds("E0"), BASE),
                                            s("E0, tail masked", seeds("E0-TM"), SERIES[0])]),
    ], "completions/clipped_ratio", "Rollouts cut at the cap (%)", (
        "Single-change checks on E0 for lock-in. (a) DAPO's soft overlong penalty alone. (b) No gradient on "
        "completion tokens after the first final answer, except the next token (stop or continue); the reward "
        "is unchanged. Exploratory: three seeds each."), ylim=(0, 102), scale=100, width=DOUBLE * 0.72)

    _curves(root, out, "length_cap_sensitivity", [
        ("GRPO", [s("192 cap", seeds("E0"), BASE), s("512 cap", pick("E0-L512"), SERIES[1])]),
        ("Token-level mean", [s("192 cap", seeds("E7"), BASE), s("512 cap", pick("E7-L512"), SERIES[1])]),
    ], "completions/mean_length", "Mean completion tokens", (
        "Completion length with a 192- and a 512-token cap at the same generation budget. If answers run "
        "to the larger cap as well, lock-in is not caused by the cap being too short."),
        ylim=(0, 520), width=DOUBLE * 0.72)

    lines = ["# Figures", "", "Each figure exists as a vector PDF (for the report) and a PNG. Suggested captions:", ""]
    lines += [f"**{name}.pdf** — {text}\n" for name, text in CAPTIONS.items()]
    (out / "FIGURES.md").write_text("\n".join(lines))
