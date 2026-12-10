"""Lock-in diagnostics from saved evaluation records (no GPU).

    PYTHONPATH=src python scripts/diagnose_lock_in.py --collection <dir> --output <dir>

For every response with a final-answer marker, the text after the first answer (the tail) is
classified by its effect on the reward, which scores the LAST marker:
  * stop:        nothing but whitespace or punctuation follows the first answer;
  * changes:     a later marker gives a different number, so the scored answer changes;
  * repeats:     later markers all repeat the first answer (reward unchanged);
  * no new:      more text, but no further marker (reward unchanged).
Only "changes" tails can alter the reward. If tails were rewarded or penalized as a whole,
continuing would have to correlate with the reward; the table reports that correlation, the
reward of stopping versus continuing, and how often a correct first answer is overwritten.

The untrained model is read from the test split (it has no validation run); trained runs
from the validation split.
"""

import argparse
import json
import re
from decimal import Decimal
from pathlib import Path

from grpo_ablation.rewards import _BOXED, _FINAL, extract_final_number, extract_first_number, first_answer_end

TRIVIAL = re.compile(r"^[\s.!]*$")


def markers(text):
    found = sorted((m.start(), m.group(1)) for rx in (_FINAL, _BOXED) for m in rx.finditer(text))
    return [Decimal(v.replace(",", "")) for _, v in found]


def classify(text):
    end = first_answer_end(text)
    if end is None:
        return None
    if TRIVIAL.match(text[end:]):
        return "stop"
    numbers = markers(text)
    if len(numbers) > 1 and any(n != numbers[0] for n in numbers[1:]):
        return "changes"
    return "repeats" if len(numbers) > 1 else "no new"


def diagnose(path):
    groups = json.loads(path.read_text())["groups"]
    rows = []
    for g in groups:
        truth = Decimal(str(g["truth"]).replace(",", ""))
        for c in g["completions"]:
            kind = classify(c["response"])
            if kind is None:
                continue
            first_ok = extract_first_number(c["response"]) == truth
            last_ok = extract_final_number(c["response"]) == truth
            rows.append((kind, first_ok, last_ok, c["finish_reason"] == "length"))
    n = len(rows)
    if not n:
        return {}
    share = lambda pred: 100 * sum(1 for r in rows if pred(r)) / n  # noqa: E731

    def rate(cond, event):
        sel = [r for r in rows if cond(r)]
        return 100 * sum(1 for r in sel if event(r)) / len(sel) if sel else None

    cont = lambda r: r[0] != "stop"  # noqa: E731
    out = {
        "answered": n,
        "stop_pct": share(lambda r: r[0] == "stop"),
        "tail_changes_answer_pct": share(lambda r: r[0] == "changes"),
        "tail_repeats_answer_pct": share(lambda r: r[0] == "repeats"),
        "tail_no_new_answer_pct": share(lambda r: r[0] == "no new"),
        "continue_if_first_correct_pct": rate(lambda r: r[1], cont),
        "continue_if_first_wrong_pct": rate(lambda r: not r[1], cont),
        "reward_if_stop_pct": rate(lambda r: not cont(r), lambda r: r[2]),
        "reward_if_continue_pct": rate(cont, lambda r: r[2]),
        "correct_first_overwritten_pct": rate(lambda r: r[1], lambda r: not r[2]),
        "wrong_first_rescued_pct": rate(lambda r: not r[1], lambda r: r[2]),
    }
    tails = [r for r in rows if cont(r)]
    out["reward_neutral_tail_pct"] = (100 * sum(1 for r in tails if r[0] != "changes") / len(tails)
                                      if tails else None)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = [("base", args.collection / "test" / "base-test.json", "test")]
    sources += [(p.name.rsplit("-validation.json", 1)[0], p, "validation")
                for p in sorted((args.collection / "validation").glob("*-validation.json"))]
    results = []
    for name, path, split in sources:
        if path.exists():
            d = diagnose(path)
            if d:
                results.append({"run": name, "split": split, **d})
    keys = list(results[0])
    with (args.output / "lock_in_diagnostics.csv").open("w") as handle:
        handle.write(",".join(keys) + "\n")
        for r in results:
            handle.write(",".join(f"{r[k]:.2f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    fmt = lambda v: "—" if v is None else f"{v:.0f}"  # noqa: E731
    lines = [
        "Lock-in diagnostics from saved evaluation records (validation split; the untrained model on test). "
        "Percentages of answered responses. The reward scores the last final answer, so only tails that "
        "change the answer can change the reward.", "",
        "| Run | Stop | Tail changes answer | Tail repeats answer | Tail, no new answer | Reward-neutral tails "
        "| Continue if 1st correct | Continue if 1st wrong | Reward if stop | Reward if continue "
        "| Correct 1st overwritten |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        lines.append(" | ".join([f"| {r['run']}"] + [fmt(r[k]) for k in (
            "stop_pct", "tail_changes_answer_pct", "tail_repeats_answer_pct", "tail_no_new_answer_pct",
            "reward_neutral_tail_pct", "continue_if_first_correct_pct", "continue_if_first_wrong_pct",
            "reward_if_stop_pct", "reward_if_continue_pct", "correct_first_overwritten_pct")]) + " |")
    (args.output / "lock_in_diagnostics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
