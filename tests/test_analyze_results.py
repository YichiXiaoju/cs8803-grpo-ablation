"""Metrics and claim table of scripts/analyze_ice_1b_results.py on a tiny synthetic collection."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_ice_1b_results import aggregate, claims, collect  # noqa: E402


def completion(response, reward, tokens, finish="stop"):
    return {"response": response, "parsed_answer": None, "reward": reward,
            "generated_tokens": tokens, "finish_reason": finish}


def write_eval(root, name, split, groups, cap=192):
    n = sum(len(g["completions"]) for g in groups)
    correct = sum(c["reward"] for g in groups for c in g["completions"])
    summary = {"completion_accuracy": correct / n, "first_sample_accuracy": 0.0, "pass_at_4": 0.0,
               "parse_rate": 1.0, "truncation_rate": sum(c["finish_reason"] == "length" for g in groups
                                                         for c in g["completions"]) / n}
    path = root / split / f"{name}-{split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"max_new_tokens": cap, "indices": [[split, i] for i in range(len(groups))]}
    path.write_text(json.dumps({"summary": summary, "manifest": manifest, "groups": groups}))


def write_run(root, name, zero_std, entropy):
    run = root / "runs" / name
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({"status": "budget_reached", "optimizer_steps": 10,
                                                  "attempted_completion_tokens": 100,
                                                  "rejected_completion_tokens": 0}))
    history = [{"loss": 0.0, "reward": 0.5, "completions/clipped_ratio": 0.0, "step_time": 1.0,
                "frac_reward_zero_std": z, "entropy": e} for z, e in zip(zero_std, entropy)]
    (run / "trainer_state-final.json").write_text(json.dumps({"log_history": history}))


def group(truth, completions):
    return {"dataset_source": "test", "dataset_index": 0, "truth": truth, "completions": completions}


def test_length_split_first_marker_and_claims(tmp_path):
    overwritten = "Final answer: 8\nQuestion: invented\nFinal answer: 32"
    e0 = [group("8", [completion("Final answer: 8", 1.0, 100),
                      completion(overwritten, 0.0, 180),
                      completion("Final answer: 5", 0.0, 160),
                      completion("x" * 10, 0.0, 192, "length")])]
    e5 = [group("8", [completion("Final answer: 8", 1.0, 110), completion("Final answer: 8", 1.0, 130),
                      completion("Final answer: 5", 0.0, 150), completion("Final answer: 9", 0.0, 170)])]
    write_eval(tmp_path, "E0-s43", "validation", e0)
    write_eval(tmp_path, "E5-s43", "validation", e5)
    write_eval(tmp_path, "base", "test", e0)  # test-only runs are collected too
    write_run(tmp_path, "E0-s43", zero_std=[0.9] * 10 + [0.5] * 10, entropy=[0.4] * 10 + [0.1] * 10)
    write_run(tmp_path, "E5-s43", zero_std=[0.3] * 20, entropy=[0.3] * 20)

    rows = collect(tmp_path)
    assert {(r["run"], r["split"]) for r in rows} == {("E0-s43", "validation"), ("E5-s43", "validation"),
                                                       ("base", "test")}
    e0_row = next(r for r in rows if r["run"] == "E0-s43")
    assert e0_row["accuracy_pct"] == 25.0
    assert e0_row["first_marker_accuracy_pct"] == 50.0
    assert e0_row["correct_mean_tokens"] == 100
    assert e0_row["wrong_mean_tokens"] == (180 + 160 + 192) / 3
    assert round(e0_row["wrong_truncation_pct"], 4) == round(100 / 3, 4)
    # Only the overwritten response keeps going after its first answer (1 of 3 with a marker).
    tail = "\nQuestion: invented\nFinal answer: 32"
    assert round(e0_row["text_after_answer_pct"], 6) == round(100 * len(tail.strip()) / len(overwritten) / 3, 6)
    assert e0_row["stopped_with_eos_pct"] == 75.0
    assert e0_row["zero_std_groups_pct_start"] == 90.0
    assert e0_row["zero_std_groups_pct_end"] == 50.0
    assert e0_row["entropy_start"] == 0.4 and e0_row["entropy_end"] == 0.1

    by_claim = {(c["claim"], c["comparison"]): c for c in claims(rows)}
    ds = by_claim[("Dynamic Sampling (drop those groups, resample) improves accuracy", "E5 vs E0")]
    assert ds["seeds"] == "43" and ds["diff_mean"] == 25.0 and ds["seeds_with_positive_diff"] == "1/1"
    assert ds["role"] == "main claim"
    zero = by_claim[("Many groups have identical rewards and give no gradient", "E0, start → end")]
    assert zero["baseline_mean"] == 90.0 and zero["treatment_mean"] == 50.0
    assert zero["role"] == "mechanism"
    assert all(c["comparison"] != "E7 vs E0" for c in claims(rows))  # arms without data are skipped

    arms = {(a["label"], a["split"]): a for a in aggregate(rows)}
    assert arms[("E0", "validation")]["locked_in_seeds"] == 0


def test_running_evaluation_is_skipped(tmp_path):
    g = group("8", [completion("Final answer: 8", 1.0, 100)] * 4)
    write_eval(tmp_path, "E5", "validation", [g])
    data = json.loads((tmp_path / "validation" / "E5-validation.json").read_text())
    data["manifest"]["indices"].append(["validation", 1])  # one question still missing
    (tmp_path / "validation" / "E5-validation.json").write_text(json.dumps(data))
    assert collect(tmp_path) == []


def test_clip_activity_and_ladder(tmp_path):
    from analyze_ice_1b_results import ladders
    g = lambda acc: [group("8", [completion("Final answer: 8", 1.0, 100)] * acc  # noqa: E731
                           + [completion("Final answer: 5", 0.0, 100)] * (4 - acc))]
    for name, acc in (("E4C-MB16", 2), ("E4-MB16", 3), ("E4C-MB16-s43", 1), ("E4-MB16-s43", 3)):
        write_eval(tmp_path, name, "validation", g(acc))
    run = tmp_path / "runs" / "E4-MB16"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({"status": "budget_reached"}))
    history = [{"loss": 0.0, "clip_ratio/region_mean": r, "clip_ratio/high_mean": r / 2,
                "clip_ratio/low_mean": r / 2, "num_tokens": n, "reward": 0.1 * i}
               for i, (r, n) in enumerate([(0.0, 10), (0.02, 20), (0.04, 30), (0.0, 40)])]
    (run / "trainer_state-final.json").write_text(json.dumps({"log_history": history}))
    rows = collect(tmp_path)
    e4 = next(r for r in rows if r["run"] == "E4-MB16")
    assert round(e4["clipped_tokens_region_pct"], 6) == 1.5 and e4["steps_with_clipping_pct"] == 50.0
    mb = [r for r in ladders(rows) if r["schedule"].startswith("16")]
    assert [r["arm"] for r in mb] == ["E4C-MB16", "E4-MB16", "E6-MB16", "E8-MB16"]
    assert mb[0]["validation_mean"] == 37.5 and "validation_step_change" not in mb[0]
    assert mb[1]["validation_step_change"] == 37.5  # (+25 on seed 42, +50 on seed 43) / 2
    assert "validation_mean" not in mb[2]  # unfinished rungs stay empty


def test_reward_progress_uses_completion_budget_and_counts_rejected_groups(tmp_path):
    from analyze_ice_1b_results import add_completion_budget_progress, binned

    history = [{"step": 1, "num_tokens": 60, "reward": 0.25},
               {"step": 2, "num_tokens": 85, "reward": 0.50},
               {"step": 3, "num_tokens": 100, "reward": 0.75}]
    (tmp_path / "summary.json").write_text(json.dumps({"target_completion_tokens": 100}))
    assert add_completion_budget_progress(tmp_path, history) == []

    # Step 0 rejects its first group. Step 2 only rejects, so its attempted
    # tokens count toward the run's budget without producing a reward log.
    attempts = [(0, False, 10), (0, True, 20), (1, True, 55), (2, False, 101)]
    ledger = [{"optimizer_step_before": step, "accepted": accepted, "cumulative_completion_tokens": total}
              for step, accepted, total in attempts]
    (tmp_path / "rollout_tokens.jsonl").write_text("\n".join(map(json.dumps, ledger)))
    plotted = add_completion_budget_progress(tmp_path, history)
    assert [row["completion_budget_fraction"] for row in plotted] == [0.2, 0.55]
    xs, ys = binned(plotted, "reward", bins=4, progress_key="completion_budget_fraction")
    assert (xs, ys) == ([12.5, 62.5], [0.25, 0.50])
