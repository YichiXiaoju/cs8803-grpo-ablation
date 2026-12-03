# CS 8803 DRL — GRPO / Dr. GRPO / DAPO component ablations (Team T26)

We train OLMo 2 1B Base on GSM8K with GRPO and change one design choice at a time, taken from Dr. GRPO and DAPO. Every arm uses the same generated-token budget. The goal is to see what each component does on its own in a small-model, short-answer, small-batch setting. This is **not** a replication of DAPO's 32B / AIME results.

**Status (2026-12-02):** 16 runs are trained and validated. Several runs are still on ICE: E2/E3 seeds 43–44, Clip-Higher reruns at K=2, E6/E8 at K=2, a 512-token-cap sensitivity pair, and held-out test evaluations. Results tables and figures are rebuilt by one command once those runs finish (see [Results](#results)).

## What is compared

All arms are relative to **E0**, the GRPO core: group reward standardization and a per-response loss mean.

| Arm | Change from E0 | Source |
| --- | --- | --- |
| E1 | Loss divided by a fixed length (192) instead of each response's length | Dr. GRPO |
| E2 | Rewards centred but not divided by the group standard deviation | Dr. GRPO |
| E3 | E1 + E2 | Dr. GRPO core |
| E5 | Dynamic Sampling: groups where all four answers agree are discarded and resampled; their tokens still count | DAPO |
| E7 | Token-level loss mean over the group | DAPO |
| E4C / E4 | K updates per rollout with clip bounds [0.8, 1.2] (control) vs. [0.8, 1.28] (Clip-Higher) | DAPO |
| E6 | E4 + Dynamic Sampling | DAPO |
| E8 | DAPO-style recipe: E7 + E4 + Dynamic Sampling + overlong filtering + soft overlong penalty | DAPO |
| `-K2` | Rerun of E4C/E4/E6/E8 with K=2 and peak LR 5e-7, because K=4 at 1e-6 diverged | — |
| `-L512` | E0 and E7 with a 512-token cap, as a length-cap sensitivity check | — |

**Shared setup.** The following are the same for every arm:
- Model: `allenai/OLMo-2-0425-1B` at a pinned revision.
- Data: one fixed 80/10/10 split of GSM8K train+test (seed 42, SHA-256 checked); 879 validation and 879 test questions.
- Reward: binary exact final-answer match (`src/grpo_ablation/rewards.py`).
- Sampling: 4 completions per prompt, temperature 0.8, top-p 0.95, 192-token cap.
- Optimization: full-parameter BF16, no KL (β = 0), peak LR 1e-6.
- Budget: **3,453,024 generated completion tokens per arm**, including rejected Dynamic Sampling groups. The LR schedule follows E0's linear decay mapped onto cumulative tokens.
- Evaluation: every arm on the same questions with fixed seeds. Validation is used for analysis; the test split is evaluated once per final model.

Seeds 43 and 44 change only the training seed.

## Installation

**Unit tests and analysis** (any machine, CPU is enough):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,analysis]" torch
pytest -q
```

To also run the TRL hook tests, install `trl==0.28.0 "transformers==4.57.6"`; otherwise those tests are skipped.

**Training and evaluation on Georgia Tech ICE** (one H100/H200 per run). Create the pinned environment once:

```bash
sbatch scripts/ice_olmo_1b_ablation_setup.sbatch "$PWD"   # builds ~/scratch/grpo-e0-ablation/env from environment-ice-train.yml
```

`environment-ice-train.yml` pins the exact versions used for every run: Python 3.11, torch 2.15.0, TRL 0.28.0, Transformers 4.57.6, Accelerate 1.15.0, Datasets 5.0.1. The trainer refuses to start under any other TRL version. Model and dataset caches live in scratch, never in the repository.

## Reproducing the runs

All jobs write to `~/scratch/grpo-e0-ablation/`: `runs/<run>/` holds the model, logs and summaries, `validation/<run>/` and `test/<run>/` hold the per-answer evaluation records, and job IDs are recorded in `jobs.tsv`.

```bash
# One arm, default seed 42 (E0..E8, E4C, E4-K2, E4C-K2, E6-K2, E8-K2, E0-L512, E7-L512).
# If the wall-clock limit is hit, the job resubmits itself and resumes from the last checkpoint.
sbatch scripts/ice_olmo_1b_ablation.sbatch E5 "$PWD"
# The same arm with another training seed (output: runs/E5-s43).
sbatch scripts/ice_olmo_1b_ablation.sbatch E5 "$PWD" train 43
# Validation evaluation is a separate job; submit it once the run's summary says budget_reached
# (or chain it with --dependency=afterok:<training job id>).
sbatch scripts/eval_ice_1b_ablation.sbatch E5 "$PWD" 43
# Batch launchers used for the study.
bash scripts/submit_ice_olmo_1b_ablations.sh        # E1 E2 E3 E5
bash scripts/submit_ice_dapo_ablations.sh primary   # E8 smoke test, then E7 E4C E4 E6 E8
bash scripts/submit_ice_dapo_ablations.sh seeds     # E0 E5 E7 with seeds 43 and 44
# Check that Clip-Higher actually clips for a given K and LR before trusting E4 vs E4C.
sbatch scripts/ice_clip_higher_probe.sbatch "$PWD" --iterations 2 --learning-rate 5e-7 --steps 128
# Final held-out test evaluation, once per finished model ("base" = untrained model).
sbatch scripts/eval_ice_1b_test.sbatch E5-s43 "$PWD"
```

Each arm takes about 4–7 GPU hours. Jobs resume from the latest checkpoint and continue in a new segment if they hit the wall-clock limit.

## Results

Regenerate every table and figure from the run outputs:

```bash
bash scripts/collect_ice_1b_results.sh /tmp/ice-1b-results.tgz    # on ICE: evaluation records and summaries, no weights
mkdir results-raw && tar xzf ice-1b-results.tgz -C results-raw     # locally, after copying the archive
PYTHONPATH=src python scripts/analyze_ice_1b_results.py --collection results-raw --output studies/ice_1b_ablation/results
```

This writes:
- `runs.csv`: one row per run and split, with accuracy, pass@4, parse and truncation rates, mean length of correct and of wrong answers, answer-repetition rate, accuracy when the first rather than the last `Final answer:` is scored, optimizer steps, rejected tokens, share of groups with identical rewards and token entropy (first and last 10% of training), and training hours.
- `arms.csv`: mean, SD and range over seeds, plus how many seeds locked in at the length cap.
- `claims.csv` and `claims.md`: each claim of Dr. GRPO and DAPO next to the matching measurement here, with per-seed differences on the seeds both arms share.
- Figures: `accuracy_*.png`, `length_by_correctness_validation.png`, `zero_gradient_groups.png`, `entropy_curves.png`, `truncation_curves.png`, `multi_update_*.png` and `length_cap_sensitivity.png`.

Per-answer records are about 3 MB per run, so they stay on ICE rather than in Git.

Current validation results (per-answer accuracy, 879 questions × 4 samples):

| Arm | Seeds | Accuracy % (mean, range) | Truncated at cap % |
| --- | --- | --- | --- |
| E0 GRPO | 42, 43, 44 | 52.1 (49.0–54.0) | 7 / 100 / 100 |
| E1 fixed denominator | 42 | 50.9 | 100 |
| E2 no std scaling | 42 | 56.5 | 7 |
| E3 Dr. GRPO core | 42 | 55.5 | 9 |
| E5 Dynamic Sampling | 42, 43, 44 | **56.7** (55.2–58.9) | 10 / 100 / 9 |
| E7 token-level mean | 42, 43, 44 | 51.0 (49.5–52.4) | 100 / 100 / 100 |
| E4C / E4 (K=4) | 42 | 0.0 / 0.0 (diverged) | — |
| E6 (K=4) | 42 | 37.4 | 100 |
| E8 DAPO-style (K=4) | 42 | 40.8 | 16 |

**Findings so far.** These are subject to the pending seeds and K=2 reruns.
1. Dynamic Sampling beats E0 for every seed: about +4.6 points on average.
2. Whether a run gets stuck generating up to the 192-token cap and repeating its final answer depends heavily on the seed. It happens to 2 of 3 E0 seeds as well, so the single-seed length effect of E1 should not be read as causal.
3. Reusing each rollout for K=4 updates at the E0 learning rate, with no KL, makes the policy diverge. The symmetric-clip control diverges too, so the collapse is caused by the reuse schedule, not by Clip-Higher. Dynamic Sampling keeps E6 and E8 out of the zero-gradient state where every answer is wrong.

Details: [`studies/ice_1b_ablation/`](studies/ice_1b_ablation/README.md) and [`studies/ice_1b_ablation/DAPO_ARMS.md`](studies/ice_1b_ablation/DAPO_ARMS.md).

## Known limitations

- These runs use 1B parameters, short GSM8K answers and 4 rollouts per update. DAPO used 32B, AIME-level problems, 16 samples per prompt and about 20k-token responses. Components designed for long reasoning, such as overlong shaping and the token-level mean, are tested outside their intended regime.
- E1, E2, E3, E4, E4C, E6 and E8 are single-seed until the pending runs finish. Validation accuracy varies by about 5 points across E0 seeds.
- The seed-42 E0 was trained with `scripts/train_ice_grpo.py`; every other run uses `scripts/train_ice_ablation.py`. The LR schedule and budget are identical.
- E4C and E7 each resumed once after an abnormal stop. Updates lost after the last checkpoint were still charged to the budget, which is under 1% of the tokens.
- The verifier scores the last `Final answer:`. If the model writes a second invented problem, a correct first answer can be overwritten. This affects 0.1–0.9% of answers depending on the arm.

## Repository map

```text
src/grpo_ablation/rewards.py        # strict GSM8K final-answer verifier
src/grpo_ablation/treatments.py     # arm definitions (single source of truth) and config validation
src/grpo_ablation/overlong.py       # DAPO soft overlong penalty
src/grpo_ablation/objective.py      # stand-alone advantage / clipping / loss-aggregation reference with tests
scripts/train_ice_ablation.py       # matched-token-budget trainer (TRL 0.28.0 GRPOTrainer subclass)
scripts/eval_ice_grpo.py            # fixed-protocol evaluation (validation or test split)
scripts/gsm8k_split.py              # deterministic 80/10/10 split with SHA-256 manifest
scripts/*.sbatch, scripts/submit_*  # ICE job wrappers and launchers
scripts/collect_ice_1b_results.sh   # pack run outputs on ICE
scripts/analyze_ice_1b_results.py   # tables and figures
configs/                            # base config, per-arm treatments, E0 token curve
studies/model_selection/            # pre-study choosing the 1B checkpoint
studies/ice_1b_ablation/            # protocol notes and generated results
docs/EXPERIMENT_PLAN.md, docs/TEAM.md
tests/                              # verifier, objective, treatment, overlong and trainer-hook tests
```

The model-selection pre-study (Apple Silicon, inference only) and the OLMo 2 7B pilot are documented in [`studies/model_selection/`](studies/model_selection/README.md) and [`docs/ice-grpo-pilot.md`](docs/ice-grpo-pilot.md).

## References

- DeepSeekMath (GRPO): https://arxiv.org/abs/2402.03300
- Dr. GRPO: https://arxiv.org/abs/2503.20783
- DAPO: https://arxiv.org/abs/2503.14476
- TRL GRPOTrainer: https://huggingface.co/docs/trl/grpo_trainer
