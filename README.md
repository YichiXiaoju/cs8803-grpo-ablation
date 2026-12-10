# CS 8803 · Team T26 — What Dr. GRPO and DAPO Change in GRPO

**A component ablation on OLMo 2 1B and GSM8K under a matched token budget**

Georgia Tech · Deep Reinforcement Learning

[Key results](#key-results) · [Experiment setup](#experiment-setup) · [Reproduce on ICE](#reproducing-the-runs) · [Full results and figures](studies/ice_1b_ablation/results/)

We study which changes from Dr. GRPO and DAPO transfer to a small-model, short-answer setting. Each arm starts from the same OLMo 2 1B checkpoint and targets **3,453,024 generated completion tokens**, including rejected Dynamic Sampling groups.

## Key results

![GSM8K validation accuracy and the number of seeds that hit length-cap lock-in for seven experiment arms.](docs/figures/results-overview.png)

*Selected arms from the three-seed study. See [per-run results](studies/ice_1b_ablation/results/runs.csv) and [aggregate results](studies/ice_1b_ablation/results/arms.csv) for validation, held-out test and seed-level detail.*

- **Dynamic Sampling gave the largest validation gain among the three-seed arms.** It improved all three seeds, lifting mean accuracy from 52.1% to 56.7% (**+4.6 percentage points**).
- **The full DAPO-style recipe under its mini-batch schedule reached 56.5% on validation and 57.5% on test.** Dynamic Sampling was the largest increment in the cumulative ablation (**+3.2 points** on validation).
- **Two interventions prevented validation length-cap lock-in across three seeds.** The GRPO baseline locked in on 2 of 3 seeds. Answer-tail masking brought this to 0 of 3 at 52.2% validation accuracy. The mixed-group overlong penalty also brought it to 0 of 3 and reached **56.0%**.

### How DAPO’s components add up

![Cumulative DAPO component ablation showing validation accuracy across three seeds per step](studies/ice_1b_ablation/results/dapo_ladder.png)

*The original DAPO study (left) uses Qwen2.5-32B on AIME 2024. Our study (right) uses OLMo 2 1B on GSM8K, adds the components in a different order and shows three seeds per step. Clip-Higher shifts our validation mean by −1.1 points before Dynamic Sampling adds +3.2.*

### Length-cap lock-in during training

![Training truncation over time for baseline GRPO, the mixed-group overlong penalty, and answer-tail masking](studies/ice_1b_ablation/results/lock_in_checks.png)

*Both interventions reduce the share of training completions that hit 192 tokens. Thin lines show individual seeds. The baseline curves use the two E0 seeds with training logs. The validation lock-in counts above use all three seeds.*

[Full validation figure](studies/ice_1b_ablation/results/accuracy_validation.pdf) · [Full test figure](studies/ice_1b_ablation/results/accuracy_test.pdf) · [All figure captions](studies/ice_1b_ablation/results/FIGURES.md) · [DAPO ladder](studies/ice_1b_ablation/results/ladders.md) · [Lock-in diagnostics](studies/ice_1b_ablation/results/lock_in_diagnostics.md)

<details>
<summary>Full accuracy table</summary>

Per-answer accuracy uses 879 questions × 4 samples. Values are means over training seeds, with ranges in brackets. "Locked in" counts seeds whose answers run to the 192-token cap (validation truncation above 90%).

| Arm | Seeds | Validation | Test | Locked in |
| --- | --- | --- | --- | --- |
| Base model, untrained | — | — | 8.1 | — |
| E0 GRPO | 42, 43, 44 | 52.1 (49.0–54.0) | 50.7 (47.0–54.5), seeds 43–44 | 2 of 3 |
| E1 fixed denominator | 42 | 50.9 | 51.1 | 1 of 1 |
| E2 no std scaling | 42, 43, 44 | 55.4 (54.5–56.5) | 54.9 (53.2–56.9) | 2 of 3 |
| E3 Dr. GRPO core | 42, 43, 44 | 50.4 (45.6–55.5) | 50.2 (44.8–55.0) | 0 of 3 |
| E5 Dynamic Sampling | 42, 43, 44 | **56.7** (55.2–58.9) | **56.4** (54.8–58.0) | 1 of 3 |
| E7 token-level mean | 42, 43, 44 | 51.0 (49.5–52.4) | 51.3 (49.8–54.1) | 3 of 3 |
| E4C / E4 (K=4) | 42 | 0.0 / 0.0 (diverged) | 0.0 / 0.0 | — |
| E6 / E8 (K=4) | 42 | 37.4 / 40.8 | 34.7 / 39.4 | 1 / 0 |
| E4C-K2 / E4-K2 | 42 | 53.7 / 55.2 | 55.0 / 57.6 | 0 / 0 |
| E6-K2 / E8-K2 | 42 | 56.6 / 55.5 | 57.2 / 56.7 | 0 / 0 |
| E4C-MB16 mini-batch control | 42, 43, 44 | 54.2 (51.4–56.9) | 54.2 (52.7–55.7) | 1 of 3 |
| E4-MB16 mini-batch + Clip-Higher | 42, 43, 44 | 53.1 (50.5–54.8) | 51.3 (50.0–53.5) | 0 of 3 |
| E6-MB16 mini-batch + Clip-Higher + DS | 42, 43, 44 | 56.2 (54.4–57.9) | 56.4 (55.0–57.7) | 0 of 3 |
| E8-MB16 DAPO-style, mini-batches | 42, 43, 44 | **56.5** (54.9–57.8) | **57.5** (55.7–58.4) | 0 of 3 |
| E0-L512 / E7-L512 (512 cap) | 42 | 50.9 / 44.9 | 51.2 / 43.3 | 0 / 0 |
| E0-TM no gradient on the answer tail | 42, 43, 44 | 52.2 (46.7–56.7) | 52.0 (46.8–58.1) | 0 of 3 |
| E0-OPG overlong penalty in mixed groups | 42, 43, 44 | 56.0 (55.6–56.3) | 56.5 (55.8–57.7) | 0 of 3 |

The test split of the seed-42 E0 is missing because its model is kept outside this study's directory.

</details>

<details>
<summary>Detailed findings and sensitivity checks</summary>

Arms with one seed (E1, K=2, K=4, 512-token cap) are marked as such.

1. **Dynamic Sampling** beats E0 on every seed (+4.6 on validation, +2.8 to +6.1 per seed). In E0, 50–60% of groups give no gradient late in training, and one seed spent half its budget with almost every group all wrong.
2. **The DAPO-style recipe with DAPO's update schedule** (E8-MB16) beats E0 on every seed (+4.4 on validation; +0.9, +7.8, +4.6 per seed), has the best test accuracy of the three-seed arms, and never locks in. It matches Dynamic Sampling alone (E5, 56.7 / 56.4), so in this setting its gain comes mainly from Dynamic Sampling. On seed 42 alone it looked 4 points worse than E5; the other two seeds reverse that. Adding DAPO's components one at a time under its schedule (`ladders.md`, three seeds per rung) gives 54.2 for the control, −1.1 for Clip-Higher, +3.2 for Dynamic Sampling and +0.3 for the remaining components on validation (test: −2.9, +5.1, +1.1). Our order differs from DAPO's, which adds Dynamic Sampling last. As in DAPO's Table 1, Dynamic Sampling is the largest single step; unlike it, Clip-Higher does not help.

3. **Not dividing by the reward std** (E2) is better than E0 on every seed (+3.3). The full Dr. GRPO objective (E3) is not (−1.7, range 45.6–55.5). With one seed, E3 looked better than E0: three seeds reverse that.
4. **Lock-in at the length cap.** Locked-in runs never stop with EOS and spend 35–61% of each answer after the first final answer, repeating it or inventing a new question. There are two kinds: repeating the final answer (E0-s43, E1, E2-s43/s44, E7) and writing new text without a second answer (E0-s44, E5-s43, E6, E7-s43/s44). Once entered, the state usually persists (one E3 seed recovered). Saved evaluation records (`scripts/diagnose_lock_in.py`, `lock_in_diagnostics.md`) suggest why. The untrained model continues after 47% of its answers, usually with a new, different answer, which overwrites 36% of its correct first answers; since the reward scores the last answer, continuing is penalized early in training. In locked-in runs, 97–100% of tails repeat the answer or add no new one, so they no longer change the reward, and continuing is equally likely after right and wrong answers. Our hypothesis: once tails are reward-neutral nothing pulls the policy back toward stopping, so the stop decision drifts and can be absorbed at always-continue. Two single-change checks on E0 test this. Removing the gradient on the tail except the stop-or-continue token (E0-TM) cuts lock-in from 2 of 3 seeds to none (truncation 20% vs. 69% on validation; seed 44 reached 78% mid-training and fell back to 41%) at the same accuracy, so the tail's gradient does contribute; with three seeds and runs that diverge from step one, this is suggestive. DAPO's soft overlong penalty alone (E0-OP) backfires: in all-wrong groups the only signal left is to be shorter, and all three seeds collapsed to answers of 7–21 tokens with no group carrying a gradient (runs stopped after about an hour; logs kept). Applying the penalty only within mixed-correctness groups (E0-OPG), as Dynamic Sampling effectively does in E8, prevents lock-in on all three seeds (truncation 3.5% vs. 69% on validation; answers about 120 tokens) and beats E0 on every seed (+3.9 on validation; +2.1, +6.6, +3.1 per seed), on par with E5 and E8-MB16. Part of that gain is budget: locked-in runs spend about 40% of their tokens after the answer. Seed 42 of E0 never locked in, and E0-OPG still adds 2.1 points there. It depends on the seed, happens to every token-level-mean seed (E7) and the fixed-denominator run (E1), and never with DAPO's overlong penalty (E8, E8-K2). The one-shot prompt, whose example answer is followed by `Question:`, invites the continuation.

5. **Update schedule decides whether Clip-Higher can act.** Training on the same rollout K=4 times at the E0 learning rate diverges, for the symmetric-clip control too. At K=2 and half the learning rate the runs are healthy, but only about 0.1–0.2% of tokens reach a clip bound, so Clip-Higher has little to change (+1.5 on validation, one seed). With DAPO's mini-batch schedule (`-MB16`) about 1.4% of tokens reach a bound early in training (0.3% over the whole run). Even there, Clip-Higher has no consistent effect over three seeds: −1.1 points on validation (−6.3, +0.5, +2.5 per seed). Only seed 42 shows DAPO's entropy effect, and it overshoots (final entropy 1.18 vs. 0.19, with the largest accuracy drop); in seeds 43 and 44 entropy matches the control. The share of tokens reaching a clip bound falls from about 1.4% early in training to 0.2–0.35% over the run, so the upper bound rarely binds.
6. **A 512-token cap** (seed 42) does not lock E0 in: early in training 78% of rollouts reach the cap, as for the untrained model, then about 5%. Answers grow to about 280 tokens of reasoning, and accuracy is 3 points lower than with 192 tokens, with half the optimizer steps under the same budget. Seed 42 did not lock in at 192 tokens either, so this does not show whether a longer cap prevents lock-in. With the token-level mean (E7-L512), entropy climbs from 0.4 to 3.4 in the second half of training while the reward stays flat, and accuracy falls to 44.9%: the opposite of the stabilizing effect DAPO reports for long responses, in one seed.

Details: [`studies/ice_1b_ablation/`](studies/ice_1b_ablation/README.md) and [`studies/ice_1b_ablation/DAPO_ARMS.md`](studies/ice_1b_ablation/DAPO_ARMS.md).

</details>

## Experiment setup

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
| E0-OP | DAPO’s soft overlong penalty on E0. This arm collapsed and was stopped early. | — |
| E0-TM | Mask the gradient after the first final answer, keeping the next token’s stop-or-continue signal | — |
| E0-OPG | Apply the soft overlong penalty only to groups with mixed correctness | — |
| `-MB16` | E4C/E4/E6/E8 with DAPO's update schedule: 16 prompts sampled at once and spent over 16 optimizer steps, each completion used once (TRL `steps_per_generation`), peak LR 1e-6 | DAPO |
| `-L512` | E0 and E7 with a 512-token cap, as a length-cap sensitivity check | — |

### Shared protocol

- Model: `allenai/OLMo-2-0425-1B` at a pinned revision.
- Data: one fixed 80/10/10 split of GSM8K train+test (seed 42, SHA-256 checked); 879 validation and 879 test questions.
- Reward: binary exact final-answer match (`src/grpo_ablation/rewards.py`).
- Sampling: 4 completions per prompt, temperature 0.8, top-p 0.95, 192-token default cap.
- Optimization: full-parameter BF16, no KL (β = 0), peak LR 1e-6 by default.
- Budget: **3,453,024 generated completion tokens per arm**, including rejected Dynamic Sampling groups. The LR schedule follows E0's linear decay mapped onto cumulative tokens.
- Evaluation: every arm on the same questions with fixed seeds. Validation is used for analysis; the test split is evaluated once per final model.

Seeds 43 and 44 change only the training seed.

The study includes 44 trained runs with validation results. Three seeds (42–44) cover E0, E2, E3, E5, E7, all four `-MB16` arms, E0-TM and E0-OPG. E1, the K=4 and K=2 arms, and the 512-token-cap pair use seed 42. The held-out test result for the archived seed-42 E0 run is unavailable.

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
# Multi-update arms with DAPO's mini-batch schedule (also E4C-MB16, E6-MB16, E8-MB16).
sbatch scripts/ice_olmo_1b_ablation.sbatch E4-MB16 "$PWD" train 43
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

## Regenerating results

Collect the raw outputs on ICE and copy the archive locally to regenerate the tables and figures.

```bash
bash scripts/collect_ice_1b_results.sh /tmp/ice-1b-results.tgz    # on ICE: evaluation records, summaries, and training logs
mkdir results-raw && tar xzf ice-1b-results.tgz -C results-raw     # locally, after copying the archive
results_dir=studies/ice_1b_ablation/results
PYTHONPATH=src python scripts/analyze_ice_1b_results.py --collection results-raw --output "$results_dir"
PYTHONPATH=src python scripts/diagnose_lock_in.py --collection results-raw --output "$results_dir"
```

The commands produce the following files.
- `runs.csv`: one row per run and split, with accuracy, pass@4, parse and truncation rates, mean length of correct and of wrong answers, answer-repetition rate, accuracy when the first rather than the last `Final answer:` is scored, how often answers stop with EOS and how much text follows the first answer, optimizer steps, rejected tokens, share of groups with identical rewards and token entropy (first and last 10% of training), share of tokens outside the clip range, and training hours.
- `arms.csv`: mean, SD and range over seeds, plus how many seeds locked in at the length cap.
- `claims.csv` and `claims.md`: each claim of Dr. GRPO and DAPO next to the matching measurement here, with per-seed differences on the seeds both arms share. Each row is marked as the paper's main claim, its mechanism, or our own check.
- `lock_in_diagnostics.csv` and `.md` (`scripts/diagnose_lock_in.py`): how responses continue after their first answer and how that affects the reward.
- `ladders.csv` and `ladders.md`: DAPO-style cumulative ablation (control, + Clip-Higher, + Dynamic Sampling, + the rest of E8) for both update schedules.
- Figures, each as a vector PDF for the report and a PNG (`scripts/ice_1b_figures.py`): `accuracy_*`, `length_by_correctness_validation`, `length_curves`, `zero_gradient_groups`, `entropy_curves`, `truncation_curves`, `multi_update_*` and `length_cap_sensitivity`. The analysis also generates `reward_vs_budget` from training logs and their completion-token ledgers when available. `FIGURES.md` holds a suggested caption for each.

Per-answer records are about 3 MB per run and are stored on ICE.

## Known limitations

- These runs use 1B parameters, short GSM8K answers and 4 rollouts per update. DAPO used 32B, AIME-level problems, 16 samples per prompt and about 20k-token responses. Components designed for long reasoning, such as overlong shaping and the token-level mean, are tested outside their intended regime.
- E1 and the K=4 and K=2 multi-update arms have one seed. Validation accuracy varies by about 5 points across E0 seeds, more than most single-seed differences.
- The seed-42 E0 was trained with `scripts/train_ice_grpo.py`; every other run uses `scripts/train_ice_ablation.py`. The LR schedule and budget are identical.
- E4C and E7 each resumed once after an abnormal stop. Updates lost after the last checkpoint were still charged to the budget, which is under 1% of the tokens.
- The verifier scores the last `Final answer:`. If the model writes a second invented problem, a correct first answer can be overwritten. This changes trained models' accuracy by at most 0.8 points, but the untrained base model scores 8.1% this way and 12.0% when its first answer is scored.
- The prompt is a one-shot example whose answer is followed by a new `Question:`, and generation stops only at EOS or the cap. This favors continuing after the answer (see the length-cap lock-in analysis). Changing it would require rerunning every arm.
- The training logs record length for all answers together, so Dr. GRPO's main evidence, the growth of wrong answers' length during training, can only be checked on the final models.
- TRL's `num_iterations` trains on the same rollout K times, which is more off-policy than DAPO's mini-batches; the `-MB16` arms use DAPO's schedule instead.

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

- [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300)
- [Understanding R1-Zero-Like Training (Dr. GRPO)](https://arxiv.org/abs/2503.20783)
- [DAPO](https://arxiv.org/abs/2503.14476)
- [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer)
