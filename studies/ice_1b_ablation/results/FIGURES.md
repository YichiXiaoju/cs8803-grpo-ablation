# Figures

Each figure exists as a vector PDF (for the report) and a PNG. Suggested captions:

**accuracy_validation.pdf** — GSM8K validation accuracy of every arm (879 questions, 4 samples each). Open circles are training seeds, the vertical bar is their mean and the shaded line their range; filled circles are arms with one seed. The dashed line marks the E0 mean. Values below 30% are shown at the left edge. K: updates per rollout; MB16: DAPO's mini-batch schedule; DS: Dynamic Sampling.

**accuracy_test.pdf** — GSM8K test accuracy of every arm (879 questions, 4 samples each). Open circles are training seeds, the vertical bar is their mean and the shaded line their range; filled circles are arms with one seed. The dashed line marks the E0 mean. Values below 30% are shown at the left edge. K: updates per rollout; MB16: DAPO's mini-batch schedule; DS: Dynamic Sampling.

**dapo_ladder.pdf** — Adding DAPO's components one after another. (a) DAPO's Table 1. (b) The same idea here, three seeds per rung (open circles; diamond = mean), under DAPO's 16-mini-batch schedule; numbers in brackets are the change from the rung above. In both, Dynamic Sampling gives the largest step; here Clip-Higher does not help. Panel (b) is a dot plot, so its axis need not start at zero.

**length_by_correctness_validation.pdf** — Mean length of correct and of wrong answers on the validation split, one pair per training seed. Diamonds mark seeds whose answers run to the token cap (dashed line) whether right or wrong; diverged K=4 arms are omitted. The axis starts above zero.

**zero_gradient_groups.pdf** — Share of sampled groups whose four answers are all right or all wrong, so GRPO gets no gradient from them. For E5 the curve averages every attempted group, including those Dynamic Sampling rejects. Seed-42 E0 kept no training log.

**reward_vs_budget.pdf** — Training reward against the share of the generation budget used. Tokens of groups rejected by Dynamic Sampling count toward the budget, so both arms are compared at equal generation cost.

**entropy_curves.pdf** — Policy entropy during training. (a) With one update per rollout the importance ratio is 1 and clipping never acts. (b, c) Clip-Higher against its symmetric-clip control when each rollout is reused twice (b) or spent over 16 mini-batches as in DAPO (c).

**length_curves.pdf** — Mean completion length during training, all answers together (the training logs do not separate correct and wrong answers). Seeds that jump to the 192-token cap have locked in: they answer, then keep writing until the cap.

**truncation_curves.pdf** — Share of training rollouts cut off at the 192-token cap. Runs either stay near 10% or lock in at 100%.

**multi_update_reward.pdf** — Training reward of the multi-update arms under three update schedules. The DAPO-style arm (E8) is shown with its overlong penalty included; Dynamic Sampling curves average all attempted groups.

**multi_update_entropy.pdf** — Policy entropy of the multi-update arms. Under K=4 reuse at the E0 learning rate entropy rises to 2-3 nats and the policy produces unreadable text; K=2 and the mini-batch schedule stay stable.

**lock_in_checks.pdf** — Single-change checks on E0 for lock-in. (a) DAPO's soft overlong penalty alone. (b) No gradient on completion tokens after the first final answer, except the next token (stop or continue); the reward is unchanged. Exploratory: three seeds each.

**length_cap_sensitivity.pdf** — Completion length with a 192- and a 512-token cap at the same generation budget. If answers run to the larger cap as well, lock-in is not caused by the cap being too short.
