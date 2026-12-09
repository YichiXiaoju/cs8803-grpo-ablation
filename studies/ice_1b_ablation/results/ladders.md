Accuracy (%) as DAPO-style components are added one after another, per update schedule. Step change is measured on the seeds both rungs have; a missing value means the run has not finished.

**reuse, K=2, peak LR 5e-7**

| Arm | Adds | Validation (seeds) | Step change | Test (seeds) | Step change |
| --- | --- | --- | --- | --- | --- |
| E4C-K2 | GRPO with two updates per rollout (control) | 53.7 (42) | — | 55.0 (42) | — |
| E4-K2 | + Clip-Higher | 55.2 (42) | +1.51 | 57.6 (42) | +2.65 |
| E6-K2 | + Dynamic Sampling | 56.6 (42) | +1.42 | 57.2 (42) | -0.46 |
| E8-K2 | + token-level mean, overlong filtering and penalty | 55.5 (42) | -1.08 | 56.7 (42) | -0.51 |

**16 mini-batches, peak LR 1e-6**

| Arm | Adds | Validation (seeds) | Step change | Test (seeds) | Step change |
| --- | --- | --- | --- | --- | --- |
| E4C-MB16 | GRPO with 16 mini-batches per rollout (control) | 54.2 (42 43 44) | — | 54.2 (42 43 44) | — |
| E4-MB16 | + Clip-Higher | 53.1 (42 43 44) | -1.13 | 51.3 (42 43 44) | -2.94 |
| E6-MB16 | + Dynamic Sampling | 56.2 (42 43 44) | +3.19 | 56.4 (42 43 44) | +5.09 |
| E8-MB16 | + token-level mean, overlong filtering and penalty | 56.5 (42 43 44) | +0.27 | 57.5 (42 43 44) | +1.11 |
