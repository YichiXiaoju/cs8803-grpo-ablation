Validation split. Values are means over the seeds both sides have; per-seed values in brackets. Training-curve metrics need a training log, which seed-42 E0 lacks.

Role: *main claim* is what the paper sets out to show (for DAPO, accuracy; for Dr. GRPO, shorter wrong answers with accuracy kept); *mechanism* is the paper's reason why a component should work; *our check* tests our own setup.

| Paper | Role | Claim | Comparison (seeds) | Metric | Baseline / start | Treatment / end | Difference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dr. GRPO | main claim | Per-response length normalization makes wrong answers grow longer | E1 vs E0 (42) | mean tokens of wrong answers | 154.8 (154.8) | 192.0 (192.0) | +37.2 (+37.2) |
| Dr. GRPO | main claim | Per-response length normalization makes wrong answers grow longer | E3 vs E0 (42 43 44) | mean tokens of wrong answers | 179.6 (154.8 / 192.0 / 192.0) | 162.1 (160.7 / 158.2 / 167.5) | -17.5 (+5.83 / -33.8 / -24.5) |
| Dr. GRPO | main claim: accuracy should not drop | Dividing by the group reward std biases training; removing it is safe | E2 vs E0 (42 43 44) | accuracy (%) | 52.1 (54.0 / 49.0 / 53.3) | 55.4 (56.5 / 55.2 / 54.5) | +3.29 (+2.47 / +6.20 / +1.19) |
| Dr. GRPO | main claim: accuracy should not drop | The unbiased objective (E1 + E2) keeps GRPO's accuracy | E3 vs E0 (42 43 44) | accuracy (%) | 52.1 (54.0 / 49.0 / 53.3) | 50.4 (55.5 / 50.0 / 45.6) | -1.75 (+1.51 / +0.94 / -7.71) |
| DAPO | mechanism | Many groups have identical rewards and give no gradient | E0, start → end (43 44) | groups with identical rewards (%), first vs last 10% of training | 73.5 (92.5 / 54.5) | 55.3 (50.9 / 59.7) | -18.2 (-41.6 / +5.25) |
| DAPO | main claim | Dynamic Sampling (drop those groups, resample) improves accuracy | E5 vs E0 (42 43 44) | accuracy (%) | 52.1 (54.0 / 49.0 / 53.3) | 56.7 (58.9 / 55.2 / 56.1) | +4.63 (+4.89 / +6.14 / +2.84) |
| DAPO | mechanism | Policy entropy collapses during GRPO training | E0, start → end (43 44) | token entropy, first vs last 10% of training | 0.28 (0.19 / 0.37) | 0.13 (0.15 / 0.11) | -0.14 (-0.03 / -0.26) |
| DAPO | mechanism | Clip-Higher needs ratios that reach the clip bounds (reuse, K=2) | E4-K2 vs E4C-K2 (42) | tokens outside the clip range (%) | 0.17 (0.17) | 0.22 (0.22) | +0.05 (+0.05) |
| DAPO | mechanism | Clip-Higher keeps entropy up | E4-K2 vs E4C-K2 (42) | token entropy, last 10% of training | 0.11 (0.11) | 0.16 (0.16) | +0.05 (+0.05) |
| DAPO | main claim | Clip-Higher improves accuracy | E4-K2 vs E4C-K2 (42) | accuracy (%) | 53.7 (53.7) | 55.2 (55.2) | +1.51 (+1.51) |
| DAPO | mechanism | Clip-Higher needs ratios that reach the clip bounds (DAPO's mini-batch schedule) | E4-MB16 vs E4C-MB16 (42 43 44) | tokens outside the clip range (%) | 0.29 (0.35 / 0.17 / 0.34) | 0.23 (0.28 / 0.16 / 0.25) | -0.06 (-0.07 / -0.01 / -0.09) |
| DAPO | mechanism | Clip-Higher keeps entropy up (DAPO's mini-batch schedule) | E4-MB16 vs E4C-MB16 (42 43 44) | token entropy, last 10% of training | 0.23 (0.19 / 0.22 / 0.30) | 0.55 (1.18 / 0.23 / 0.24) | +0.32 (+0.99 / +0.01 / -0.06) |
| DAPO | main claim | Clip-Higher improves accuracy (DAPO's mini-batch schedule) | E4-MB16 vs E4C-MB16 (42 43 44) | accuracy (%) | 54.2 (56.9 / 54.3 / 51.4) | 53.1 (50.5 / 54.8 / 53.8) | -1.13 (-6.34 / +0.48 / +2.47) |
| DAPO | main claim | Token-level loss mean prevents unhealthy length growth | E7 vs E0 (42 43 44) | answers cut off at the cap (%) | 69.0 (7.42 / 99.7 / 100.0) | 99.9 (100.0 / 99.7 / 100.0) | +30.9 (+92.5 / +0.06 / +0.03) |
| DAPO | secondary claim | Token-level loss mean improves accuracy (paper: +1 on AIME) | E7 vs E0 (42 43 44) | accuracy (%) | 52.1 (54.0 / 49.0 / 53.3) | 51.0 (51.1 / 49.5 / 52.4) | -1.11 (-2.93 / +0.43 / -0.82) |
| DAPO | main claim | The combined recipe beats GRPO | E8-K2 vs E0 (42) | accuracy (%) | 54.0 (54.0) | 55.5 (55.5) | +1.54 (+1.54) |
| DAPO | main claim | The combined recipe beats GRPO (DAPO's mini-batch schedule) | E8-MB16 vs E0 (42 43 44) | accuracy (%) | 52.1 (54.0 / 49.0 / 53.3) | 56.5 (54.9 / 56.8 / 57.8) | +4.42 (+0.94 / +7.76 / +4.55) |
| Lock-in | our check | The overlong penalty, gated to mixed-correctness groups, prevents lock-in | E0-OPG vs E0 (42 43 44) | answers cut off at the cap (%) | 69.0 (7.42 / 99.7 / 100.0) | 3.54 (3.58 / 4.07 / 2.96) | -65.5 (-3.84 / -95.6 / -97.0) |
| Lock-in | our check | The gated overlong penalty keeps accuracy | E0-OPG vs E0 (42 43 44) | accuracy (%) | 52.1 (54.0 / 49.0 / 53.3) | 56.0 (56.1 / 55.6 / 56.3) | +3.91 (+2.05 / +6.60 / +3.07) |
| Lock-in | our check | Lock-in needs gradient on the answer tail (exploratory) | E0-TM vs E0 (42 43 44) | answers cut off at the cap (%) | 69.0 (7.42 / 99.7 / 100.0) | 20.1 (9.33 / 9.81 / 41.2) | -48.9 (+1.91 / -89.9 / -58.8) |
| Lock-in | our check | No gradient on the answer tail keeps accuracy (exploratory) | E0-TM vs E0 (42 43 44) | accuracy (%) | 52.1 (54.0 / 49.0 / 53.3) | 52.2 (56.7 / 53.1 / 46.7) | +0.09 (+2.70 / +4.10 / -6.54) |
| Length cap | our check | Lock-in at the cap is caused by the 192-token limit | E0-L512 vs E0 (42) | answers cut off at the cap (%) | 7.42 (7.42) | 5.66 (5.66) | -1.76 (-1.76) |
| Length cap | our check | Token-level mean behaves differently with room for longer answers | E7-L512 vs E7 (42) | accuracy (%) | 51.1 (51.1) | 44.9 (44.9) | -6.17 (-6.17) |
