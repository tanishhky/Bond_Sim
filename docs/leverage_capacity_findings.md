# Leverage capacity across the four tiers (working notes)

> **Working notes, not findings.** Run on one revised data vintage (IMF Public Finances in Modern History, Dec 2025; WEO inflation), with stated parameter ranges, several of them placeholders (PARAMETERS.md P-21 to P-26). Nothing here has passed the thesis quality gate. Regenerate with `python scripts/leverage_capacity.py`.

## A. Does a path probability beat r - g at forecasting a debt surge?

Out-of-sample, expanding window, as_of 1995-2019, five-year horizon. A surge is a rise in the debt ratio of more than the threshold. Lower Brier and log loss are better; AUC 0.5 is a coin flip. Overlapping five-year windows make the effective sample much smaller than n.

### Threshold 10 points

**all** (events 161 of 380)

| Forecast | n | Brier | Log loss | AUC |
| --- | --- | --- | --- | --- |
| p_block | 380 | 0.317 | 1.022 | 0.588 |
| p_block_cal | 236 | 0.374 | 1.151 | 0.410 |
| p_logit_rg | 380 | 0.305 | 0.912 | 0.460 |
| p_logit_rg_d_pb | 380 | 0.299 | 0.990 | 0.559 |
| p_base_rate | 380 | 0.303 | 0.887 | 0.483 |

**T3** (events 43 of 100)

| Forecast | n | Brier | Log loss | AUC |
| --- | --- | --- | --- | --- |
| p_block | 100 | 0.294 | 0.867 | 0.558 |
| p_block_cal | 64 | 0.496 | 1.867 | 0.238 |
| p_logit_rg | 100 | 0.327 | 0.860 | 0.228 |
| p_logit_rg_d_pb | 100 | 0.228 | 0.682 | 0.690 |
| p_base_rate | 100 | 0.324 | 0.851 | 0.131 |

**T4** (events 51 of 130)

| Forecast | n | Brier | Log loss | AUC |
| --- | --- | --- | --- | --- |
| p_block | 130 | 0.353 | 1.180 | 0.533 |
| p_block_cal | 70 | 0.352 | 0.945 | 0.433 |
| p_logit_rg | 130 | 0.340 | 1.180 | 0.605 |
| p_logit_rg_d_pb | 130 | 0.349 | 1.408 | 0.613 |
| p_base_rate | 130 | 0.334 | 1.111 | 0.641 |

**own_currency** (events 67 of 150)

| Forecast | n | Brier | Log loss | AUC |
| --- | --- | --- | --- | --- |
| p_block | 150 | 0.300 | 0.989 | 0.684 |
| p_block_cal | 102 | 0.311 | 0.844 | 0.509 |
| p_logit_rg | 150 | 0.260 | 0.715 | 0.416 |
| p_logit_rg_d_pb | 150 | 0.303 | 0.832 | 0.430 |
| p_base_rate | 150 | 0.261 | 0.716 | 0.338 |

### Threshold 15 points

**all** (events 103 of 380)

| Forecast | n | Brier | Log loss | AUC |
| --- | --- | --- | --- | --- |
| p_block | 380 | 0.224 | 0.766 | 0.619 |
| p_block_cal | 232 | 0.321 | 1.118 | 0.454 |
| p_logit_rg | 320 | 0.250 | 0.758 | 0.439 |
| p_logit_rg_d_pb | 320 | 0.245 | 0.887 | 0.589 |
| p_base_rate | 320 | 0.248 | 0.740 | 0.467 |

**T3** (events 33 of 100)

| Forecast | n | Brier | Log loss | AUC |
| --- | --- | --- | --- | --- |
| p_block | 100 | 0.270 | 0.836 | 0.540 |
| p_block_cal | 60 | 0.465 | 1.990 | 0.210 |
| p_logit_rg | 100 | 0.295 | 0.816 | 0.229 |
| p_logit_rg_d_pb | 100 | 0.190 | 0.666 | 0.720 |
| p_base_rate | 100 | 0.295 | 0.786 | 0.097 |

**T4** (events 22 of 130)

| Forecast | n | Brier | Log loss | AUC |
| --- | --- | --- | --- | --- |
| p_block | 130 | 0.168 | 0.659 | 0.480 |
| p_block_cal | 70 | 0.212 | 0.695 | 0.583 |
| p_logit_rg | 70 | 0.230 | 0.901 | 0.586 |
| p_logit_rg_d_pb | 70 | 0.252 | 1.325 | 0.501 |
| p_base_rate | 70 | 0.228 | 0.877 | 0.589 |

**own_currency** (events 48 of 150)

| Forecast | n | Brier | Log loss | AUC |
| --- | --- | --- | --- | --- |
| p_block | 150 | 0.241 | 0.812 | 0.697 |
| p_block_cal | 102 | 0.312 | 0.895 | 0.525 |
| p_logit_rg | 150 | 0.228 | 0.653 | 0.437 |
| p_logit_rg_d_pb | 150 | 0.279 | 0.829 | 0.491 |
| p_base_rate | 150 | 0.225 | 0.646 | 0.357 |

### Threshold 20 points

**all** (events 66 of 380)

| Forecast | n | Brier | Log loss | AUC |
| --- | --- | --- | --- | --- |
| p_block | 380 | 0.166 | 0.596 | 0.617 |
| p_block_cal | 176 | 0.242 | 0.799 | 0.476 |
| p_logit_rg | 280 | 0.186 | 0.602 | 0.429 |
| p_logit_rg_d_pb | 280 | 0.188 | 0.666 | 0.630 |
| p_base_rate | 280 | 0.198 | 0.610 | 0.435 |

**T3** (events 23 of 100)

| Forecast | n | Brier | Log loss | AUC |
| --- | --- | --- | --- | --- |
| p_block | 100 | 0.242 | 0.796 | 0.495 |
| p_block_cal | 44 | 0.216 | 0.853 | 0.222 |
| p_logit_rg | 100 | 0.210 | 0.647 | 0.305 |
| p_logit_rg_d_pb | 100 | 0.129 | 0.471 | 0.749 |
| p_base_rate | 100 | 0.247 | 0.690 | 0.062 |

**T4** (events 11 of 130)

| Forecast | n | Brier | Log loss | AUC |
| --- | --- | --- | --- | --- |
| p_block | 130 | 0.084 | 0.366 | 0.549 |
| p_block_cal | 30 | 0.157 | 0.685 | 0.656 |
| p_logit_rg | 30 | 0.164 | 0.798 | 0.568 |
| p_logit_rg_d_pb | 30 | 0.167 | 0.928 | 0.496 |
| p_base_rate | 30 | 0.162 | 0.718 | 0.580 |

**own_currency** (events 32 of 150)

| Forecast | n | Brier | Log loss | AUC |
| --- | --- | --- | --- | --- |
| p_block | 150 | 0.186 | 0.661 | 0.656 |
| p_block_cal | 102 | 0.278 | 0.809 | 0.507 |
| p_logit_rg | 150 | 0.174 | 0.533 | 0.489 |
| p_logit_rg_d_pb | 150 | 0.231 | 0.744 | 0.559 |
| p_base_rate | 150 | 0.172 | 0.534 | 0.388 |

## B. Leverage capacity as of 2024 (T1-T3)

Program: 5% of GDP, borrowed and spent over the use's build period. Default success test ("stance+flip"): at the horizon, (1) the path's own trailing three-year primary balance covers the balance that stabilizes the debt ratio at trailing r and g (the engine's P-04 benchmark), and (2) when r < g, the ratio sits below the flipping point where the tier premium lifts r to g. "stance only" drops (2) and is level-blind under r < g. "capacity" (10 years only) instead asks whether the stabilizing balance is within the 90th percentile of the country's own primary balance over the last 30 years. P_base: the same test with no program on the same paths. L*: the largest program within 5 points of P_base (grid to 40% of GDP; 40% means the test never bound); central uses the median across parameter draws, conservative the 5th percentile. L* self-financing: the largest program whose self-financing probability stays at or above 95% (0% = even 2% of GDP does not pay for itself). Self-financing: P(debt ratio at H with the program <= without), median and 5th percentile across parameter draws.

### stance+flip, horizon 10 years

| Country | Tier | d0 | r-g now | Use | P_base | P_with (q05-q95) | P self-fin (med, q05) | Debt cost at H | L* sustain (central, cons.) | L* self-financing (central, cons.) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| USA | T1 | 1.22 | -2.4 | early_childhood | 50% | 48% (38%-53%) | 0%, 0% | +4.9 pts | 16%, 4% | 0%, 0% |
| USA | T1 | 1.22 | -2.4 | infrastructure | 52% | 57% (48%-64%) | 100%, 0% | -4.9 pts | 40%, 22% | 18%, 0% |
| USA | T1 | 1.22 | -2.4 | infrastructure_skeptic | 50% | 51% (42%-56%) | 0%, 0% | +2.5 pts | 24%, 8% | 0%, 0% |
| USA | T1 | 1.22 | -2.4 | public_rd | 50% | 49% (40%-55%) | 0%, 0% | +4.1 pts | 18%, 6% | 0%, 0% |
| USA | T1 | 1.22 | -2.4 | transfers | 52% | 49% (39%-54%) | 0%, 0% | +4.0 pts | 20%, 6% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | early_childhood | 45% | 45% (45%-45%) | 0%, 0% | +4.9 pts | 38%, 24% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | infrastructure | 45% | 58% (48%-70%) | 100%, 0% | -4.1 pts | 40%, 40% | 16%, 0% |
| AUS | T2 | 0.50 | -0.6 | infrastructure_skeptic | 45% | 49% (46%-54%) | 0%, 0% | +2.8 pts | 40%, 36% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | public_rd | 45% | 47% (46%-49%) | 0%, 0% | +4.3 pts | 40%, 30% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | transfers | 45% | 46% (45%-46%) | 0%, 0% | +3.8 pts | 40%, 28% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | early_childhood | 78% | 75% (68%-79%) | 0%, 0% | +5.2 pts | 10%, 6% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | infrastructure | 78% | 85% (77%-91%) | 100%, 0% | -6.0 pts | 40%, 20% | 20%, 0% |
| CAN | T2 | 1.11 | -0.6 | infrastructure_skeptic | 78% | 78% (71%-82%) | 0%, 0% | +2.5 pts | 18%, 8% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | public_rd | 78% | 77% (70%-80%) | 0%, 0% | +4.4 pts | 12%, 6% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | transfers | 78% | 77% (69%-80%) | 0%, 0% | +3.9 pts | 16%, 8% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | early_childhood | 46% | 44% (35%-49%) | 0%, 0% | +5.2 pts | 10%, 4% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | infrastructure | 47% | 57% (46%-66%) | 100%, 0% | -6.0 pts | 40%, 24% | 22%, 0% |
| GBR | T2 | 1.01 | -0.7 | infrastructure_skeptic | 46% | 47% (39%-52%) | 0%, 0% | +2.5 pts | 22%, 8% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | public_rd | 46% | 46% (37%-50%) | 0%, 0% | +4.4 pts | 12%, 6% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | transfers | 47% | 45% (37%-49%) | 0%, 0% | +4.0 pts | 12%, 6% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | early_childhood | 9% | 8% (5%-18%) | 0%, 0% | +6.0 pts | 40%, 16% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | infrastructure | 10% | 14% (7%-32%) | 100%, 0% | -9.5 pts | 40%, 40% | 28%, 0% |
| JPN | T2 | 2.37 | -2.2 | infrastructure_skeptic | 9% | 9% (6%-19%) | 0%, 0% | +2.4 pts | 40%, 24% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | public_rd | 9% | 8% (5%-19%) | 0%, 0% | +4.9 pts | 40%, 18% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | transfers | 9% | 8% (5%-21%) | 0%, 0% | +5.0 pts | 40%, 16% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | early_childhood | 69% | 70% (70%-70%) | 0%, 0% | +4.3 pts | 40%, 40% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | infrastructure | 69% | 81% (73%-89%) | 100%, 0% | -6.1 pts | 40%, 40% | 24%, 0% |
| SWE | T2 | 0.33 | -0.7 | infrastructure_skeptic | 69% | 74% (71%-77%) | 0%, 0% | +1.9 pts | 40%, 40% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | public_rd | 69% | 71% (71%-74%) | 0%, 0% | +3.6 pts | 40%, 40% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | transfers | 69% | 69% (69%-69%) | 0%, 0% | +2.9 pts | 40%, 40% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | early_childhood | 33% | 31% (26%-35%) | 0%, 0% | +5.7 pts | 10%, 8% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | infrastructure | 34% | 45% (35%-58%) | 100%, 0% | -6.1 pts | 40%, 22% | 18%, 0% |
| ESP | T3 | 1.02 | -4.0 | infrastructure_skeptic | 33% | 34% (29%-40%) | 0%, 0% | +2.9 pts | 22%, 12% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | public_rd | 33% | 32% (28%-37%) | 0%, 0% | +4.9 pts | 12%, 10% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | transfers | 33% | 32% (27%-37%) | 0%, 0% | +4.4 pts | 12%, 10% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | early_childhood | 26% | 24% (19%-32%) | 0%, 0% | +5.5 pts | 22%, 16% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | infrastructure | 28% | 34% (23%-43%) | 100%, 0% | -8.5 pts | 40%, 40% | 24%, 0% |
| GRC | T3 | 1.55 | -3.1 | infrastructure_skeptic | 26% | 26% (21%-34%) | 0%, 0% | +2.1 pts | 40%, 24% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | public_rd | 26% | 25% (20%-33%) | 0%, 0% | +4.4 pts | 26%, 18% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | transfers | 27% | 25% (21%-33%) | 0%, 0% | +4.0 pts | 30%, 22% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | early_childhood | 16% | 14% (11%-16%) | 0%, 0% | +7.7 pts | 10%, 8% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | infrastructure | 16% | 27% (16%-40%) | 100%, 0% | -8.7 pts | 40%, 22% | 18%, 0% |
| ITA | T3 | 1.35 | +1.1 | infrastructure_skeptic | 16% | 16% (14%-21%) | 0%, 0% | +4.0 pts | 22%, 12% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | public_rd | 16% | 15% (12%-18%) | 0%, 0% | +6.9 pts | 12%, 8% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | transfers | 16% | 14% (12%-18%) | 0%, 0% | +6.2 pts | 14%, 8% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | early_childhood | 52% | 48% (44%-52%) | 0%, 0% | +6.2 pts | 6%, 4% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | infrastructure | 53% | 64% (52%-77%) | 100%, 0% | -5.9 pts | 40%, 16% | 16%, 0% |
| PRT | T3 | 0.95 | -2.5 | infrastructure_skeptic | 52% | 52% (47%-57%) | 0%, 0% | +3.4 pts | 14%, 4% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | public_rd | 52% | 49% (45%-54%) | 0%, 0% | +5.5 pts | 6%, 4% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | transfers | 53% | 49% (45%-53%) | 0%, 0% | +4.8 pts | 8%, 4% | 0%, 0% |

### stance only, horizon 10 years

| Country | Tier | d0 | r-g now | Use | P_base | P_with (q05-q95) | P self-fin (med, q05) | Debt cost at H | L* sustain (central, cons.) | L* self-financing (central, cons.) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| USA | T1 | 1.22 | -2.4 | early_childhood | 59% | 58% (57%-58%) | 0%, 0% | +4.9 pts | 34%, 18% | 0%, 0% |
| USA | T1 | 1.22 | -2.4 | infrastructure | 59% | 66% (60%-73%) | 100%, 0% | -4.9 pts | 40%, 40% | 18%, 0% |
| USA | T1 | 1.22 | -2.4 | infrastructure_skeptic | 59% | 61% (58%-64%) | 0%, 0% | +2.5 pts | 40%, 32% | 0%, 0% |
| USA | T1 | 1.22 | -2.4 | public_rd | 59% | 59% (58%-61%) | 0%, 0% | +4.1 pts | 38%, 24% | 0%, 0% |
| USA | T1 | 1.22 | -2.4 | transfers | 59% | 58% (57%-58%) | 0%, 0% | +4.0 pts | 38%, 20% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | early_childhood | 46% | 46% (45%-46%) | 0%, 0% | +4.9 pts | 40%, 40% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | infrastructure | 46% | 58% (49%-70%) | 100%, 0% | -4.1 pts | 40%, 40% | 16%, 0% |
| AUS | T2 | 0.50 | -0.6 | infrastructure_skeptic | 46% | 49% (46%-54%) | 0%, 0% | +2.8 pts | 40%, 40% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | public_rd | 46% | 47% (46%-49%) | 0%, 0% | +4.3 pts | 40%, 40% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | transfers | 46% | 46% (45%-46%) | 0%, 0% | +3.8 pts | 40%, 40% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | early_childhood | 84% | 83% (83%-84%) | 0%, 0% | +5.2 pts | 30%, 22% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | infrastructure | 84% | 90% (85%-94%) | 100%, 0% | -6.0 pts | 40%, 40% | 20%, 0% |
| CAN | T2 | 1.11 | -0.6 | infrastructure_skeptic | 84% | 85% (84%-87%) | 0%, 0% | +2.5 pts | 40%, 32% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | public_rd | 84% | 84% (84%-85%) | 0%, 0% | +4.4 pts | 32%, 24% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | transfers | 84% | 84% (83%-84%) | 0%, 0% | +3.9 pts | 38%, 26% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | early_childhood | 53% | 52% (50%-52%) | 0%, 0% | +5.2 pts | 24%, 14% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | infrastructure | 53% | 63% (55%-73%) | 100%, 0% | -6.0 pts | 40%, 40% | 22%, 0% |
| GBR | T2 | 1.01 | -0.7 | infrastructure_skeptic | 53% | 55% (53%-60%) | 0%, 0% | +2.5 pts | 40%, 24% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | public_rd | 53% | 54% (52%-56%) | 0%, 0% | +4.4 pts | 32%, 18% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | transfers | 53% | 52% (50%-52%) | 0%, 0% | +4.0 pts | 32%, 16% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | early_childhood | 54% | 53% (52%-54%) | 0%, 0% | +6.0 pts | 14%, 8% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | infrastructure | 54% | 60% (55%-69%) | 100%, 0% | -9.5 pts | 40%, 32% | 28%, 0% |
| JPN | T2 | 2.37 | -2.2 | infrastructure_skeptic | 54% | 55% (53%-56%) | 0%, 0% | +2.4 pts | 28%, 12% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | public_rd | 54% | 54% (53%-55%) | 0%, 0% | +4.9 pts | 16%, 10% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | transfers | 54% | 53% (53%-54%) | 0%, 0% | +5.0 pts | 16%, 8% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | early_childhood | 69% | 70% (70%-70%) | 0%, 0% | +4.3 pts | 40%, 40% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | infrastructure | 69% | 81% (73%-89%) | 100%, 0% | -6.1 pts | 40%, 40% | 24%, 0% |
| SWE | T2 | 0.33 | -0.7 | infrastructure_skeptic | 69% | 74% (71%-77%) | 0%, 0% | +1.9 pts | 40%, 40% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | public_rd | 69% | 71% (71%-74%) | 0%, 0% | +3.6 pts | 40%, 40% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | transfers | 69% | 69% (69%-69%) | 0%, 0% | +2.9 pts | 40%, 40% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | early_childhood | 43% | 42% (42%-43%) | 0%, 0% | +5.7 pts | 20%, 12% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | infrastructure | 43% | 55% (45%-68%) | 100%, 0% | -6.1 pts | 40%, 40% | 18%, 0% |
| ESP | T3 | 1.02 | -4.0 | infrastructure_skeptic | 43% | 46% (43%-51%) | 0%, 0% | +2.9 pts | 40%, 20% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | public_rd | 43% | 43% (43%-45%) | 0%, 0% | +4.9 pts | 22%, 14% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | transfers | 43% | 42% (42%-42%) | 0%, 0% | +4.4 pts | 24%, 14% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | early_childhood | 49% | 49% (49%-49%) | 0%, 0% | +5.5 pts | 40%, 40% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | infrastructure | 49% | 56% (51%-66%) | 100%, 0% | -8.5 pts | 40%, 40% | 24%, 0% |
| GRC | T3 | 1.55 | -3.1 | infrastructure_skeptic | 49% | 51% (50%-53%) | 0%, 0% | +2.1 pts | 40%, 40% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | public_rd | 49% | 50% (50%-51%) | 0%, 0% | +4.4 pts | 40%, 40% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | transfers | 49% | 49% (49%-50%) | 0%, 0% | +4.0 pts | 40%, 40% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | early_childhood | 29% | 26% (25%-27%) | 0%, 0% | +7.7 pts | 8%, 6% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | infrastructure | 29% | 38% (29%-54%) | 100%, 0% | -8.7 pts | 40%, 22% | 18%, 0% |
| ITA | T3 | 1.35 | +1.1 | infrastructure_skeptic | 29% | 29% (27%-33%) | 0%, 0% | +4.0 pts | 20%, 8% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | public_rd | 29% | 28% (26%-29%) | 0%, 0% | +6.9 pts | 10%, 6% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | transfers | 29% | 27% (26%-28%) | 0%, 0% | +6.2 pts | 10%, 6% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | early_childhood | 62% | 60% (60%-61%) | 0%, 0% | +6.2 pts | 10%, 6% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | infrastructure | 62% | 74% (63%-82%) | 100%, 0% | -5.9 pts | 40%, 24% | 16%, 0% |
| PRT | T3 | 0.95 | -2.5 | infrastructure_skeptic | 62% | 63% (61%-68%) | 0%, 0% | +3.4 pts | 22%, 10% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | public_rd | 62% | 62% (60%-63%) | 0%, 0% | +5.5 pts | 12%, 8% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | transfers | 62% | 61% (60%-61%) | 0%, 0% | +4.8 pts | 12%, 8% | 0%, 0% |

### capacity, horizon 10 years

| Country | Tier | d0 | r-g now | Use | P_base | P_with (q05-q95) | P self-fin (med, q05) | Debt cost at H | L* sustain (central, cons.) | L* self-financing (central, cons.) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| USA | T1 | 1.22 | -2.4 | early_childhood | 97% | 96% (96%-96%) | 0%, 0% | +4.9 pts | 40%, 30% | 0%, 0% |
| USA | T1 | 1.22 | -2.4 | infrastructure | 97% | 97% (96%-97%) | 100%, 0% | -4.9 pts | 40%, 40% | 18%, 0% |
| USA | T1 | 1.22 | -2.4 | infrastructure_skeptic | 97% | 96% (96%-97%) | 0%, 0% | +2.5 pts | 40%, 32% | 0%, 0% |
| USA | T1 | 1.22 | -2.4 | public_rd | 97% | 96% (96%-97%) | 0%, 0% | +4.1 pts | 40%, 30% | 0%, 0% |
| USA | T1 | 1.22 | -2.4 | transfers | 97% | 96% (96%-96%) | 0%, 0% | +4.0 pts | 40%, 34% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | early_childhood | 97% | 97% (97%-97%) | 0%, 0% | +4.9 pts | 24%, 22% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | infrastructure | 97% | 98% (97%-99%) | 100%, 0% | -4.1 pts | 40%, 28% | 16%, 0% |
| AUS | T2 | 0.50 | -0.6 | infrastructure_skeptic | 97% | 97% (97%-97%) | 0%, 0% | +2.8 pts | 26%, 22% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | public_rd | 97% | 97% (97%-97%) | 0%, 0% | +4.3 pts | 24%, 22% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | transfers | 97% | 97% (97%-97%) | 0%, 0% | +3.8 pts | 28%, 26% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | early_childhood | 100% | 100% (100%-100%) | 0%, 0% | +5.2 pts | 40%, 40% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | infrastructure | 100% | 100% (100%-100%) | 100%, 0% | -6.0 pts | 40%, 40% | 20%, 0% |
| CAN | T2 | 1.11 | -0.6 | infrastructure_skeptic | 100% | 100% (100%-100%) | 0%, 0% | +2.5 pts | 40%, 40% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | public_rd | 100% | 100% (100%-100%) | 0%, 0% | +4.4 pts | 40%, 40% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | transfers | 100% | 100% (100%-100%) | 0%, 0% | +3.9 pts | 40%, 40% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | early_childhood | 93% | 91% (91%-91%) | 0%, 0% | +5.2 pts | 22%, 14% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | infrastructure | 93% | 93% (92%-94%) | 100%, 0% | -6.0 pts | 40%, 24% | 22%, 0% |
| GBR | T2 | 1.01 | -0.7 | infrastructure_skeptic | 93% | 91% (91%-92%) | 0%, 0% | +2.5 pts | 24%, 16% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | public_rd | 93% | 91% (91%-92%) | 0%, 0% | +4.4 pts | 22%, 14% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | transfers | 93% | 91% (91%-92%) | 0%, 0% | +4.0 pts | 26%, 18% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | early_childhood | 57% | 55% (53%-55%) | 0%, 0% | +6.0 pts | 12%, 6% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | infrastructure | 57% | 56% (55%-59%) | 100%, 0% | -9.5 pts | 22%, 14% | 28%, 0% |
| JPN | T2 | 2.37 | -2.2 | infrastructure_skeptic | 57% | 55% (54%-55%) | 0%, 0% | +2.4 pts | 14%, 8% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | public_rd | 57% | 55% (53%-58%) | 0%, 0% | +4.9 pts | 12%, 8% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | transfers | 57% | 55% (53%-55%) | 0%, 0% | +5.0 pts | 14%, 8% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | early_childhood | 100% | 100% (100%-100%) | 0%, 0% | +4.3 pts | 40%, 40% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | infrastructure | 100% | 100% (100%-100%) | 100%, 0% | -6.1 pts | 40%, 40% | 24%, 0% |
| SWE | T2 | 0.33 | -0.7 | infrastructure_skeptic | 100% | 100% (100%-100%) | 0%, 0% | +1.9 pts | 40%, 40% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | public_rd | 100% | 100% (100%-100%) | 0%, 0% | +3.6 pts | 40%, 40% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | transfers | 100% | 100% (100%-100%) | 0%, 0% | +2.9 pts | 40%, 40% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | early_childhood | 78% | 75% (75%-75%) | 0%, 0% | +5.7 pts | 10%, 8% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | infrastructure | 78% | 79% (76%-83%) | 100%, 0% | -6.1 pts | 26%, 12% | 18%, 0% |
| ESP | T3 | 1.02 | -4.0 | infrastructure_skeptic | 78% | 76% (75%-76%) | 0%, 0% | +2.9 pts | 12%, 8% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | public_rd | 78% | 75% (75%-76%) | 0%, 0% | +4.9 pts | 10%, 8% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | transfers | 78% | 76% (75%-76%) | 0%, 0% | +4.4 pts | 12%, 8% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | early_childhood | 74% | 72% (72%-72%) | 0%, 0% | +5.5 pts | 26%, 20% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | infrastructure | 74% | 74% (73%-76%) | 100%, 0% | -8.5 pts | 40%, 28% | 24%, 0% |
| GRC | T3 | 1.55 | -3.1 | infrastructure_skeptic | 74% | 73% (72%-73%) | 0%, 0% | +2.1 pts | 26%, 22% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | public_rd | 74% | 73% (72%-74%) | 0%, 0% | +4.4 pts | 24%, 20% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | transfers | 74% | 73% (72%-73%) | 0%, 0% | +4.0 pts | 32%, 26% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | early_childhood | 56% | 52% (52%-54%) | 0%, 0% | +7.7 pts | 8%, 6% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | infrastructure | 56% | 58% (55%-65%) | 100%, 0% | -8.7 pts | 24%, 10% | 18%, 0% |
| ITA | T3 | 1.35 | +1.1 | infrastructure_skeptic | 56% | 54% (52%-55%) | 0%, 0% | +4.0 pts | 10%, 6% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | public_rd | 56% | 53% (52%-55%) | 0%, 0% | +6.9 pts | 8%, 6% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | transfers | 56% | 54% (52%-55%) | 0%, 0% | +6.2 pts | 8%, 6% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | early_childhood | 82% | 80% (79%-80%) | 0%, 0% | +6.2 pts | 8%, 6% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | infrastructure | 82% | 84% (82%-87%) | 100%, 0% | -5.9 pts | 26%, 12% | 16%, 0% |
| PRT | T3 | 0.95 | -2.5 | infrastructure_skeptic | 82% | 81% (79%-82%) | 0%, 0% | +3.4 pts | 10%, 8% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | public_rd | 82% | 80% (79%-82%) | 0%, 0% | +5.5 pts | 8%, 6% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | transfers | 82% | 80% (79%-82%) | 0%, 0% | +4.8 pts | 12%, 8% | 0%, 0% |

### stance+flip, horizon 25 years

| Country | Tier | d0 | r-g now | Use | P_base | P_with (q05-q95) | P self-fin (med, q05) | Debt cost at H | L* sustain (central, cons.) | L* self-financing (central, cons.) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| USA | T1 | 1.22 | -2.4 | early_childhood | 51% | 50% (42%-53%) | 0%, 0% | +3.4 pts | 34%, 12% | 0%, 0% |
| USA | T1 | 1.22 | -2.4 | infrastructure | 51% | 56% (49%-63%) | 100%, 13% | -12.5 pts | 40%, 26% | 34%, 0% |
| USA | T1 | 1.22 | -2.4 | infrastructure_skeptic | 51% | 51% (42%-54%) | 18%, 0% | +0.7 pts | 26%, 10% | 0%, 0% |
| USA | T1 | 1.22 | -2.4 | public_rd | 51% | 49% (41%-52%) | 0%, 0% | +4.3 pts | 14%, 8% | 0%, 0% |
| USA | T1 | 1.22 | -2.4 | transfers | 51% | 49% (42%-52%) | 0%, 0% | +4.5 pts | 18%, 10% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | early_childhood | 39% | 40% (38%-42%) | 0%, 0% | +3.3 pts | 40%, 40% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | infrastructure | 40% | 47% (40%-57%) | 100%, 29% | -14.3 pts | 40%, 38% | 36%, 0% |
| AUS | T2 | 0.50 | -0.6 | infrastructure_skeptic | 39% | 40% (38%-43%) | 44%, 0% | +0.2 pts | 36%, 20% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | public_rd | 39% | 39% (37%-40%) | 0%, 0% | +4.1 pts | 18%, 12% | 0%, 0% |
| AUS | T2 | 0.50 | -0.6 | transfers | 40% | 38% (37%-40%) | 0%, 0% | +4.3 pts | 20%, 14% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | early_childhood | 80% | 81% (79%-83%) | 0%, 0% | +3.6 pts | 34%, 16% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | infrastructure | 81% | 86% (82%-89%) | 100%, 56% | -16.5 pts | 40%, 28% | 40%, 0% |
| CAN | T2 | 1.11 | -0.6 | infrastructure_skeptic | 80% | 82% (79%-83%) | 62%, 0% | -0.0 pts | 28%, 16% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | public_rd | 80% | 79% (78%-82%) | 0%, 0% | +4.3 pts | 14%, 10% | 0%, 0% |
| CAN | T2 | 1.11 | -0.6 | transfers | 81% | 79% (78%-82%) | 0%, 0% | +4.4 pts | 18%, 12% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | early_childhood | 41% | 40% (32%-45%) | 0%, 0% | +4.4 pts | 20%, 6% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | infrastructure | 42% | 50% (41%-59%) | 100%, 48% | -17.5 pts | 40%, 24% | 40%, 0% |
| GBR | T2 | 1.01 | -0.7 | infrastructure_skeptic | 41% | 41% (35%-46%) | 52%, 0% | +0.2 pts | 20%, 8% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | public_rd | 41% | 39% (30%-43%) | 0%, 0% | +5.0 pts | 8%, 4% | 0%, 0% |
| GBR | T2 | 1.01 | -0.7 | transfers | 41% | 39% (30%-44%) | 0%, 0% | +5.2 pts | 10%, 4% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | early_childhood | 9% | 9% (7%-16%) | 0%, 0% | +9.7 pts | 40%, 34% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | infrastructure | 10% | 19% (8%-32%) | 100%, 1% | -27.2 pts | 40%, 40% | 38%, 0% |
| JPN | T2 | 2.37 | -2.2 | infrastructure_skeptic | 9% | 10% (7%-19%) | 0%, 0% | +2.0 pts | 40%, 20% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | public_rd | 9% | 9% (6%-15%) | 0%, 0% | +10.1 pts | 28%, 16% | 0%, 0% |
| JPN | T2 | 2.37 | -2.2 | transfers | 10% | 9% (6%-18%) | 0%, 0% | +10.1 pts | 32%, 16% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | early_childhood | 66% | 67% (67%-68%) | 0%, 0% | +1.5 pts | 40%, 40% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | infrastructure | 66% | 70% (67%-73%) | 100%, 100% | -16.5 pts | 40%, 40% | 40%, 8% |
| SWE | T2 | 0.33 | -0.7 | infrastructure_skeptic | 66% | 67% (66%-68%) | 100%, 0% | -1.9 pts | 40%, 40% | 8%, 0% |
| SWE | T2 | 0.33 | -0.7 | public_rd | 66% | 66% (65%-66%) | 0%, 0% | +2.0 pts | 40%, 40% | 0%, 0% |
| SWE | T2 | 0.33 | -0.7 | transfers | 66% | 66% (65%-66%) | 0%, 0% | +2.3 pts | 40%, 40% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | early_childhood | 29% | 28% (22%-33%) | 0%, 0% | +7.6 pts | 16%, 6% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | infrastructure | 30% | 43% (30%-61%) | 100%, 23% | -20.6 pts | 40%, 18% | 28%, 0% |
| ESP | T3 | 1.02 | -4.0 | infrastructure_skeptic | 29% | 29% (24%-35%) | 20%, 0% | +1.6 pts | 16%, 6% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | public_rd | 29% | 26% (20%-31%) | 0%, 0% | +8.0 pts | 6%, 4% | 0%, 0% |
| ESP | T3 | 1.02 | -4.0 | transfers | 29% | 26% (20%-32%) | 0%, 0% | +7.8 pts | 8%, 4% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | early_childhood | 22% | 22% (16%-29%) | 0%, 0% | +4.7 pts | 40%, 32% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | infrastructure | 23% | 36% (22%-49%) | 100%, 68% | -21.4 pts | 40%, 30% | 38%, 0% |
| GRC | T3 | 1.55 | -3.1 | infrastructure_skeptic | 22% | 23% (17%-31%) | 65%, 0% | -0.3 pts | 30%, 20% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | public_rd | 22% | 21% (15%-28%) | 0%, 0% | +5.3 pts | 18%, 14% | 0%, 0% |
| GRC | T3 | 1.55 | -3.1 | transfers | 22% | 22% (15%-29%) | 0%, 0% | +5.3 pts | 22%, 16% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | early_childhood | 11% | 11% (7%-13%) | 0%, 0% | +26.6 pts | 16%, 8% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | infrastructure | 11% | 25% (12%-52%) | 100%, 5% | -43.5 pts | 40%, 20% | 24%, 0% |
| ITA | T3 | 1.35 | +1.1 | infrastructure_skeptic | 11% | 12% (9%-16%) | 2%, 0% | +8.9 pts | 20%, 10% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | public_rd | 11% | 9% (6%-12%) | 0%, 0% | +26.0 pts | 10%, 8% | 0%, 0% |
| ITA | T3 | 1.35 | +1.1 | transfers | 11% | 10% (7%-13%) | 0%, 0% | +23.4 pts | 14%, 10% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | early_childhood | 48% | 45% (38%-51%) | 0%, 0% | +7.6 pts | 6%, 4% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | infrastructure | 49% | 65% (49%-77%) | 100%, 25% | -19.9 pts | 40%, 12% | 26%, 0% |
| PRT | T3 | 0.95 | -2.5 | infrastructure_skeptic | 48% | 49% (42%-57%) | 22%, 0% | +1.7 pts | 10%, 4% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | public_rd | 48% | 43% (37%-49%) | 0%, 0% | +8.1 pts | 4%, 2% | 0%, 0% |
| PRT | T3 | 0.95 | -2.5 | transfers | 49% | 43% (38%-50%) | 0%, 0% | +7.7 pts | 4%, 2% | 0%, 0% |

### stance+flip, no backstop, horizon 10 years

| Country | Tier | d0 | r-g now | Use | P_base | P_with (q05-q95) | P self-fin (med, q05) | Debt cost at H | L* sustain (central, cons.) | L* self-financing (central, cons.) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ESP | T3_no_backstop | 1.02 | -4.0 | early_childhood | 27% | 21% (17%-24%) | 0%, 0% | +8.5 pts | 4%, 2% | 0%, 0% |
| ESP | T3_no_backstop | 1.02 | -4.0 | infrastructure | 27% | 38% (24%-59%) | 100%, 0% | -6.4 pts | 32%, 6% | 12%, 0% |
| ESP | T3_no_backstop | 1.02 | -4.0 | infrastructure_skeptic | 27% | 23% (19%-30%) | 0%, 0% | +5.4 pts | 6%, 4% | 0%, 0% |
| ESP | T3_no_backstop | 1.02 | -4.0 | public_rd | 27% | 21% (17%-25%) | 0%, 0% | +8.2 pts | 4%, 4% | 0%, 0% |
| ESP | T3_no_backstop | 1.02 | -4.0 | transfers | 27% | 21% (18%-25%) | 0%, 0% | +7.4 pts | 4%, 2% | 0%, 0% |
| GRC | T3_no_backstop | 1.55 | -3.1 | early_childhood | 17% | 15% (12%-19%) | 0%, 0% | +7.0 pts | 12%, 10% | 0%, 0% |
| GRC | T3_no_backstop | 1.55 | -3.1 | infrastructure | 18% | 24% (16%-33%) | 100%, 0% | -9.1 pts | 40%, 20% | 20%, 0% |
| GRC | T3_no_backstop | 1.55 | -3.1 | infrastructure_skeptic | 17% | 16% (14%-21%) | 0%, 0% | +3.4 pts | 20%, 14% | 0%, 0% |
| GRC | T3_no_backstop | 1.55 | -3.1 | public_rd | 17% | 16% (13%-20%) | 0%, 0% | +6.3 pts | 14%, 10% | 0%, 0% |
| GRC | T3_no_backstop | 1.55 | -3.1 | transfers | 18% | 15% (12%-21%) | 0%, 0% | +5.6 pts | 14%, 10% | 0%, 0% |
| ITA | T3_no_backstop | 1.35 | +1.1 | early_childhood | 13% | 6% (5%-7%) | 0%, 0% | +20.5 pts | 2%, 2% | 0%, 0% |
| ITA | T3_no_backstop | 1.35 | +1.1 | infrastructure | 13% | 24% (8%-40%) | 100%, 0% | -11.8 pts | 26%, 4% | 12%, 0% |
| ITA | T3_no_backstop | 1.35 | +1.1 | infrastructure_skeptic | 13% | 7% (6%-13%) | 0%, 0% | +15.6 pts | 4%, 2% | 0%, 0% |
| ITA | T3_no_backstop | 1.35 | +1.1 | public_rd | 13% | 6% (6%-7%) | 0%, 0% | +22.7 pts | 2%, 2% | 0%, 0% |
| ITA | T3_no_backstop | 1.35 | +1.1 | transfers | 13% | 6% (5%-7%) | 0%, 0% | +20.6 pts | 2%, 0% | 0%, 0% |
| PRT | T3_no_backstop | 0.95 | -2.5 | early_childhood | 47% | 36% (32%-40%) | 0%, 0% | +9.3 pts | 2%, 0% | 0%, 0% |
| PRT | T3_no_backstop | 0.95 | -2.5 | infrastructure | 47% | 59% (42%-78%) | 100%, 0% | -6.0 pts | 28%, 4% | 10%, 0% |
| PRT | T3_no_backstop | 0.95 | -2.5 | infrastructure_skeptic | 47% | 40% (35%-50%) | 0%, 0% | +6.4 pts | 4%, 2% | 0%, 0% |
| PRT | T3_no_backstop | 0.95 | -2.5 | public_rd | 47% | 37% (33%-42%) | 0%, 0% | +9.3 pts | 2%, 2% | 0%, 0% |
| PRT | T3_no_backstop | 0.95 | -2.5 | transfers | 47% | 37% (33%-41%) | 0%, 0% | +8.2 pts | 2%, 2% | 0%, 0% |

## C. T4 mechanism illustration (not a calibration)

Infrastructure, 5% of GDP, 10 years, T4 pooled dynamics. With fx_share 0.4 the foreign-currency part of the debt is revalued by an invented 3 points of depreciation per point of growth shortfall below trend. The point is the direction, not the size.

| Country | FX share | P_base | P_with (median) | L* central |
| --- | --- | --- | --- | --- |
| BRA | 0.0 | 44% | 56% | 18% |
| BRA | 0.4 | 36% | 45% | 16% |
| MEX | 0.0 | 26% | 29% | 14% |
| MEX | 0.4 | 21% | 24% | 14% |
| TUR | 0.0 | 83% | 91% | 20% |
| TUR | 0.4 | 82% | 91% | 20% |
| ZAF | 0.0 | 24% | 30% | 20% |
| ZAF | 0.4 | 19% | 24% | 20% |
| IDN | 0.0 | 77% | 82% | 20% |
| IDN | 0.4 | 78% | 81% | 20% |
| IND | 0.0 | 53% | 58% | 18% |
| IND | 0.4 | 46% | 48% | 14% |
| COL | 0.0 | 55% | 64% | 20% |
| COL | 0.4 | 48% | 55% | 20% |
| PHL | 0.0 | 79% | 82% | 20% |
| PHL | 0.4 | 72% | 76% | 20% |
| THA | 0.0 | 62% | 66% | 20% |
| THA | 0.4 | 50% | 53% | 20% |
| POL | 0.0 | 36% | 49% | 20% |
| POL | 0.4 | 33% | 43% | 20% |
