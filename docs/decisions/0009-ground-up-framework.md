# 0009: Debt risk is the curve of the multiplier, built from the ground up

**Status: proposed 2026-11-28, branch `ground-up` (stacked on `leverage-capacity`). A scope change for the thesis (charter A14, bucket B): Tanishk decides, Shimko first, nothing acts before the 12/4 proposal freeze ends. Nothing here is gated.**

Full methodology (Claude Doc): https://claude.ai/artifact/WFJw9BE1NYjbo9wdeHH59K

## Decision

Treat sovereign debt as the stochastic recursion d_t = A_t d_{t-1} + B_t with A_t = (1+r_t)/(1+g_t) - beta. Every economic, demographic, social, institutional, military and global factor enters only by moving r, g, beta (the fiscal response) or the flow B. Summarize the risk by the curve K(theta) = log E[A^theta], computed from each country's own history (empirical MGF, moving-block bootstrap), never from an assumed distribution:

- lambda = K'(0): typical-path stability.
- kappa, the positive root of K: the tail index, P(d > x) ~ C x^(-kappa) (Kesten 1973, Goldie 1991).
- K(1) < 0 is the r - g (Bohn) test, one rung of the ladder.
- Regime persistence: spectral-radius version (Saporta 2005, Roitershtein 2007; to verify before citing).
- Sensitivities by recomputing the root; P vs Q via exponential tilting.

Around that core:
- **Global layer:** adding-up, one pricing kernel, world-factor decomposition K_i = K_f + K_e.
- **Game layer:** Nash vs planner borrowing; over-borrowing ratio (c + 2 gamma N)/(c + gamma (N+1)), tending to 2.
- **Demography:** replacement fertility (1 + S)/l_m, Leslie matrix, support ratio and its inverse.
- **Equation library:** about 925 candidate terms per target, two-way fixed effects, sign restrictions from logic, stability selection, out-of-sample test, partial pooling per country.

## Why

r - g evaluates K at a single point. In the first pass, Greece's average r - g (-2.0%) beat the US's (-1.7%) while its market-multiplier tail index was 9.0 against 40.2. Volatility and crash years, which r - g does not see, carry the difference.

## What the first pass found against the brief

Blind search over the library does not survive out of sample:
- At strict selection nothing is kept.
- Looser selection keeps 10-302 terms that lose to fixed effects.
- The one exception is the debt multiplier at middle strength: R-squared +0.37, driven by repricing and inflation mechanics.

Slow channels (demography, inequality, military) therefore enter through logic-built equations tested one at a time, not through mining. Parameters with no data are specified (door and sign) and not given guessed numbers.

## Open, Tanishk's call

1. Scope: keep the US question with this as the identification method (recommended for 12/4), or make the general framework the thesis (bucket B).
2. The fiscal-response estimates are negative for the US, UK, Japan and Australia (1980-2024, cycle-controlled), probably trend-confounded; detrending or a structural-break estimate is the first task.
3. Data for the parameters not on the World Bank API (antitrust, alliances, central-bank independence, household dependents per earner).

Code: `analysis/cgf.py`, `analysis/library.py`, `data/wdi.py`, `sim/demography.py`, `sim/game.py`, `scripts/ground_up.py`; tests `tests/test_ground_up.py`; findings `docs/ground_up_findings.md` (working notes). Parameters P-28 to P-31.
