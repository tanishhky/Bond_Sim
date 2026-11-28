# 0008: Leverage capacity is a probability conditional on what the debt buys

**Status: proposed 2026-11-28, built on branch `leverage-capacity`. Tanishk decides whether it enters the thesis and in which bucket (charter A14); nothing here is gated.**

## Decision

Add a metric that answers the question r - g cannot: if a government borrows `L` (share of GDP) for a given use, what is the probability that the borrowing succeeds, and how much borrowing is manageable?

On every simulated macro path, with and without the program on the same shocks (common random numbers):

- the program spends `L` over a build period, raises the GDP level by a use-specific effect (lag, ramp, decay, diminishing returns to scale, efficiency), raises revenue by tau times that gain, adds any direct budget recoup, and pays an incremental premium on its own extra debt that reaches the effective rate at the stock's repricing speed;
- the debt ratio follows `b_{t+1} = b_t (1+r)/(1+g) - PB_t + sfa_t` over baseline GDP and `d = b / (1 + lambda)`, so the denominator effect of a higher GDP level is explicit.

Reported:

| Output | Meaning |
| --- | --- |
| P(success) with and without | At horizon H the ratio is not rising under the policy actually run (P-04's stance test) and, when r < g, sits below the flipping point where the tier premium lifts r to g; optional limit and rollover tests |
| P(self-financing) | P(d_H with the program <= d_H without) |
| Debt cost distribution | d_H(with) - d_H(without), quantiles |
| L*_sustain(alpha) | Largest L whose P(success) is within alpha of doing nothing |
| L*_self-financing(alpha) | Largest L that still pays for itself with probability 1 - alpha |

Two layers of uncertainty (charter A9): macro paths inside, parameter draws from stated ranges outside.

The closed form, for intuition and as a test of the code: a one-off spend pays for itself by H if and only if the per-unit level effect `l >= rho^(H-1) / (tau * sum_{t<H} rho^(H-1-t) (1-delta)^t + d0_H (1-delta)^H)`, with `rho = (1+r)/(1+g)`. r - g enters only through rho; the revenue share, the horizon, the decay of what was bought and the debt level carry the rest. Without a premium or diminishing returns the hurdle does not depend on L.

## Why

1. **r - g is a point; the risk is a distribution.** Lian, Presbitero and Wiriadinata (2020) show the upper tail of future r - g rises with debt (90th percentile of the 5-year average from about 0 to 2% as debt goes from 40% to 120% of GDP). Mauro and Zhou (2020) show long negative spells ending in sudden spikes before defaults.
2. **r - g ignores what the money buys.** Abiad, Furceri and Topalova (2015): 1 pp of GDP of public investment raises output 1.5% after 4 years on average, 2.6% where investment is efficient and 0.7% where it is not (pp.10, 13). The IMF (2015) puts average efficiency losses near 30% (p.2). Fieldhouse and Mertens (2024) find 140-210% returns on nondefense R&D, arriving 8-15 years out (pp.2, 4). Hendren and Sprung-Keyser (2020) find child health and education the highest-MVPF policies, many paying for themselves.
3. **No universal debt threshold exists.** Herndon, Ash and Pollin (2013) correct Reinhart-Rogoff's above-90% growth from -0.1% to 2.2%; Pescatori, Sandri and Simon (2014) and Chudik et al. (2017) find no threshold but a trajectory effect. So "how much is manageable" must be state-, use- and tier-dependent.
4. **Tier changes the answer.** De Grauwe and Ji (2013): eurozone spreads in 2010-11 rose far beyond what debt and fiscal space explained, unlike stand-alone issuers. Farhi and Maggiori (2018): a reserve issuer moves from a safety to an instability region as it issues more. Reinhart, Rogoff and Savastano (2003): debt-intolerant emerging markets can be unsafe at external debt as low as 15% of GNP.

## What it rejects, and why

- **A flow-only success test.** Under r < g a higher ratio lowers the stabilizing primary balance, so a stance or capacity test alone rewards borrowing; in the first full run foreign-currency revaluation even raised T4 success odds. The flipping-point test closes that hole using the tier's own premium slope.

- **The reaction-function debt limit as the default success test.** On the own-currency panel (US + T2, 1980-2024) the pooled cubic shows no positive response of the primary balance to debt, so its "limit" (0.88 for the US, below today's 1.22) is an artifact. This matches Eichengreen, Menuet and Donnat (2026), who find surpluses respond to debt service, not the ratio. Kept as a sensitivity where fatigue is estimated (T3).
- **De Grauwe-Ji's crisis-era convex spread as the T3 default.** Estimated on 2000Q1-2011Q3, it implies a spread near 16 points for Italy at 135% today. It is the `T3_no_backstop` sensitivity, which prices what the ECB backstop is worth.
- **A fixed rollover cap.** The IMF's 2022 framework replaced fixed GFN benchmarks with an index; the cap is off by default (P-25).

## Open, Tanishk's call

1. Bucket (A14): inside the US thesis with T2-T3 as out-of-sample tests (A), or a new cross-country core (B, after the 12/4 freeze, Shimko first if the title changes).
2. Horizon H and alpha for headline use.
3. The placeholders in P-21 and P-22, especially the early-childhood numbers and the skeptic's infrastructure prior.
4. Whether the US runs should come from the engine's own quarterly blocks (bottom-up book, ALFRED vintages) rather than the annual panel block; the module takes any `BasePaths`.

Parameters: P-21 to P-27. Findings: `docs/leverage_capacity_findings.md` (working notes).
