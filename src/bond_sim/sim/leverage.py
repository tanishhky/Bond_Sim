"""Leverage capacity: the probability that debt-financed spending succeeds (decision 0008).

r - g answers one question: does the existing stock snowball? It does not say
whether a country that borrows more, for a given purpose, ends up with debt it
can still stabilize. This module answers that question as a probability.

A program borrows ``L`` (share of GDP) and spends it on a use of funds. On every
simulated macro path (common random numbers) the debt ratio is computed with and
without the program. The program changes four things:

    GDP level        lambda_t: transient demand effect in the spend years, then the
                     long-run level effect of what was bought (lag, ramp, decay),
                     scaled by public-investment efficiency
    revenue          tau * lambda_t (taxes on the extra output)
    direct savings   a budget recoup ratio (programs that cut later transfers)
    the rate         an incremental premium on the marginal rate as debt rises,
                     passed to the effective rate at the stock's repricing speed

Accounting, per period (``ppy`` periods a year; rates annual decimals):

    b_{t+1} = b_t (1 + r_t)^(1/ppy) / (1 + g_t)^(1/ppy) - PB_t / ppy
    PB_t    = pb_t + tau lambda_t + recoup_t - spend_t - running_cost_t
    d_t     = b_t / (1 + lambda_t)

``b`` is debt over *baseline* GDP, so the denominator effect of a higher GDP
level is the single division in the last line.

Success at horizon H (all must hold; each test can be switched off):

    stabilizable   pb*(d_H) <= feasible(d_H): the primary balance that holds the
                   ratio flat, at trailing-window r and g, is one the country has
                   historically delivered at that debt level (fiscal fatigue)
    under limit    max_t d_t <= debt limit
    rollover       max_t GFN_t <= cap, GFN = d (r + amortization) - PB

Outputs: P(success) with and without the program on the same paths, the
self-financing probability P(d_H with <= d_H without), the distribution of the
debt cost d_H(with) - d_H(without), and the safe leverage L*_alpha: the largest
program whose success probability is within alpha of doing nothing.

Two layers of uncertainty (charter A9): the inner layer is the macro path, the
outer layer is a draw of the uncertain parameters (level effect, lag, decay,
recoup, efficiency, premium slope) from their stated ranges. Each parameter
draw is applied to every path, so the spread across draws is pure parameter
uncertainty.

Closed form (deterministic, one-off spend, constant level effect l per unit,
no premium, decay delta): the program pays for itself in debt-ratio terms by H
if and only if

    l >= rho^(H-1) / ( tau * sum_{t=0}^{H-1} rho^(H-1-t) (1-delta)^t + d0_H (1-delta)^H )

with rho = (1 + r) / (1 + g) and d0_H the no-program debt ratio at H
(``break_even_level_effect``). r - g enters only through rho; the revenue share,
the horizon, the decay of what was bought, and the debt level itself carry the
rest.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import obs

D_FREEZE = 20.0          # debt ratio at which a path is frozen as failed (finite arithmetic)


# ── uncertain parameters ────────────────────────────────────────────────────

@dataclass(frozen=True)
class Range:
    """A stated range (charter A7: a literature range, never a point).

    Drawn as a triangular distribution on [low, high] with the given mode; a
    degenerate range (low == high) is a fixed value."""
    low: float
    mode: float
    high: float
    source: str = ""

    def __post_init__(self):
        if not (self.low <= self.mode <= self.high):
            raise ValueError(f"Range needs low <= mode <= high, got {self.low}, {self.mode}, {self.high}")

    def draw(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.high == self.low:
            return np.full(n, self.low, float)
        return rng.triangular(self.low, self.mode, self.high, size=n)

    @staticmethod
    def fixed(x: float, source: str = "") -> "Range":
        return Range(x, x, x, source)


@dataclass(frozen=True)
class UseOfFunds:
    """What the borrowed money buys. Effects are per 1.0 of GDP spent.

    level_effect: long-run GDP level gain (decimal) per unit spent, e.g. 1.5 means
        spending 1% of GDP eventually lifts GDP by 1.5%.
    lag_years / ramp_years: the effect starts ``lag`` years after each spend
        tranche and builds linearly over ``ramp`` years.
    decay: annual decay of the effect from the spend date (depreciation of what
        was bought).
    transient_multiplier: demand effect in the spend year only.
    fiscal_recoup: direct budget savings over the program's life as a ratio to
        spend (beyond taxes on extra output), spread over ``recoup_years`` after
        ``recoup_lag_years``.
    running_cost: annual operating cost as a share of the spend, after the build.
    saturation: diminishing returns to scale. The per-unit level effect is divided
        by (1 + L / saturation): the first point of GDP buys the most (absorptive
        capacity; Izquierdo et al. 2019 find larger multipliers where public capital
        is scarce). Without it, the self-financing hurdle does not depend on L and
        returns alone cannot say how much to borrow.
    """
    name: str
    level_effect: Range
    lag_years: Range
    ramp_years: float
    decay: Range
    transient_multiplier: Range
    fiscal_recoup: Range
    recoup_lag_years: float = 0.0
    recoup_years: float = 1.0
    running_cost: float = 0.0
    build_years: int = 1
    saturation: Range = Range(1e9, 1e9, 1e9)
    note: str = ""


@dataclass(frozen=True)
class TierProfile:
    """Where the country borrows: the tier sets how markets and rollover bite.

    premium_bps_per_pt: added basis points on the marginal rate per point of
        debt/GDP above ``premium_anchor`` (ratio); ``premium_convexity`` adds
        bps per point squared above the anchor (the T3 nonlinearity).
    fx_share / fx_beta: share of debt in foreign currency and the depreciation
        per point of growth shortfall below trend (T4 mechanism only).
    gfn_cap: rollover cap on gross financing need, share of GDP (None = off).
    """
    tier: str
    efficiency: Range
    premium_bps_per_pt: Range
    premium_anchor: float = 0.6
    premium_convexity: float = 0.0
    gfn_cap: Optional[float] = None
    fx_share: float = 0.0
    fx_beta: float = 0.0
    note: str = ""

    def premium(self, d: np.ndarray, slope_bps: np.ndarray) -> np.ndarray:
        """Annual decimal premium at debt ratio ``d`` for per-draw slopes (bps per pt)."""
        x = np.maximum(np.asarray(d, float) - self.premium_anchor, 0.0) * 100.0   # points above anchor
        return (slope_bps * x + self.premium_convexity * x ** 2) / 1e4


# ── the stated parameter sets (PARAMETERS.md P-21 to P-26) ──────────────────
# Every number carries its source; "STATED" marks a placeholder range to be grounded.

USES: Dict[str, UseOfFunds] = {
    "infrastructure": UseOfFunds(
        name="infrastructure",
        level_effect=Range(0.0, 1.5, 2.6, "Abiad, Furceri, Topalova 2015 (IMF WP/15/95): +1.5% output after 4 years "
                                          "per 1 pp of GDP, p.10; 2.6% high-efficiency, p.13. Low end 0: Fernald 1999 "
                                          "(a second interstate would not be productive); Ramey 2020 (time to build)"),
        lag_years=Range.fixed(0.0),
        ramp_years=4.0,
        decay=Range(0.03, 0.04, 0.05, "Ramey 2020 chapter, public capital depreciation 0.01 per quarter (pdf p.11); "
                                       "range STATED"),
        transient_multiplier=Range(0.0, 0.0, 0.0, "demand effect folded into the 4-year ramp (Abiad p.10: 0.4% in "
                                                  "year 0)"),
        fiscal_recoup=Range.fixed(0.0),
        running_cost=0.0,
        build_years=3,
        saturation=Range(0.05, 0.10, 0.20, "STATED placeholder: absorptive capacity; direction from Izquierdo et al. 2019 (NBER w26478): multipliers larger where public capital is scarce"),
        note="core public capital; efficiency scales the level effect",
    ),
    "infrastructure_skeptic": UseOfFunds(
        name="infrastructure_skeptic",
        level_effect=Range(0.0, 0.3, 1.0, "STATED skeptic's prior for the US margin: Fernald 1999 (the interstate "
                                          "was a one-time boost; a second network would not be productive, "
                                          "abstract) and Ramey 2020 (time to build mutes short-run effects; "
                                          "output-elasticity estimates biased upward, abstract)"),
        lag_years=Range(0.0, 1.0, 3.0, "STATED: Ramey 2020 time-to-build"),
        ramp_years=4.0,
        decay=Range(0.03, 0.04, 0.05, "as infrastructure"),
        transient_multiplier=Range.fixed(0.0),
        fiscal_recoup=Range.fixed(0.0),
        build_years=3,
        saturation=Range(0.05, 0.10, 0.20, "STATED placeholder: absorptive capacity; direction from Izquierdo et al. 2019 (NBER w26478): multipliers larger where public capital is scarce"),
        note="the same spending under the skeptic's reading of the evidence",
    ),
    "public_rd": UseOfFunds(
        name="public_rd",
        level_effect=Range(1.4, 1.75, 2.1, "Fieldhouse and Mertens 2024 (Dallas Fed WP 2305r2): implied returns "
                                           "140-210% on nondefense R&D capital, p.2"),
        lag_years=Range(2.0, 5.0, 8.0, "STATED: lag after spending. Fieldhouse and Mertens' 8-15 year horizon "
                                        "(p.4) runs from the appropriations shock and includes the spend-out, which "
                                        "the 3-year build already carries"),
        ramp_years=4.0,
        decay=Range(0.10, 0.15, 0.20, "STATED: R&D capital depreciation; Fieldhouse-Mertens p.35 show the elasticity "
                                       "halves (0.18 to 0.09) as depreciation goes from zero to twice BEA's"),
        transient_multiplier=Range.fixed(0.0),
        fiscal_recoup=Range.fixed(0.0),
        build_years=3,
        saturation=Range(0.005, 0.01, 0.03, "STATED placeholder: research capacity (people, labs) limits how fast R&D spending can scale"),
        note="nondefense public R&D",
    ),
    "early_childhood": UseOfFunds(
        name="early_childhood",
        level_effect=Range(0.0, 0.1, 0.25, "STATED placeholder: Garcia, Heckman, Leaf, Prados (NBER w23479) IRR 13.7%, "
                                            "benefit/cost 7.3 (abstract), mostly private and non-GDP benefits"),
        lag_years=Range(15.0, 18.0, 22.0, "STATED: children reach working age"),
        ramp_years=5.0,
        decay=Range.fixed(0.0),
        transient_multiplier=Range.fixed(0.0),
        fiscal_recoup=Range(0.5, 1.0, 1.5, "STATED placeholder anchored on Hendren and Sprung-Keyser 2020 (QJE): child "
                                           "health and education MVPFs average above 5 and many policies paid for "
                                           "themselves (NBER w26144 abstract)"),
        recoup_lag_years=15.0,
        recoup_years=25.0,
        build_years=5,
        saturation=Range(0.01, 0.02, 0.04, "STATED placeholder: the eligible population caps the program"),
        note="child health and education; returns arrive decades later",
    ),
    "transfers": UseOfFunds(
        name="transfers",
        level_effect=Range.fixed(0.0),
        lag_years=Range.fixed(0.0),
        ramp_years=0.0,
        decay=Range.fixed(0.0),
        transient_multiplier=Range(0.3, 0.6, 1.0, "STATED placeholder: Ramey and Zubairy 2018 (JPE) find no evidence "
                                                   "multipliers differ by slack (abstract); numbers to verify in tables"),
        fiscal_recoup=Range.fixed(0.0),
        build_years=1,
        note="untargeted transfers or consumption: demand only",
    ),
}

TIER_PROFILES: Dict[str, TierProfile] = {
    "T1": TierProfile("T1", efficiency=Range(0.5, 1.0, 1.0, "STATED; IMF 2015 efficiency gap ~30% (p.2)"),
                      premium_bps_per_pt=Range(1.0, 2.0, 5.0, "P-01 range; Krishnamurthy and Vissing-Jorgensen "
                                                               "(NBER digest Aug 2007): convenience falls 1.5-4.25 bp "
                                                               "per pt of debt/GDP"),
                      premium_anchor=0.6, note="reserve issuer: convenience yield erodes as debt rises"),
    "T2": TierProfile("T2", efficiency=Range(0.5, 1.0, 1.0, "STATED"),
                      premium_bps_per_pt=Range(1.0, 2.0, 5.0, "P-01 range"),
                      premium_anchor=0.6, note="own currency, central-bank backstop"),
    "T3": TierProfile("T3", efficiency=Range(0.5, 0.85, 1.0, "STATED"),
                      premium_bps_per_pt=Range(2.0, 4.0, 7.4, "STATED post-backstop range; upper end De Grauwe "
                                                               "and Ji 2013 (JIMF 34) Table 1 col 1, eurozone "
                                                               "2000Q1-2011Q3: +0.0744 pp per pt of debt/GDP, p.9"),
                      premium_anchor=0.6, premium_convexity=0.0, gfn_cap=None,
                      note="with an ECB backstop (OMT 2012, TPI 2022): the crisis-era slope is the upper end"),
    "T3_no_backstop": TierProfile("T3_no_backstop", efficiency=Range(0.5, 0.85, 1.0, "STATED"),
                      premium_bps_per_pt=Range(5.0, 7.4, 12.0, "De Grauwe and Ji 2013 Table 1 col 1, p.9"),
                      premium_anchor=0.6, premium_convexity=0.09, gfn_cap=None,
                      note="2010-11 regime: Table 1 col 2 squared term 0.0009 pp per pt^2 = 0.09 bp; a sensitivity, "
                           "not a forecast"),
    "T4": TierProfile("T4", efficiency=Range(0.5, 0.7, 1.0, "IMF 2015 p.19: 0.3% vs 0.6% output by efficiency "
                                                          "quartile"),
                      premium_bps_per_pt=Range(5.0, 10.0, 20.0, "STATED, mechanism illustration only (charter A7)"),
                      premium_anchor=0.4, premium_convexity=0.1, gfn_cap=None,
                      fx_share=0.0, fx_beta=0.0, note="debt intolerance and original sin; never calibrated"),
}


# ── paths and draws ─────────────────────────────────────────────────────────

@dataclass
class BasePaths:
    """Baseline (no-program) macro paths. Arrays are (K, H) in annual decimals.

    ``r_eff`` is the effective rate on the stock; ``i_long`` the marginal rate on
    new debt; ``repricing`` the share of the stock that reprices per period.
    ``d0`` is the debt ratio at the start. ``tau`` is the marginal revenue share of
    extra output. ``amortization`` is the annual share of the stock maturing."""
    g: np.ndarray
    pb: np.ndarray
    r_eff: np.ndarray
    i_long: np.ndarray
    d0: float
    tau: float
    repricing: float
    amortization: float
    ppy: int = 1
    g_trend: Optional[float] = None
    sfa: Optional[np.ndarray] = None     # (K, H) stock-flow shocks, share of GDP per year, same with and without

    @property
    def shape(self) -> Tuple[int, int]:
        return self.g.shape


@dataclass
class Draws:
    """One row per parameter draw (J,)."""
    level: np.ndarray
    lag: np.ndarray
    decay: np.ndarray
    transient: np.ndarray
    recoup: np.ndarray
    efficiency: np.ndarray
    slope_bps: np.ndarray
    saturation: np.ndarray = None

    @classmethod
    def sample(cls, use: UseOfFunds, tier: TierProfile, J: int, rng: np.random.Generator) -> "Draws":
        return cls(level=use.level_effect.draw(rng, J), lag=use.lag_years.draw(rng, J),
                   decay=use.decay.draw(rng, J), transient=use.transient_multiplier.draw(rng, J),
                   recoup=use.fiscal_recoup.draw(rng, J), efficiency=tier.efficiency.draw(rng, J),
                   slope_bps=tier.premium_bps_per_pt.draw(rng, J), saturation=use.saturation.draw(rng, J))

    @classmethod
    def central(cls, use: UseOfFunds, tier: TierProfile) -> "Draws":
        one = lambda r: np.array([r.mode], float)
        return cls(level=one(use.level_effect), lag=one(use.lag_years), decay=one(use.decay),
                   transient=one(use.transient_multiplier), recoup=one(use.fiscal_recoup),
                   efficiency=one(tier.efficiency), slope_bps=one(tier.premium_bps_per_pt),
                   saturation=one(use.saturation))

    def __len__(self) -> int:
        return len(self.level)


# ── the program's own flows ─────────────────────────────────────────────────

def program_schedule(L: float, use: UseOfFunds, draws: Draws, H: int, ppy: int = 1) -> Dict[str, np.ndarray]:
    """Per-draw program flows in annual-rate shares of baseline GDP.

    spend, recoup, running: (J, H), flows during period t.
    level: (J, H + 1), the GDP level gain lambda_t at each date 0..H, summed over
    spend tranches. A tranche's effect starts ``lag`` years after it is spent and
    reaches its full size after ``ramp`` years (a quarter of it in the first year
    of a 4-year ramp), decaying from the spend date. The transient demand effect
    adds ``m * spend_t`` in the spend period only."""
    J = len(draws)
    t = np.arange(H) / ppy
    tt = np.arange(H + 1) / ppy
    n_build = max(int(round(use.build_years * ppy)), 1)
    spend = np.zeros((J, H))
    spend[:, :min(n_build, H)] = L * ppy / n_build            # annual-rate flow; per-period flow = spend / ppy
    tranche = L / n_build
    level = np.zeros((J, H + 1))
    sat = np.full(J, 1e9) if draws.saturation is None else draws.saturation
    eff = draws.efficiency[:, None] / (1.0 + L / sat[:, None])           # diminishing returns to scale
    for j in range(min(n_build, H)):
        age = tt[None, :] - j / ppy                            # years since this tranche
        started = age - draws.lag[:, None]
        if use.ramp_years > 0:
            frac = np.clip(started / use.ramp_years + 1.0 / (use.ramp_years * ppy), 0.0, 1.0)
        else:
            frac = np.ones_like(started)
        frac = np.where(started >= -1e-12, frac, 0.0)
        surv = (1.0 - draws.decay[:, None]) ** np.maximum(age, 0.0)
        level += draws.level[:, None] * eff * tranche * frac * surv
    level[:, :H] += draws.transient[:, None] * spend          # demand effect in the spend periods
    recoup = np.zeros((J, H))
    if np.any(draws.recoup > 0) and use.recoup_years > 0:
        start = use.recoup_lag_years
        inside = (t >= start) & (t < start + use.recoup_years)
        recoup[:, inside] = (draws.recoup[:, None] * L / use.recoup_years)
    running = np.zeros((J, H))
    if use.running_cost > 0:
        running[:, t >= use.build_years] = use.running_cost * L
    return {"spend": spend, "level": level, "recoup": recoup, "running": running}


# ── debt accounting on paths ────────────────────────────────────────────────

def _per_period(x_annual: np.ndarray, ppy: int) -> np.ndarray:
    return (1.0 + np.asarray(x_annual, float)) ** (1.0 / ppy) - 1.0


def debt_paths(base: BasePaths, flows: Optional[Dict[str, np.ndarray]] = None,
               tier: Optional[TierProfile] = None, slope_bps: Optional[np.ndarray] = None,
               d_base: Optional[np.ndarray] = None, fx_dep: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Debt ratio, effective rate, primary balance and GFN along every path.

    Without ``flows`` this is the baseline. With flows (already tiled to the
    path array) the incremental premium is charged against ``d_base``, the
    baseline ratio on the same path, so only the program's own extra debt is
    priced (the baseline rates already embody the historical premium)."""
    K, H = base.shape
    ppy = base.ppy
    lam = np.zeros((K, H + 1)) if flows is None else flows["level"]          # dates 0..H
    PB = base.pb.copy()
    if flows is not None:
        PB = PB + base.tau * lam[:, :H] + flows["recoup"] - flows["spend"] - flows["running"]
    b = np.empty((K, H + 1))
    d = np.empty((K, H + 1))
    r = np.empty((K, H))
    b[:, 0] = base.d0
    d[:, 0] = base.d0
    dr = np.zeros(K)
    s = base.repricing
    for t in range(H):
        if flows is not None and tier is not None and slope_bps is not None and d_base is not None:
            dprem = tier.premium(d[:, t], slope_bps) - tier.premium(d_base[:, t], slope_bps)
            dr = (1.0 - s) * dr + s * dprem
        r[:, t] = base.r_eff[:, t] + dr
        fx = 0.0 if fx_dep is None else fx_dep[:, t]
        b[:, t + 1] = b[:, t] * (1.0 + fx) * (1.0 + _per_period(r[:, t], ppy)) / (1.0 + _per_period(base.g[:, t], ppy)) \
            - PB[:, t] / ppy
        if base.sfa is not None:
            b[:, t + 1] += base.sfa[:, t] / ppy
        # a path past 20x GDP has failed every test; freeze it so the arithmetic stays finite
        b[:, t + 1] = np.minimum(b[:, t + 1], D_FREEZE)
        d[:, t + 1] = b[:, t + 1] / (1.0 + lam[:, t + 1])
    gfn = d[:, :H] * (r + base.amortization) - PB
    # growth of actual GDP over period t: baseline growth times the change in the level gain
    g_act = (1.0 + base.g) * (1.0 + lam[:, 1:]) / (1.0 + lam[:, :-1]) - 1.0
    return {"d": d, "r": r, "PB": PB, "gfn": gfn, "g_act": g_act}


# ── success criteria ────────────────────────────────────────────────────────

FeasibleFn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Criteria:
    """``actual_stance=True`` is the engine's default benchmark (P-04): the path's
    own trailing primary balance must cover pb*, i.e. the debt ratio is not rising
    under the policy actually being run (Bohn's test in trigger form). Otherwise
    ``feasible`` gives the balance the country can deliver at debt d (a capacity
    view); None switches the test off.

    The stance test is level-blind when r < g: a higher ratio then lowers pb*, so
    more debt looks *more* stable. ``flip_point=True`` adds the level test that
    closes that hole: at H the ratio must sit below the point where the tier's
    premium lifts r to g, d_flip = anchor + (g - r) * 100 / slope (Mehrotra and
    Sergeyev's "flipping point", here built from the model's own premium slope,
    drawn per parameter draw). When r >= g already, the stance test governs."""
    horizon_years: float = 10.0
    window_years: float = 3.0
    feasible: Optional[FeasibleFn] = None      # pb the country can deliver at debt d; None = test off
    actual_stance: bool = False                # overrides ``feasible``
    flip_point: bool = False                   # level test: stay below the ratio where the premium makes r >= g
    debt_limit: Optional[float] = None         # ratio; None = test off
    gfn_cap: Optional[float] = None            # share of GDP; None = test off


def success(path: Dict[str, np.ndarray], crit: Criteria, ppy: int, slope_rows: Optional[np.ndarray] = None,
            anchor: float = 0.6) -> Dict[str, np.ndarray]:
    H = min(int(round(crit.horizon_years * ppy)), path["r"].shape[1])
    w = max(int(round(crit.window_years * ppy)), 1)
    d = path["d"]
    dH = d[:, H]
    rbar = path["r"][:, H - w:H].mean(axis=1)
    gbar = path["g_act"][:, H - w:H].mean(axis=1)
    pb_star = dH * (rbar - gbar) / (1.0 + gbar)
    if crit.actual_stance:
        ok_stab = pb_star <= path["PB"][:, H - w:H].mean(axis=1)
    else:
        ok_stab = np.ones(len(dH), bool) if crit.feasible is None else pb_star <= crit.feasible(dH)
    ok_lim = np.ones(len(dH), bool) if crit.debt_limit is None else d[:, 1:H + 1].max(axis=1) <= crit.debt_limit
    ok_roll = np.ones(len(dH), bool) if crit.gfn_cap is None else path["gfn"][:, :H].max(axis=1) <= crit.gfn_cap
    ok_flip = np.ones(len(dH), bool)
    if crit.flip_point and slope_rows is not None:
        # premium = slope_bps * points / 1e4, so r + premium = g at points = (g - r) * 1e4 / slope
        room = np.maximum(gbar - rbar, 0.0) * 1e4 / np.maximum(slope_rows, 1e-9)      # points of debt/GDP
        d_flip = anchor + room / 100.0
        ok_flip = (gbar <= rbar) | (dH <= d_flip)
    return {"success": ok_stab & ok_lim & ok_roll & ok_flip, "stabilizable": ok_stab, "under_limit": ok_lim,
            "rollover": ok_roll, "below_flip": ok_flip, "d_H": dH, "pb_star_H": pb_star}


# ── the metric ──────────────────────────────────────────────────────────────

@dataclass
class LeverageResult:
    L: float
    use: str
    tier: str
    horizon_years: float
    p_base: float                    # P(success) with no program, same paths (median across draws)
    p_with: np.ndarray               # (J,) P(success) per parameter draw
    p_self_financing: np.ndarray     # (J,) P(d_H with <= d_H without)
    debt_cost_q: pd.DataFrame        # quantiles of d_H(with) - d_H(without) per draw summary
    fail_reasons: Dict[str, float]   # share of paths failing each test, central draw pooled
    p_base_draws: Optional[np.ndarray] = None   # (J,) baseline P(success) per draw (the flip test uses the draw's slope)

    @property
    def dp(self) -> np.ndarray:
        """(J,) paired change in P(success): same paths, same parameter draw."""
        base = self.p_base if self.p_base_draws is None else self.p_base_draws
        return self.p_with - base

    def band(self, q=(0.05, 0.5, 0.95)) -> Tuple[float, ...]:
        return tuple(float(np.quantile(self.p_with, x)) for x in q)

    def summary(self) -> pd.Series:
        lo, mid, hi = self.band()
        sf = self.p_self_financing
        return pd.Series({"use": self.use, "tier": self.tier, "L": self.L, "H": self.horizon_years,
                          "P_base": self.p_base, "P_with_med": mid, "P_with_q05": lo, "P_with_q95": hi,
                          "dP_med": float(np.median(self.dp)), "dP_q05": float(np.quantile(self.dp, 0.05)),
                          "P_selffin_med": float(np.median(sf)),
                          "debt_cost_med": float(self.debt_cost_q.loc[0.5, "pooled"]),
                          "debt_cost_q95": float(self.debt_cost_q.loc[0.95, "pooled"])})


def _tile(base: BasePaths, J: int) -> BasePaths:
    rep = lambda a: np.tile(a, (J, 1))
    return replace(base, g=rep(base.g), pb=rep(base.pb), r_eff=rep(base.r_eff), i_long=rep(base.i_long),
                   sfa=None if base.sfa is None else rep(base.sfa))


def evaluate_leverage(base: BasePaths, L: float, use: UseOfFunds, tier: TierProfile, crit: Criteria,
                      draws: Draws, fx_dep: Optional[np.ndarray] = None) -> LeverageResult:
    """P(success) of borrowing ``L`` for ``use`` on every path x every parameter draw."""
    K, H = base.shape
    J = len(draws)
    base_paths = debt_paths(base, fx_dep=fx_dep)
    slope = np.repeat(draws.slope_bps, K)
    base_tiled = {k: np.tile(v, (J, 1)) for k, v in base_paths.items()}
    base_ok = success(base_tiled, crit, base.ppy, slope, tier.premium_anchor)
    p_base_draws = base_ok["success"].reshape(J, K).mean(axis=1)
    tb = _tile(base, J)
    flows = program_schedule(L, use, draws, H, base.ppy)
    flows_t = {k: np.repeat(v, K, axis=0) for k, v in flows.items()}          # draw-major: rows j*K + k
    d_base_t = base_tiled["d"]
    fx_t = None if fx_dep is None else np.tile(fx_dep, (J, 1))
    with_paths = debt_paths(tb, flows_t, tier, slope, d_base_t, fx_dep=fx_t)
    ok = success(with_paths, crit, base.ppy, slope, tier.premium_anchor)
    Hh = min(int(round(crit.horizon_years * base.ppy)), H)
    cost = with_paths["d"][:, Hh] - d_base_t[:, Hh]
    p_with = ok["success"].reshape(J, K).mean(axis=1)
    p_sf = (cost <= 1e-12).reshape(J, K).mean(axis=1)
    qs = (0.05, 0.25, 0.5, 0.75, 0.95)
    cq = pd.DataFrame({"pooled": np.quantile(cost, qs)}, index=list(qs))
    fails = {k: float(1.0 - ok[k].mean()) for k in ("stabilizable", "under_limit", "rollover", "below_flip")}
    res = LeverageResult(L=L, use=use.name, tier=tier.tier, horizon_years=crit.horizon_years,
                         p_base=float(np.median(p_base_draws)), p_with=p_with, p_self_financing=p_sf,
                         debt_cost_q=cq, fail_reasons=fails, p_base_draws=p_base_draws)
    obs.event(channel="sim", kind="leverage.evaluate", L=L, use=use.name, tier=tier.tier, K=K, J=J,
              p_base=round(res.p_base, 4), p_with_med=round(float(np.median(p_with)), 4))
    return res


def safe_leverage(base: BasePaths, use: UseOfFunds, tier: TierProfile, crit: Criteria, draws: Draws,
                  alpha: float = 0.05, grid: Sequence[float] = tuple(np.round(np.arange(0.0, 0.305, 0.01), 3)),
                  quantile: float = 0.5, fx_dep: Optional[np.ndarray] = None) -> Tuple[float, pd.DataFrame]:
    """Largest L on ``grid`` whose paired change in P(success), same paths and same
    parameter draw, stays above -alpha at the given ``quantile`` across draws
    (0.5 = central, 0.05 = conservative). Returns L* and the whole curve."""
    rows = []
    for L in grid:
        res = evaluate_leverage(base, float(L), use, tier, crit, draws, fx_dep=fx_dep)
        rows.append({"L": float(L), "P_base": res.p_base, "P_q": float(np.quantile(res.p_with, quantile)),
                     "P_med": float(np.median(res.p_with)), "P_selffin_med": float(np.median(res.p_self_financing)),
                     "P_selffin_q": float(np.quantile(res.p_self_financing, quantile)),
                     "dP_q": float(np.quantile(res.dp, quantile)),
                     "debt_cost_med": float(res.debt_cost_q.loc[0.5, "pooled"])})
    curve = pd.DataFrame(rows)
    L_star = _leading_run(curve, curve["dP_q"] >= -alpha - 1e-12)
    curve.attrs["L_selffin"] = _leading_run(curve, curve["P_selffin_q"] >= 1.0 - alpha - 1e-12, skip_zero=True)
    return L_star, curve


def _leading_run(curve: pd.DataFrame, ok: pd.Series, skip_zero: bool = False) -> float:
    """Largest L in the leading run of passing grid points (the safe region is
    contiguous from zero; a later pass after a failure does not count). With
    ``skip_zero`` the L = 0 point (trivially passing) is ignored."""
    ok = ok.to_numpy()
    Ls = curve["L"].to_numpy()
    if skip_zero:
        keep = Ls > 0
        ok, Ls = ok[keep], Ls[keep]
        if not len(ok) or not ok[0]:
            return 0.0
    first_fail = int(np.argmin(ok)) if not ok.all() else len(ok)
    return float(Ls[first_fail - 1]) if first_fail > 0 else float("nan")


# ── closed form ─────────────────────────────────────────────────────────────

def break_even_level_effect(r: float, g: float, tau: float, d0_H: float, H: int, decay: float = 0.0) -> float:
    """Smallest constant level effect (per unit spent) for which a one-off,
    debt-financed spend leaves the debt ratio at H no higher than without it.
    Deterministic, annual, no premium, effect from the spend year on, flows at
    period end (the accounting in ``debt_paths``):

        l* = rho^(H-1) / ( tau * sum_{t<H} rho^(H-1-t) (1-delta)^t + d0_H (1-delta)^H )

    The program size cancels: without a premium the hurdle does not depend on L."""
    rho = (1.0 + r) / (1.0 + g)
    t = np.arange(H)
    annuity = float(np.sum(rho ** (H - 1 - t) * (1.0 - decay) ** t))
    return rho ** (H - 1) / (tau * annuity + d0_H * (1.0 - decay) ** H)
