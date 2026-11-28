"""Cross-country tier blocks (decision 0008): no look-ahead, identity, saturation."""
import numpy as np
import pandas as pd
import pytest

from bond_sim.data import fpp
from bond_sim.sim import crosscountry as cc
from bond_sim.sim import leverage as lev


def _synthetic_raw(countries=("ITA", "GRC", "ESP", "PRT"), years=range(1980, 2021), seed=0):
    rng = np.random.default_rng(seed)
    raw = {k: [] for k in ("d", "pb", "ie", "rgc", "rltir", "rev", fpp.WEO_INFLATION)}
    for c in countries:
        d = 60.0
        for y in years:
            g, infl = rng.normal(2, 2), rng.normal(3, 1)
            pb = rng.normal(0, 2)
            ie = 0.04 * d
            d = d * 1.02 - pb + rng.normal(0, 2)
            for k, v in (("d", d), ("pb", pb), ("ie", ie), ("rgc", g), ("rltir", rng.normal(2, 1)),
                         ("rev", 40.0), (fpp.WEO_INFLATION, infl)):
                raw[k].append((c, y, v))
    return {k: pd.DataFrame(v, columns=["country", "year", "value"]) for k, v in raw.items()}


def test_identity_reconstructs_debt_with_the_stock_flow_term():
    P = fpp.assemble(_synthetic_raw())
    s = P.loc["ITA"].sort_index()
    rebuilt = s["d"].shift(1) * (1 + s["r_eff"]) / (1 + s["g"]) - s["pb"] + s["sfa"]
    assert np.allclose(rebuilt.dropna(), s["d"].loc[rebuilt.dropna().index])


def test_tier_block_ignores_the_future():
    """Fitting as of 2010 must not change when later years are added or altered."""
    raw = _synthetic_raw()
    P_full = fpp.assemble(raw)
    P_cut = P_full[P_full.index.get_level_values("year") <= 2010]
    P_alt = P_full.copy()
    late = P_alt.index.get_level_values("year") > 2010
    P_alt.loc[late, ["pb", "r_eff", "g", "d", "sfa"]] *= 5.0          # poison the future
    a = cc.fit_tier_block(P_cut, "T3", 2010)
    b = cc.fit_tier_block(P_full, "T3", 2010)
    c = cc.fit_tier_block(P_alt, "T3", 2010)
    for x in (b, c):
        assert np.allclose(a.A, x.A) and np.allclose(a.resid, x.resid)
        assert np.allclose(a.reaction.b, x.reaction.b)
        assert all(np.allclose(a.mu[k], x.mu[k]) for k in a.mu)
        assert a.last == x.last


def test_surge_validation_trains_only_on_known_outcomes():
    """The logistic benchmark at as_of Y may only see starts whose 5-year outcome
    was observable by Y; poisoning later outcomes must leave forecasts unchanged."""
    raw = _synthetic_raw()
    P = fpp.assemble(raw)
    v1 = cc.validate_surge(P, [2005], K=50, seed=1, groups=("T3",))
    P2 = P.copy()
    late = P2.index.get_level_values("year") > 2005
    P2.loc[late, "d"] = P2.loc[late, "d"] + 10.0                         # every later outcome becomes a surge
    v2 = cc.validate_surge(P2, [2005], K=50, seed=1, groups=("T3",))
    cols = ["p_block", "p_logit_rg", "p_logit_rg_d_pb"]
    assert np.allclose(v1[cols].to_numpy(), v2[cols].to_numpy())
    assert (v2["outcome"] == 1).all()


def test_saturation_makes_size_matter():
    base = lev.BasePaths(g=np.full((1, 10), 0.04), pb=np.zeros((1, 10)), r_eff=np.full((1, 10), 0.04),
                         i_long=np.full((1, 10), 0.04), d0=1.0, tau=0.3, repricing=0.2, amortization=0.15)
    tier = lev.TierProfile("TX", efficiency=lev.Range.fixed(1.0), premium_bps_per_pt=lev.Range.fixed(0.0))
    use = lev.UseOfFunds(name="sat", level_effect=lev.Range.fixed(0.6), lag_years=lev.Range.fixed(0.0),
                         ramp_years=0.0, decay=lev.Range.fixed(0.0), transient_multiplier=lev.Range.fixed(0.0),
                         fiscal_recoup=lev.Range.fixed(0.0), saturation=lev.Range.fixed(0.05))
    crit = lev.Criteria(horizon_years=10)
    draws = lev.Draws.central(use, tier)
    small = lev.evaluate_leverage(base, 0.01, use, tier, crit, draws)
    large = lev.evaluate_leverage(base, 0.40, use, tier, crit, draws)
    assert small.p_self_financing[0] == 1.0 and large.p_self_financing[0] == 0.0
