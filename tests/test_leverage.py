"""Leverage capacity (decision 0008): accounting, the closed form, monotonicity, criteria."""
import numpy as np
import pytest

from bond_sim.sim import leverage as lev


def _flat_base(K=1, H=10, r=0.04, g=0.04, pb=0.0, d0=1.0, tau=0.3, repricing=0.2, amort=0.15):
    return lev.BasePaths(g=np.full((K, H), g), pb=np.full((K, H), pb), r_eff=np.full((K, H), r),
                         i_long=np.full((K, H), r), d0=d0, tau=tau, repricing=repricing, amortization=amort)


def _use(level, decay=0.0, lag=0.0, ramp=0.0, transient=0.0, recoup=0.0, build=1):
    return lev.UseOfFunds(name="test", level_effect=lev.Range.fixed(level), lag_years=lev.Range.fixed(lag),
                          ramp_years=ramp, decay=lev.Range.fixed(decay),
                          transient_multiplier=lev.Range.fixed(transient), fiscal_recoup=lev.Range.fixed(recoup),
                          build_years=build)


NO_PREMIUM = lev.TierProfile("TX", efficiency=lev.Range.fixed(1.0), premium_bps_per_pt=lev.Range.fixed(0.0))


def _cost(base, use, L=0.02, tier=NO_PREMIUM, H=10):
    draws = lev.Draws.central(use, tier)
    res = lev.evaluate_leverage(base, L, use, tier, lev.Criteria(horizon_years=H), draws)
    return float(res.debt_cost_q.loc[0.5, "pooled"]), res


def test_zero_program_changes_nothing():
    base = _flat_base(K=5)
    use = _use(1.5)
    res = lev.evaluate_leverage(base, 0.0, use, NO_PREMIUM, lev.Criteria(), lev.Draws.central(use, NO_PREMIUM))
    assert np.allclose(res.debt_cost_q["pooled"].to_numpy(), 0.0)
    assert res.p_with[0] == pytest.approx(res.p_base)


@pytest.mark.parametrize("r,g,decay", [(0.04, 0.04, 0.0), (0.05, 0.03, 0.0), (0.03, 0.05, 0.04), (0.06, 0.04, 0.15)])
def test_break_even_matches_the_accounting(r, g, decay):
    """At the closed-form hurdle the program exactly pays for itself by H;
    5% above it, the debt ratio ends lower; 5% below, higher."""
    H, tau = 10, 0.3
    base = _flat_base(r=r, g=g, pb=0.01, d0=1.0, tau=tau)
    d0_H = lev.debt_paths(base)["d"][0, H]
    l_star = lev.break_even_level_effect(r, g, tau, d0_H, H, decay)
    at, _ = _cost(base, _use(l_star, decay=decay), H=H)
    hi, _ = _cost(base, _use(l_star * 1.05, decay=decay), H=H)
    lo, _ = _cost(base, _use(l_star * 0.95, decay=decay), H=H)
    assert abs(at) < 1e-10
    assert hi < 0 < lo


def test_hurdle_does_not_depend_on_program_size_without_premium():
    base = _flat_base(r=0.05, g=0.03)
    use = _use(0.5)
    c1, _ = _cost(base, use, L=0.01)
    c5, _ = _cost(base, use, L=0.05)
    assert np.sign(c1) == np.sign(c5)
    assert c5 == pytest.approx(5 * c1, rel=0.02)


def test_denominator_effect_lowers_the_ratio():
    """A pure level gain with no spend divides the ratio by (1 + lambda)."""
    base = _flat_base(r=0.04, g=0.04, d0=1.2)
    flows = {"spend": np.zeros((1, 10)), "recoup": np.zeros((1, 10)), "running": np.zeros((1, 10)),
             "level": np.full((1, 11), 0.01)}
    with_tau0 = lev.BasePaths(**{**base.__dict__, "tau": 0.0})
    d = lev.debt_paths(with_tau0, flows)["d"]
    assert d[0, 10] == pytest.approx(1.2 / 1.01)


def test_success_falls_with_leverage_when_nothing_is_bought():
    rng = np.random.default_rng(0)
    K, H = 400, 10
    base = lev.BasePaths(g=0.04 + 0.02 * rng.standard_normal((K, H)), pb=np.full((K, H), -0.01),
                         r_eff=np.full((K, H), 0.04), i_long=np.full((K, H), 0.045), d0=1.0, tau=0.3,
                         repricing=0.2, amortization=0.15)
    use = _use(0.0)
    tier = lev.TierProfile("TX", efficiency=lev.Range.fixed(1.0), premium_bps_per_pt=lev.Range.fixed(3.0),
                           premium_anchor=0.6)
    crit = lev.Criteria(horizon_years=10, feasible=lambda d: np.full_like(d, 0.01))
    draws = lev.Draws.central(use, tier)
    ps = [float(lev.evaluate_leverage(base, L, use, tier, crit, draws).p_with[0]) for L in (0.0, 0.05, 0.10, 0.20)]
    assert all(a >= b for a, b in zip(ps, ps[1:]))
    assert ps[0] > ps[-1]


def test_premium_charges_only_the_program_debt():
    base = _flat_base(r=0.04, g=0.04, d0=1.0)
    use = _use(0.0)
    steep = lev.TierProfile("TX", efficiency=lev.Range.fixed(1.0), premium_bps_per_pt=lev.Range.fixed(10.0),
                            premium_anchor=0.6)
    c_flat, _ = _cost(base, use, tier=NO_PREMIUM)
    c_steep, _ = _cost(base, use, tier=steep)
    assert c_steep > c_flat > 0
    zero, _ = _cost(base, use, L=0.0, tier=steep)
    assert zero == pytest.approx(0.0, abs=1e-12)


def test_criteria_switch_independently():
    base = _flat_base(K=3, r=0.06, g=0.02, pb=0.0, d0=1.0)
    path = lev.debt_paths(base)
    assert lev.success(path, lev.Criteria(), 1)["success"].all()                       # all tests off
    assert not lev.success(path, lev.Criteria(feasible=lambda d: np.zeros_like(d)), 1)["success"].any()
    assert not lev.success(path, lev.Criteria(debt_limit=1.05), 1)["success"].any()
    assert not lev.success(path, lev.Criteria(gfn_cap=0.10), 1)["success"].any()


def test_flip_point_closes_the_level_blind_spot_when_r_below_g():
    """With r < g the stance test passes at any debt level; the flip test fails once
    the ratio passes anchor + (g - r) * 1e4 / slope points: here 0.6 + 40 / 100 = 1.0.
    Starting at 0.7 the ratio ends near 0.58; starting at 1.5 it ends near 1.24."""
    for d0, expect in ((0.7, True), (1.5, False)):
        base = _flat_base(K=2, r=0.03, g=0.05, pb=0.0, d0=d0)
        path = lev.debt_paths(base)
        stance = lev.success(path, lev.Criteria(actual_stance=True), 1)
        flip = lev.success(path, lev.Criteria(actual_stance=True, flip_point=True), 1,
                           slope_rows=np.full(2, 5.0), anchor=0.6)
        assert stance["success"].all()
        assert flip["success"].all() == expect


def test_safe_leverage_is_the_leading_run():
    rng = np.random.default_rng(1)
    K, H = 300, 10
    base = lev.BasePaths(g=0.035 + 0.02 * rng.standard_normal((K, H)), pb=np.full((K, H), 0.0),
                         r_eff=np.full((K, H), 0.04), i_long=np.full((K, H), 0.04), d0=0.9, tau=0.3,
                         repricing=0.2, amortization=0.15)
    use = _use(0.0)
    crit = lev.Criteria(horizon_years=10, debt_limit=1.1)
    L_star, curve = lev.safe_leverage(base, use, NO_PREMIUM, crit, lev.Draws.central(use, NO_PREMIUM),
                                      alpha=0.05, grid=(0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20))
    assert curve["P_med"].is_monotonic_decreasing
    passing = curve[curve["L"] <= L_star]
    assert (passing["P_q"] >= passing["P_base"] - 0.05 - 1e-12).all()
    assert L_star < 0.20


def test_parameter_draws_spread_the_answer():
    base = _flat_base(K=50, r=0.05, g=0.03)
    use = lev.USES["infrastructure"]
    tier = lev.TIER_PROFILES["T2"]
    draws = lev.Draws.sample(use, tier, 64, np.random.default_rng(2))
    res = lev.evaluate_leverage(base, 0.03, use, tier, lev.Criteria(horizon_years=10), draws)
    assert res.p_self_financing.min() < res.p_self_financing.max()


def test_stated_ranges_are_well_formed():
    for use in lev.USES.values():
        for r in (use.level_effect, use.lag_years, use.decay, use.transient_multiplier, use.fiscal_recoup):
            assert r.low <= r.mode <= r.high
    with pytest.raises(ValueError):
        lev.Range(1.0, 0.5, 2.0)
