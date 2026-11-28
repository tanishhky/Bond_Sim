"""Ground-up framework (decision 0009): the curve engine, the library, demography, the game."""
import numpy as np
import pandas as pd
import pytest

from bond_sim.analysis import cgf, library as lib
from bond_sim.data import wdi
from bond_sim.sim import demography as dem, game


# ── the curve ───────────────────────────────────────────────────────────────

def test_tail_index_matches_the_normal_closed_form():
    """log A ~ N(mu, s^2): K(t) = mu t + s^2 t^2 / 2, so kappa = -2 mu / s^2 exactly."""
    rng = np.random.default_rng(0)
    mu, s = -0.01, 0.04
    A = np.exp(rng.normal(mu, s, 400_000))
    assert cgf.lyapunov(A) == pytest.approx(mu, abs=2e-4)
    assert cgf.tail_index(A) == pytest.approx(-2 * mu / s ** 2, rel=0.05)
    assert cgf.kappa_gaussian(A) == pytest.approx(12.5, rel=0.03)


def test_the_r_minus_g_test_is_one_rung_of_the_ladder():
    """E[A] < 1 (K(1) < 0) holds exactly when kappa > 1."""
    rng = np.random.default_rng(1)
    for mu in (-0.02, -0.005, -0.001):
        A = np.exp(rng.normal(mu, 0.06, 50_000))
        assert (cgf.K(A, 1.0) < 0) == (cgf.tail_index(A) > 1.0)


def test_edge_cases():
    assert np.isinf(cgf.tail_index(np.array([0.9, 0.95, 0.99])))      # never above one: no power tail
    assert np.isnan(cgf.tail_index(np.array([1.02, 1.01, 0.995])))    # typical path explodes
    with pytest.raises(ValueError):
        cgf.K(np.array([1.0, -0.1]), 1.0)


def test_persistent_bad_regimes_lower_kappa_at_the_same_mix():
    rng = np.random.default_rng(2)
    good = np.exp(rng.normal(-0.03, 0.02, 600))
    bad = np.exp(rng.normal(0.01, 0.03, 600))
    # same values and the same 50/50 mix; only the ordering (persistence) differs
    persistent_states = np.repeat(np.tile([0, 1], 12), 50)
    alternating_states = np.tile([0, 1], 600)

    def place(states):
        A = np.empty(len(states))
        A[states == 0], A[states == 1] = good, bad
        return A

    A_p, A_a = place(persistent_states), place(alternating_states)
    k_p, P_p = cgf.markov_kappa(A_p, persistent_states)
    k_a, P_a = cgf.markov_kappa(A_a, alternating_states)
    assert P_p[1, 1] > 0.9 and P_a[1, 1] < 0.1
    assert k_p < k_a


def test_chernoff_bound_holds_against_simulation():
    rng = np.random.default_rng(3)
    A = np.exp(rng.normal(-0.005, 0.05, 20_000))
    H, factor = 10, 1.3
    sims = np.exp(np.log(rng.choice(A, size=(50_000, H))).sum(axis=1))
    assert (sims >= factor).mean() <= cgf.chernoff_bound(A, factor, H) + 1e-3


def test_sensitivity_signs_follow_the_mechanism():
    rng = np.random.default_rng(4)
    r = 0.04 + 0.01 * rng.standard_normal(3000)
    g = 0.05 + 0.02 * rng.standard_normal(3000)
    rho = (1 + r) / (1 + g)
    s = cgf.sensitivities(rho, 0.0, r, g)
    assert s["r +1pp"] < 0 and s["g -1pp"] < 0
    assert s["beta +0.01"] > 0 and s["volatility +10%"] < 0 and s["worst 10% of years removed"] > 0


def test_block_bootstrap_paths_follow_the_recursion():
    A, B = np.full(30, 1.0), np.full(30, 0.01)
    paths = cgf.block_bootstrap_paths(A, B, d0=1.0, horizon=10, reps=5)
    assert np.allclose(paths[:, -1], 1.10)


# ── the library ─────────────────────────────────────────────────────────────

def _panel(seed=0, n_c=12, n_t=40, k=8, wrong_sign=False):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([[f"C{i}" for i in range(n_c)], range(1980, 1980 + n_t)],
                                     names=["country", "year"])
    df = pd.DataFrame(rng.standard_normal((len(idx), k)), index=idx, columns=[f"x{j}" for j in range(k)])
    fe = pd.Series(np.repeat(rng.standard_normal(n_c), n_t), index=idx)
    x0l = df["x0"].groupby(level="country").shift(1)
    x1l = df["x1"].groupby(level="country").shift(1)
    df["y"] = fe + 0.6 * x0l - 0.4 * x1l + 0.3 * rng.standard_normal(len(idx))
    return df


def test_library_recovers_a_planted_equation_and_obeys_signs():
    df = _panel()
    bases = [f"x{j}" for j in range(8)]
    prior = {"x0": +1, "x1": -1}
    X, terms = lib.build_library(df, bases, prior, state=())
    assert len(terms) > 50
    sel = lib.select(df, "y", X, terms, reps=30, seed=1)
    assert "x0[t-1]" in sel.selected and "x1[t-1]" in sel.selected
    assert sel.pooled["x0[t-1]"] > 0 and sel.pooled["x1[t-1]"] < 0
    assert sel.oos["oos_r2_vs_fixed_effects"] > 0.3
    wrong = lib.select(df, "y", *lib.build_library(df, bases, {"x0": -1}, state=()), reps=30, seed=1)
    assert not any(t.startswith("x0[") or t.startswith("log x0") for t in wrong.selected)


def test_library_terms_never_see_the_current_year():
    df = _panel()
    X1, _ = lib.build_library(df, ["x0", "x1"], state=())
    df2 = df.copy()
    df2.loc[df2.index.get_level_values("year") == 2000, ["x0", "x1"]] += 100.0
    X2, _ = lib.build_library(df2, ["x0", "x1"], state=())
    rows = X1.index.get_level_values("year") <= 2000
    single = [c for c in X1.columns if " x " not in c and "^2" not in c and "med" not in c]
    assert np.allclose(X1.loc[rows, single].fillna(0), X2.loc[rows, single].fillna(0))


def test_country_equation_shrinks_toward_the_pool():
    df = _panel()
    X, terms = lib.build_library(df, ["x0", "x1", "x2"], {"x0": 1, "x1": -1}, state=())
    sel = lib.select(df, "y", X, terms, reps=20, seed=2)
    loose = lib.country_equation(df, sel, X, "C0", shrink=0.0)
    tight = lib.country_equation(df, sel, X, "C0", shrink=100.0)
    assert np.allclose(tight["country"], tight["pooled"], atol=0.02)
    assert not np.allclose(loose["country"], loose["pooled"], atol=0.02)


# ── demography ──────────────────────────────────────────────────────────────

def test_replacement_fertility_and_sex_ratio():
    assert dem.replacement_tfr(1.05, 0.98) == pytest.approx(2.0918, abs=1e-4)
    assert dem.replacement_tfr(1.15, 0.98) > dem.replacement_tfr(1.05, 0.98)
    assert dem.net_reproduction_rate(dem.replacement_tfr(1.07, 0.97), 1.07, 0.97) == pytest.approx(1.0)


def test_leslie_growth_is_one_at_replacement():
    """Euler-Lotka: daughters per woman (survival-weighted) = 1 gives a stationary population."""
    surv = np.array([0.99, 0.99, 0.98, 0.98, 0.97, 0.95, 0.9, 0.8, 0.6])
    shape = np.array([0, 0, 0, 0.3, 0.5, 0.2, 0, 0, 0, 0])
    l = np.concatenate([[1.0], np.cumprod(surv)])
    S = 1.05
    tfr = (1 + S) / np.sum(shape * l)
    lam, a = dem.perron(dem.leslie(shape * tfr, surv, S))
    assert lam == pytest.approx(1.0, abs=1e-9)
    assert a.sum() == pytest.approx(1.0)


def test_inverse_problem_hits_the_target_support_ratio():
    surv = np.array([0.99, 0.99, 0.98, 0.98, 0.97, 0.95, 0.9, 0.8, 0.6])
    shape = np.array([0, 0, 0, 0.3, 0.5, 0.2, 0, 0, 0, 0])
    working = range(3, 7)
    tfr = dem.tfr_for_support_ratio(0.78, shape, surv, 1.05, working)
    assert tfr is not None
    _, a = dem.perron(dem.leslie(shape / shape.sum() * tfr, surv, 1.05))
    assert dem.support_ratio(a, working) == pytest.approx(0.78, abs=1e-6)


def test_support_ratio_peaks_at_an_interior_fertility():
    """Children and retirees are both dependents, so workers per dependent is highest at
    an interior fertility rate, not at the highest or lowest one."""
    surv = np.array([0.99, 0.99, 0.98, 0.98, 0.97, 0.95, 0.9, 0.8, 0.6])
    shape = np.array([0, 0, 0, 0.3, 0.5, 0.2, 0, 0, 0, 0])
    tfrs = np.linspace(0.5, 5.0, 46)
    ratios = [dem.support_ratio(dem.perron(dem.leslie(shape / shape.sum() * t, surv, 1.05))[1], range(3, 7))
              for t in tfrs]
    k = int(np.argmax(ratios))
    assert 0 < k < len(tfrs) - 1


# ── the game ────────────────────────────────────────────────────────────────

def test_overborrowing_ratio_and_limit():
    a, r0, c, gamma = 0.2, 0.02, 1.0, 0.5
    for N in (1, 2, 10):
        b_n, b_p = game.nash([a] * N, r0, c, gamma), game.planner([a] * N, r0, c, gamma)
        assert b_n[0] / b_p[0] == pytest.approx(game.overborrowing_ratio(c, gamma, N))
    assert game.overborrowing_ratio(1.0, 0.5, 1) == pytest.approx(1.0)
    assert game.overborrowing_ratio(1.0, 0.5, 10_000) == pytest.approx(2.0, abs=1e-3)


def test_nash_is_a_best_response_and_the_hegemon_borrows_more():
    a = [0.25, 0.15, 0.15, 0.15]
    assert game.best_response_check(a, 0.02, 1.0, 0.3) < 1e-6
    b = game.nash(a, 0.02, 1.0, 0.3)
    assert b[0] > b[1]


# ── data ────────────────────────────────────────────────────────────────────

def test_world_bank_parse_and_dependents():
    payload = [{"page": 1}, [{"countryiso3code": "USA", "date": "2020", "value": 50.0},
                             {"countryiso3code": "USA", "date": "2021", "value": None}]]
    df = wdi.parse(payload, "X")
    assert len(df) == 1 and df.value.iloc[0] == 50.0
    assert wdi.parse([{"message": "bad"}], "X").empty
    panel = pd.DataFrame({"SL.EMP.TOTL.SP.ZS": [0.6], "SP.POP.DPND.YG": [0.25], "SP.POP.DPND.OL": [0.3]})
    assert wdi.dependents_per_provider(panel).iloc[0] > 0
