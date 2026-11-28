"""The equation library: about a thousand candidate relations per target (925 on the current
panel), selected by data inside limits set by logic.

Built for the ground-up framework (decision 0009). For a target y (growth, the primary
balance, the log debt multiplier) the library generates every candidate term from a
panel of base variables:

    singles       x_{t-1}, change dx_{t-1}, x_{t-2}, log x_{t-1} (positive series),
                  (x_{t-1} - median)^+ threshold, standardized square
    interactions  x_{t-1} * z_{t-1} for every pair of base variables
    state         x_{t-1} * d_{t-1} and x_{t-1} * (r - g)_{t-1}: does a driver matter
                  more when debt is high or the snowball is running?

Everything is lagged at least one year (predictive mode), so a selected term cannot be
the target's own same-year echo.

Selection is honest about degrees of freedom (about 700 country-years, 1,000+ terms):

1. Pooling: country fixed effects removed (within transformation); one coefficient per
   term across countries.
2. Sparsity: ridge-regularized sequentially thresholded least squares (STLSQ): fit,
   drop terms below a threshold, refit.
3. Logic: a single term whose prior sign is set (``Prior``) is dropped whenever its
   estimate has the other sign. Interactions carry no prior.
4. Stability: the whole procedure is rerun on half-samples of countries; a term is kept
   only if it is selected in at least ``keep`` of them.
5. Out of sample: fit on years <= split, score on later years against the fixed-effects
   baseline. A library that does not beat the baseline out of sample selected noise.

Per country (``country_equation``): the selected terms are refit on that country alone,
shrunk toward the pooled coefficients (partial pooling), so a country "plugs in its
data" and gets its own equation without overfitting 40 observations.

Selected terms are predictive associations that passed the logic filter, not causal
estimates; turning one into a structural claim needs an identification argument.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Term:
    name: str
    kind: str                 # single | interaction | state
    bases: Tuple[str, ...]
    prior: int = 0            # +1 / -1 expected sign from logic; 0 = unrestricted


Prior = Dict[str, int]        # base variable -> expected sign of its lagged level on the target


def _lag(s: pd.Series, k: int = 1) -> pd.Series:
    return s.groupby(level="country").shift(k)


def build_library(panel: pd.DataFrame, bases: Sequence[str], prior: Optional[Prior] = None,
                  state: Sequence[str] = ("d", "rg")) -> Tuple[pd.DataFrame, List[Term]]:
    """Candidate design matrix (country, year) x terms, every term lagged >= 1 year."""
    prior = prior or {}
    cols: Dict[str, pd.Series] = {}
    terms: List[Term] = []

    def add(name, series, kind, b, sign=0):
        if series.notna().sum() == 0 or name in cols:
            return
        cols[name] = series
        terms.append(Term(name, kind, tuple(b), sign))

    lagged = {b: _lag(panel[b]) for b in bases if b in panel}
    for b, x1 in lagged.items():
        s = int(np.sign(prior.get(b, 0)))
        add(f"{b}[t-1]", x1, "single", (b,), s)
        add(f"d{b}[t-1]", _lag(panel[b].groupby(level="country").diff()), "single", (b,), 0)
        add(f"{b}[t-2]", _lag(panel[b], 2), "single", (b,), s)
        if (panel[b].dropna() > 0).all():
            add(f"log {b}[t-1]", np.log(x1), "single", (b,), s)
        med = x1.median()
        add(f"({b}-med)+[t-1]", (x1 - med).clip(lower=0), "single", (b,), s)
        z = (x1 - x1.mean()) / (x1.std() or 1.0)
        add(f"{b}^2[t-1]", z ** 2, "single", (b,), 0)
    zs = {b: (x - x.mean()) / (x.std() or 1.0) for b, x in lagged.items()}
    for a, b in combinations(sorted(zs), 2):
        add(f"{a} x {b}[t-1]", zs[a] * zs[b], "interaction", (a, b))
    for st in state:
        if st not in panel:
            continue
        sz = _lag(panel[st])
        sz = (sz - sz.mean()) / (sz.std() or 1.0)
        for b, z in zs.items():
            if b != st:
                add(f"{b} x {st}[t-1]", z * sz, "state", (b, st))
    X = pd.DataFrame(cols)
    return X, terms


def _within(df: pd.DataFrame, time_effects: bool = False) -> pd.DataFrame:
    """Remove country means; with ``time_effects`` also each year's cross-country mean
    (two-way within transformation), so what is left is a country's deviation from the
    world that year. World-level movements belong to the global layer, not here."""
    out = df - df.groupby(level="country").transform("mean")
    if time_effects:
        out = out - out.groupby(level="year").transform("mean")
    return out


def _stlsq(X: np.ndarray, y: np.ndarray, signs: np.ndarray, threshold: float, ridge: float,
           iters: int = 12) -> np.ndarray:
    """Ridge-regularized sequentially thresholded least squares with sign restrictions."""
    p = X.shape[1]
    active = np.ones(p, bool)
    coef = np.zeros(p)
    for _ in range(iters):
        if not active.any():
            break
        Xa = X[:, active]
        b = np.linalg.solve(Xa.T @ Xa + ridge * len(y) * np.eye(Xa.shape[1]), Xa.T @ y)
        coef[:] = 0.0
        coef[active] = b
        keep = (np.abs(coef) >= threshold) & ((signs == 0) | (np.sign(coef) == signs))
        if (keep == active).all():
            break
        active = keep
    coef[~active] = 0.0
    return coef


@dataclass
class Selection:
    target: str
    terms: List[Term]
    frequency: pd.Series                 # selection frequency over half-samples, by term
    selected: List[str]
    pooled: pd.Series                    # pooled coefficients (standardized units) on selected terms
    oos: Dict[str, float] = field(default_factory=dict)
    n_rows: int = 0
    n_candidates: int = 0


def select(panel: pd.DataFrame, target: str, X: pd.DataFrame, terms: List[Term], keep: float = 0.6,
           reps: int = 60, threshold: float = 0.08, ridge: float = 0.05, seed: int = 0,
           min_coverage: float = 0.85, split_year: int = 2010, time_effects: bool = False) -> Selection:
    """Pooled, sign-restricted, stability-selected sparse equation for ``target``."""
    rng = np.random.default_rng(seed)
    y = panel[target]
    # drop thin candidates first, then complete cases
    cov = X.notna().mean()
    use = [t for t in terms if cov.get(t.name, 0) >= min_coverage]
    Xu = X[[t.name for t in use]]
    data = pd.concat([y.rename("__y"), Xu], axis=1).dropna()
    Wd = _within(data, time_effects)
    mu, sd = Wd.mean(), Wd.std().replace(0, 1.0)
    Z = (Wd - mu) / sd
    yv, Xv = Z["__y"].to_numpy(), Z.drop(columns="__y").to_numpy()
    signs = np.array([t.prior for t in use])
    countries = data.index.get_level_values("country").to_numpy()
    uniq = np.unique(countries)
    hits = np.zeros(len(use))
    for _ in range(reps):
        pick = rng.choice(uniq, size=max(2, len(uniq) // 2), replace=False)
        m = np.isin(countries, pick)
        coef = _stlsq(Xv[m], yv[m], signs, threshold, ridge)
        hits += coef != 0
    freq = pd.Series(hits / reps, index=[t.name for t in use]).sort_values(ascending=False)
    chosen = [n for n, f in freq.items() if f >= keep]
    pooled = pd.Series(dtype=float)
    if chosen:
        idx = [freq.index.get_loc(n) for n in chosen]
        cols = [list(Z.columns).index(n) for n in chosen]
        Xs = Z[chosen].to_numpy()
        b = np.linalg.solve(Xs.T @ Xs + ridge * len(yv) * np.eye(len(chosen)), Xs.T @ yv)
        pooled = pd.Series(b, index=chosen)
    sel = Selection(target=target, terms=use, frequency=freq, selected=chosen, pooled=pooled,
                    n_rows=len(data), n_candidates=len(use))
    sel.oos = out_of_sample(data, chosen, split_year, ridge, time_effects)
    return sel


def out_of_sample(data: pd.DataFrame, chosen: List[str], split_year: int, ridge: float,
                  time_effects: bool = False) -> Dict[str, float]:
    """Fit on years <= split, score on later years. Baseline: each country's training-mean
    of the target (fixed effects only). Country means and scaling come from training only."""
    yrs = data.index.get_level_values("year")
    tr, te = data[yrs <= split_year], data[yrs > split_year]
    if te.empty or tr.empty:
        return {}
    cm = tr.groupby(level="country").mean()
    def demean(df):
        c = df.index.get_level_values("country")
        return df - cm.reindex(c).to_numpy()
    trd, ted = demean(tr), demean(te.loc[te.index.get_level_values("country").isin(cm.index)])
    if time_effects:    # each year's cross-country mean, computed within its own sample
        trd = trd - trd.groupby(level="year").transform("mean")
        ted = ted - ted.groupby(level="year").transform("mean")
    y_te = ted["__y"].to_numpy()
    out = {"n_test": int(len(y_te)), "mse_fixed_effects": float(np.mean(y_te ** 2))}
    if chosen:
        sd = trd[chosen].std().replace(0, 1.0)
        Xtr, Xte = (trd[chosen] / sd).to_numpy(), (ted[chosen] / sd).to_numpy()
        b = np.linalg.solve(Xtr.T @ Xtr + ridge * len(Xtr) * np.eye(len(chosen)), Xtr.T @ trd["__y"].to_numpy())
        pred = Xte @ b
        out["mse_library"] = float(np.mean((y_te - pred) ** 2))
    else:
        out["mse_library"] = out["mse_fixed_effects"]
    out["oos_r2_vs_fixed_effects"] = 1.0 - out["mse_library"] / out["mse_fixed_effects"]
    return out


def country_equation(panel: pd.DataFrame, sel: Selection, X: pd.DataFrame, country: str,
                     shrink: float = 1.0) -> pd.DataFrame:
    """The country's own equation on the selected terms, shrunk toward the pooled
    coefficients: b_c = argmin |y_c - X_c b|^2 + shrink * n_c |b - b_pool|^2 (standardized)."""
    if not sel.selected:
        return pd.DataFrame(columns=["term", "pooled", "country", "n"])
    data = pd.concat([panel[sel.target].rename("__y"), X[sel.selected]], axis=1).dropna()
    d = data.xs(country, level="country") if country in data.index.get_level_values("country") else None
    if d is None or len(d) < 5:
        return pd.DataFrame({"term": sel.selected, "pooled": sel.pooled.values,
                             "country": sel.pooled.values, "n": 0})
    d = d - d.mean()
    sd = d.std().replace(0, 1.0)
    Z = d / sd
    Xc, yc = Z[sel.selected].to_numpy(), Z["__y"].to_numpy()
    n = len(yc)
    b0 = sel.pooled.to_numpy()
    bc = np.linalg.solve(Xc.T @ Xc + shrink * n * np.eye(len(b0)), Xc.T @ yc + shrink * n * b0)
    return pd.DataFrame({"term": sel.selected, "pooled": b0, "country": bc, "n": n})
