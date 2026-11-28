"""Cross-country tier blocks on the IMF public-finance panel (decision 0008).

A reduced-form, annual macro block per estimation group, built only from data
dated at or before ``as_of`` (expanding window, no look-ahead in estimation;
the data themselves are one revised vintage, charter A7 label "revised-data").

    state      y_t = (r_eff, g, pb): effective rate on the stock, nominal growth,
               primary balance (decimals)
    dynamics   pooled VAR(1) with country fixed effects; residual rows are
               bootstrapped jointly, so cross-variable co-movement in bad years
               (r - g rising while pb falls) is kept, not assumed away
    repricing  per-country share of the stock repriced each year, from
               r_eff_t - r_eff_{t-1} = s (i_long_t - r_eff_{t-1}); doubles as
               the annual amortization share for the rollover test
    feasible   pooled fiscal reaction with fatigue (Ghosh et al. 2013 form):
               pb_t = a_c + b1 d_{t-1} + b2 d_{t-1}^2 + b3 d_{t-1}^3 + c (g_real - mean)
    limit      the upper crossing of the reaction function and pb*(d) at the
               block's long-run r and g plus the tier premium

Estimation groups: T1 is one country, so the US is pooled with T2 ("own
currency"); T3 and T4 are pooled within tier. T4 is a mechanism check only.

The validation (``validate_surge``) asks the question r - g is meant to answer:
will debt rise sharply over the next five years? It compares the block's
simulated probability with expanding-window logistic forecasts from r - g alone
and from (r - g, d, pb), scored out of sample.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import obs
from .leverage import BasePaths, TierProfile

STATE = ("r_eff", "g", "pb")
GROUPS: Dict[str, Tuple[str, ...]] = {
    "own_currency": ("USA", "GBR", "JPN", "CAN", "SWE", "AUS"),
    "T3": ("ITA", "GRC", "ESP", "PRT"),
    "T4": ("BRA", "MEX", "TUR", "ZAF", "IDN", "IND", "COL", "PHL", "THA", "POL"),
}
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}
GROUP_START = {"own_currency": 1980, "T3": 1980, "T4": 2000}   # T4 starts after the 1990s high-inflation era
# Where the panel cannot identify repricing (the US funds heavily with bills, so the 10-year yield is the
# wrong marginal rate), use the engine's own bond-book value. Source noted per override.
REPRICING_OVERRIDE = {"USA": (1.0 / 6.0, "engine InitialState.avg_new_maturity_months = 72 (P-11)")}


@dataclass
class Reaction:
    b: np.ndarray                     # (b1, b2, b3, c)
    a: Dict[str, float]               # country intercepts
    n: int

    def feasible(self, country: str):
        a, (b1, b2, b3, _) = self.a[country], self.b
        return lambda d: a + b1 * np.asarray(d) + b2 * np.asarray(d) ** 2 + b3 * np.asarray(d) ** 3

    @property
    def fatigue(self) -> bool:
        return bool(self.b[2] < 0)


@dataclass
class TierBlock:
    group: str
    as_of: int
    countries: Tuple[str, ...]
    A: np.ndarray
    mu: Dict[str, np.ndarray]          # country intercepts of the VAR
    resid: np.ndarray                  # (n, 4) pooled residual rows: VAR residuals + stock-flow shock
    repricing: Dict[str, float]
    reaction: Reaction
    last: Dict[str, Dict[str, float]]
    tau: Dict[str, float]
    n_obs: int
    max_eig: float

    def long_run(self, country: str) -> np.ndarray:
        return np.linalg.solve(np.eye(3) - self.A, self.mu[country])


def _clean(panel: pd.DataFrame, countries: Iterable[str], as_of: int, start: int) -> pd.DataFrame:
    yrs = panel.index.get_level_values("year")
    keep = (yrs >= start) & (yrs <= as_of) & panel.index.get_level_values("country").isin(list(countries))
    df = panel[keep].copy()
    if len(df):
        assert df.index.get_level_values("year").max() <= as_of, "look-ahead in tier block"
    return df


def fit_tier_block(panel: pd.DataFrame, group: str, as_of: int, start: Optional[int] = None,
                   min_country_obs: int = 8) -> TierBlock:
    countries = GROUPS[group]
    start = GROUP_START[group] if start is None else start
    df = _clean(panel, countries, as_of, start)
    X, Y, SF, mu, last, reprice, tau = [], [], [], {}, {}, {}, {}
    rx_rows = []
    present = []
    for c in countries:
        if c not in df.index.get_level_values("country"):
            continue
        s = df.loc[c].sort_index()
        y = s[list(STATE)].dropna()
        if len(y) < min_country_obs:
            continue
        present.append(c)
        ylag = y.shift(1).dropna()
        ycur = y.loc[ylag.index]
        sf = s["sfa"].reindex(ycur.index).fillna(0.0).to_numpy()
        SF.append(sf - sf.mean())                     # zero-mean shocks: no country drift carried forward
        X.append(ylag.to_numpy() - ylag.to_numpy().mean(0))
        Y.append(ycur.to_numpy() - ycur.to_numpy().mean(0))
        mu[c] = (ycur.to_numpy().mean(0), ylag.to_numpy().mean(0))
        last[c] = {"year": int(y.index.max()), **{k: float(y[k].iloc[-1]) for k in STATE},
                   "d": float(s["d"].dropna().iloc[-1])}
        # repricing share: delta r_eff = s (i_long - r_eff_lag), no intercept
        rr = pd.DataFrame({"dr": s["r_eff"].diff(), "gap": s["i_long"] - s["r_eff"].shift(1)}).dropna()
        if len(rr) >= min_country_obs and float((rr["gap"] ** 2).sum()) > 0:
            reprice[c] = float(np.clip((rr["gap"] * rr["dr"]).sum() / (rr["gap"] ** 2).sum(), 0.03, 0.6))
        rv = s["rev"].dropna()
        tau[c] = float(rv.iloc[-5:].mean()) if len(rv) else 0.35
        # fiscal reaction rows
        fr = pd.DataFrame({"pb": s["pb"], "d": s["d"].shift(1), "gr": s["g_real"]}).dropna()
        fr["c"] = c
        rx_rows.append(fr)
    if not present:
        raise ValueError(f"no country in {group} has {min_country_obs}+ observations by {as_of}")
    Xs, Ys = np.vstack(X), np.vstack(Y)
    A, *_ = np.linalg.lstsq(Xs, Ys, rcond=None)
    A = A.T
    eig = float(np.max(np.abs(np.linalg.eigvals(A))))
    if eig >= 0.98:                                   # keep the block stationary; logged, not silent
        A = A * (0.98 / eig)
        obs.event(channel="sim", kind="tierblock.shrink", group=group, as_of=as_of, max_eig=round(eig, 4))
    mus = {c: mu[c][0] - A @ mu[c][1] for c in present}
    resid = np.vstack([Y[i] - X[i] @ A.T for i in range(len(present))])
    resid = np.column_stack([resid, np.concatenate(SF)])   # column 3: stock-flow shock, same year as the row
    med_s = float(np.median(list(reprice.values()))) if reprice else 0.15
    reprice = {c: reprice.get(c, med_s) for c in present}
    reprice.update({c: v for c, (v, _src) in REPRICING_OVERRIDE.items() if c in reprice})
    reaction = _fit_reaction(pd.concat(rx_rows))
    blk = TierBlock(group=group, as_of=as_of, countries=tuple(present), A=A, mu=mus, resid=resid,
                    repricing=reprice, reaction=reaction, last=last, tau=tau, n_obs=len(Xs), max_eig=eig)
    obs.event(channel="sim", kind="tierblock.fit", group=group, as_of=as_of, n=len(Xs), countries=len(present),
              max_eig=round(eig, 4), fatigue=reaction.fatigue)
    return blk


def _fit_reaction(rows: pd.DataFrame) -> Reaction:
    """Pooled cubic reaction with country fixed effects (within transformation)."""
    rows = rows.copy()
    rows["d2"], rows["d3"] = rows["d"] ** 2, rows["d"] ** 3
    cols = ["d", "d2", "d3", "gr"]
    dm = rows.groupby("c")[cols + ["pb"]].transform(lambda x: x - x.mean())
    b, *_ = np.linalg.lstsq(dm[cols].to_numpy(), dm["pb"].to_numpy(), rcond=None)
    means = rows.groupby("c")[cols + ["pb"]].mean()
    a = {c: float(means.loc[c, "pb"] - means.loc[c, cols].to_numpy() @ b + b[3] * means.loc[c, "gr"])
         for c in means.index}
    # the intercept absorbs the country's mean growth term, so feasible() is evaluated at its own mean growth
    return Reaction(b=b, a=a, n=len(rows))


def debt_limit(block: TierBlock, country: str, tier: TierProfile, slope_bps: Optional[float] = None,
               grid=np.linspace(0.1, 4.0, 391)) -> Optional[float]:
    """Upper crossing of the reaction function and pb*(d) at long-run r and g plus
    the tier premium. None when no stable region exists or no upper crossing lies
    on the grid (reported, never silently set)."""
    r_bar, g_bar, _ = block.long_run(country)
    slope = tier.premium_bps_per_pt.mode if slope_bps is None else slope_bps
    prem = tier.premium(grid, np.full_like(grid, slope))
    pb_star = grid * (r_bar + prem - g_bar) / (1.0 + g_bar)
    room = block.reaction.feasible(country)(grid) - pb_star
    pos = np.nonzero(room > 0)[0]
    if not len(pos):
        return None
    after = np.nonzero(room[pos[0]:] <= 0)[0]
    return float(grid[pos[0] + after[0]]) if len(after) else None


def simulate(block: TierBlock, country: str, K: int, H: int, rng: np.random.Generator,
             r_floor: float = 0.0, include_sfa: bool = True) -> BasePaths:
    """K bootstrap paths of H years from the country's last observation. Each
    year draws one historical residual row, so the stock-flow shock arrives with
    the macro shocks of the same historical year."""
    A, m = block.A, block.mu[country]
    y = np.tile([block.last[country][k] for k in STATE], (K, 1))
    out = np.empty((K, H, 3))
    idx = rng.integers(0, len(block.resid), size=(K, H))
    for t in range(H):
        y = m + y @ A.T + block.resid[idx[:, t], :3]
        y[:, 0] = np.maximum(y[:, 0], r_floor)          # effective-rate lower bound (engine ELB convention)
        out[:, t] = y
    s = block.repricing[country]
    sfa = block.resid[idx, 3] if include_sfa else None
    return BasePaths(g=out[:, :, 1], pb=out[:, :, 2], r_eff=out[:, :, 0], i_long=out[:, :, 0],
                     d0=block.last[country]["d"], tau=block.tau[country], repricing=s, amortization=s, ppy=1,
                     sfa=sfa)


# ── validation: does a path probability beat r - g? ─────────────────────────

def _logit_fit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-2, iters: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        W = p * (1 - p)
        H = Z.T @ (Z * W[:, None]) + ridge * np.eye(len(w))
        w -= np.linalg.solve(H, Z.T @ (p - y) + ridge * w)
    return w, mu, sd


def _logit_predict(fit, X: np.ndarray) -> np.ndarray:
    w, mu, sd = fit
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    return 1.0 / (1.0 + np.exp(-Z @ w))


def _surge_table(panel: pd.DataFrame, horizon: int, threshold: float) -> pd.DataFrame:
    rows = []
    for c, s in panel.groupby(level="country"):
        s = s.droplevel("country").sort_index()
        rg = (s["r_eff"] - s["g"]).rolling(3, min_periods=2).mean()
        fut = s["d"].shift(-horizon)
        for yr in s.index:
            rows.append({"country": c, "year": int(yr), "rg": rg.get(yr), "d": s.at[yr, "d"], "pb": s.at[yr, "pb"],
                         "surge": (float(fut.get(yr) - s.at[yr, "d"]) > threshold) if pd.notna(fut.get(yr)) else np.nan})
    return pd.DataFrame(rows)


def surge_probability(block: TierBlock, country: str, horizon: int, threshold: float, K: int,
                      rng: np.random.Generator) -> float:
    from .leverage import debt_paths
    base = simulate(block, country, K, horizon, rng)
    d = debt_paths(base)["d"]
    return float((d[:, horizon] - d[:, 0] > threshold).mean())


def validate_surge(panel: pd.DataFrame, as_of_years: Sequence[int], horizon: int = 5, threshold: float = 0.15,
                   K: int = 400, seed: int = 0, groups: Sequence[str] = ("own_currency", "T3", "T4")) -> pd.DataFrame:
    """One row per (country, as_of): the block's probability of a debt surge over
    ``horizon`` years and two logistic benchmarks, all fitted on data known at
    as_of (logistic training uses only starts whose outcome was known: year <=
    as_of - horizon). The outcome is read from later data and never used before."""
    rng = np.random.default_rng(seed)
    table = _surge_table(panel, horizon, threshold)
    out = []
    for grp in groups:
        cs = GROUPS[grp]
        start = GROUP_START[grp]
        for Y in as_of_years:
            try:
                blk = fit_tier_block(panel, grp, Y)
            except ValueError:
                continue
            train = table[table.country.isin(cs) & (table.year >= start) & (table.year <= Y - horizon)].dropna()
            fits = {}
            if len(train) >= 20 and 0 < train.surge.mean() < 1:
                yv = train.surge.to_numpy(float)
                fits["rg"] = _logit_fit(train[["rg"]].to_numpy(float), yv)
                fits["rg_d_pb"] = _logit_fit(train[["rg", "d", "pb"]].to_numpy(float), yv)
                base_rate = float(yv.mean())
            else:
                base_rate = np.nan
            for c in blk.countries:
                now = table[(table.country == c) & (table.year == Y)]
                if now.empty or pd.isna(now.surge.iloc[0]) or pd.isna(now.rg.iloc[0]):
                    continue
                row = {"group": grp, "country": c, "as_of": Y, "outcome": float(now.surge.iloc[0]),
                       "rg": float(now.rg.iloc[0]), "d": float(now.d.iloc[0]), "pb": float(now.pb.iloc[0]),
                       "p_block": surge_probability(blk, c, horizon, threshold, K, rng), "p_base_rate": base_rate}
                if fits:
                    row["p_logit_rg"] = float(_logit_predict(fits["rg"], now[["rg"]].to_numpy(float))[0])
                    row["p_logit_rg_d_pb"] = float(_logit_predict(fits["rg_d_pb"], now[["rg", "d", "pb"]].to_numpy(float))[0])
                out.append(row)
    res = pd.DataFrame(out)
    obs.event(channel="analysis", kind="validate_surge", n=len(res), horizon=horizon, threshold=threshold)
    return res


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def score(df: pd.DataFrame, cols: Sequence[str] = ("p_block", "p_logit_rg", "p_logit_rg_d_pb", "p_base_rate")) -> pd.DataFrame:
    rows = []
    for col in cols:
        sub = df.dropna(subset=[col, "outcome"])
        if sub.empty:
            continue
        y, p = sub["outcome"].to_numpy(float), np.clip(sub[col].to_numpy(float), 1e-4, 1 - 1e-4)
        rows.append({"forecast": col, "n": len(sub), "events": int(y.sum()),
                     "brier": float(np.mean((p - y) ** 2)),
                     "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                     "auc": auc(y, p)})
    return pd.DataFrame(rows)
