"""Ground-up framework, first pass on real data (decision 0009). Working notes.

    python scripts/ground_up.py [--countries USA ITA ...] [--reps 1000]

A country "plugs in its data" by being in the IMF and World Bank panels: everything
below is computed from its own history, with no assumed distribution.

1. The curve: debt multiplier A_t = (1 + r_t)/(1 + g_t) - beta_c (beta from the
   country's own fiscal reaction), K(theta) = log mean A^theta, the Lyapunov exponent,
   the tail index kappa (with a moving-block bootstrap interval), its normal and
   third-order approximations, the regime-persistence penalty, the r - g rung K(1),
   one-notch sensitivities, and ten-year debt paths from resampled (A, B) history.
2. The library: 1,000+ candidate terms from 30+ World Bank indicators plus the fiscal
   state, selected under sign restrictions for growth, the primary balance and the log
   multiplier; out-of-sample check; per-country equations for three countries.
3. The global layer: how much of the year-to-year variation in log A is common across
   countries (first principal component), and whether the world debt ratio predicts it.
4. Demography: replacement fertility at each country's sex ratio, the fertility gap,
   dependents per provider.

Outputs: runs/ground_up/*.csv (gitignored) and docs/ground_up_findings.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bond_sim.analysis import cgf, library as lib
from bond_sim.data import fpp, wdi
from bond_sim.sim import crosscountry as cc
from bond_sim.sim import demography as dem

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "ground_up"
DOC = ROOT / "docs" / "ground_up_findings.md"
START = {"T1": 1980, "T2": 1980, "T3": 1980, "T4": 2000}

PRIORS = {
    "g": {"NE.GDI.TOTL.ZS": 1, "SP.POP.GROW": 1, "GB.XPD.RSDV.GD.ZS": 1, "SP.POP.DPND.OL": -1,
          "FP.CPI.TOTL.ZG": 1, "GOV_WGI_RQ.EST": 1, "GOV_WGI_RL.EST": 1, "GOV_WGI_CC.EST": 1,
          "GOV_WGI_GE.EST": 1, "SL.TLF.CACT.FE.ZS": 1, "SL.EMP.TOTL.SP.ZS": 1, "MS.MIL.TOTL.TF.ZS": -1,
          "SM.POP.NETM": 1},
    "pb": {"SP.POP.DPND.OL": -1, "SH.XPD.CHEX.GD.ZS": -1, "MS.MIL.XPND.GD.ZS": -1, "GC.TAX.TOTL.GD.ZS": 1,
           "SL.UEM.TOTL.ZS": -1, "SE.XPD.TOTL.GD.ZS": -1, "d": 1, "GOV_WGI_PV.EST": 1},
    "logrho": {"NE.GDI.TOTL.ZS": -1, "SP.POP.GROW": -1, "SP.POP.DPND.OL": 1, "FP.CPI.TOTL.ZG": -1,
               "GOV_WGI_RL.EST": -1, "GOV_WGI_CC.EST": -1, "BN.CAB.XOKA.GD.ZS": -1, "GB.XPD.RSDV.GD.ZS": -1,
               "d": 1},
}


def fiscal_beta(s: pd.DataFrame, cycle: bool = True) -> float:
    """The country's own response of the primary balance to last year's debt. Without a
    cycle control the estimate is biased down: recessions raise debt and cut the primary
    balance at once. The control is the real-growth gap (Bohn's regression adds the same
    kind of term)."""
    df = pd.DataFrame({"pb": s["pb"], "d": s["d"].shift(1), "gap": s["g_real"] - s["g_real"].mean()}).dropna()
    if len(df) < 10:
        return 0.0
    cols = [np.ones(len(df)), df["d"]] + ([df["gap"]] if cycle else [])
    return float(np.linalg.lstsq(np.column_stack(cols), df["pb"].to_numpy(), rcond=None)[0][1])


def curve_stats(A: np.ndarray) -> dict:
    return {"lambda": cgf.lyapunov(A), "K1": float(cgf.K(A, 1.0)), "kappa": cgf.tail_index(A)}


def part_curve(P: pd.DataFrame, reps: int) -> pd.DataFrame:
    rows = []
    for c in sorted(set(P.index.get_level_values("country"))):
        tier = fpp.COUNTRY_TIER.get(c, "")
        s = P.loc[c].sort_index()
        s = s[s.index >= START.get(tier, 1980)]
        s = s[["d", "pb", "r_eff", "g", "g_real"]].dropna()
        if len(s) < 15:
            continue
        beta_raw = fiscal_beta(s, cycle=False)
        beta = fiscal_beta(s, cycle=True)
        rho = ((1 + s["r_eff"]) / (1 + s["g"])).to_numpy()
        market = curve_stats(rho)                      # beta = 0: the market multiplier alone
        A = rho - beta
        if np.any(A <= 0):
            continue
        d = s["d"].to_numpy()
        # Paths replay history's own r, g, primary balances and stock-flow shocks at today's
        # debt level: A = rho (no estimated response), B = d_t - rho_t d_{t-1} = -pb_t + sfa_t.
        # Pairing an estimated beta with B would carry a level-dependent term computed at
        # historical debt levels into today's, which distorts the drift.
        B = d[1:] - rho[1:] * d[:-1]
        boot = cgf.bootstrap_kappa(A, reps=reps, seed=7)
        stress = (A > np.quantile(A, 0.7)).astype(int)
        k_m, Pm = cgf.markov_kappa(A, stress)
        sens = cgf.sensitivities(rho, beta, s["r_eff"].to_numpy(), s["g"].to_numpy())
        paths = cgf.block_bootstrap_paths(rho[1:], B, d0=float(d[-1]), horizon=10, reps=4000, seed=11)
        m, v, sk = cgf.cumulants(A)
        rows.append({
            "country": c, "tier": tier, "years": f"{s.index.min()}-{s.index.max()}", "n": len(s),
            "d_now": float(d[-1]), "rg_mean": float((s["r_eff"] - s["g"]).mean()),
            "rg_last5": float((s["r_eff"] - s["g"]).iloc[-5:].mean()), "beta": beta, "beta_no_cycle": beta_raw,
            "lambda_market": market["lambda"], "K1_market": market["K1"], "kappa_market": market["kappa"],
            "K1_rg_rung": float(cgf.K(A, 1.0)), "lambda": m, "var_logA": v, "skew_logA": sk,
            "kappa": sens["kappa"], "kappa_normal": cgf.kappa_gaussian(A), "kappa_3rd": cgf.kappa_third_order(A),
            "kappa_regime": k_m, "stay_in_stress": float(Pm[1, 1]) if Pm.shape == (2, 2) else np.nan,
            **{k: v_ for k, v_ in boot.items()},
            **{f"dk[{k}]": v_ for k, v_ in sens.items() if k != "kappa"},
            "P(d10 > d0+20pts)": float((paths[:, -1] > d[-1] + 0.20).mean()),
            "P(d10 < d0)": float((paths[:, -1] < d[-1]).mean()),
            "d10_median": float(np.median(paths[:, -1])),
            "chernoff_P(prod A > 1.2, 10y)": cgf.chernoff_bound(A, 1.2, 10),
        })
    return pd.DataFrame(rows)


def build_panel(P: pd.DataFrame, W: pd.DataFrame) -> pd.DataFrame:
    base = P[["d", "pb", "r_eff", "g", "i_long", "infl", "rev"]].copy()
    base["rg"] = base["r_eff"] - base["g"]
    base["logrho"] = np.log((1 + base["r_eff"]) / (1 + base["g"]))
    world = base["d"].groupby(level="year").mean().rename("d_world")
    base = base.join(world, on="year")
    panel = base.join(W, how="left")
    panel = wdi.forward_fill(panel)
    return panel[(panel.index.get_level_values("year") >= 1997)]


LADDER = ((0.08, 0.6), (0.04, 0.5), (0.02, 0.5))   # (coefficient threshold, stability keep): strict to loose


def part_library(panel: pd.DataFrame):
    """Each target at three selection strengths. The middle one is reported in detail; the
    ladder shows what loosening does out of sample (the degrees-of-freedom check)."""
    bases = [c for c in panel.columns if c not in ("logrho", "g", "pb", "r_eff")]
    results = {}
    for target in ("g", "pb", "logrho"):
        X, terms = lib.build_library(panel, [b for b in bases if b != target], PRIORS.get(target),
                                     state=("d", "rg", "d_world"))
        ladder = []
        for thr, keep in LADDER:
            s = lib.select(panel, target, X, terms, keep=keep, reps=40, seed=3, min_coverage=0.8,
                           split_year=2012, threshold=thr, time_effects=True)
            ladder.append((thr, keep, len(s.selected), s.oos.get("oos_r2_vs_fixed_effects", float("nan"))))
            if (thr, keep) == LADDER[1]:
                sel = s
        eqs = {c: lib.country_equation(panel, sel, X, c) for c in ("USA", "ITA", "JPN")}
        results[target] = (sel, eqs, len(terms), ladder)
    return results


def part_global(P: pd.DataFrame) -> dict:
    s = P[["r_eff", "g", "d"]].dropna()
    la = np.log((1 + s["r_eff"]) / (1 + s["g"])).unstack("country")
    la = la.loc[1980:2024, [c for c in cc.GROUPS["own_currency"] + cc.GROUPS["T3"] if c in la.columns]].dropna()
    Z = (la - la.mean()) / la.std()
    w = np.linalg.eigvalsh(np.corrcoef(Z.to_numpy().T))
    corr = np.corrcoef(Z.to_numpy().T)
    off = corr[~np.eye(len(corr), dtype=bool)]
    world_d = s["d"].groupby(level="year").mean()
    df = pd.DataFrame({"la": np.log((1 + s["r_eff"]) / (1 + s["g"]))})
    df["wd"] = world_d.shift(1).reindex(df.index.get_level_values("year")).to_numpy()
    df = df.dropna()
    dm = df - df.groupby(level="country").transform("mean")
    slope = float((dm["wd"] * dm["la"]).sum() / (dm["wd"] ** 2).sum())
    resid = dm["la"] - slope * dm["wd"]
    se = float(np.sqrt((resid ** 2).sum() / (len(dm) - 1) / (dm["wd"] ** 2).sum()))
    return {"countries": la.shape[1], "years": f"{la.index.min()}-{la.index.max()}",
            "pc1_share": float(w[-1] / w.sum()), "mean_pairwise_corr": float(off.mean()),
            "world_debt_slope": slope, "world_debt_t_naive": slope / se}


def part_demography(W: pd.DataFrame) -> pd.DataFrame:
    latest = wdi.forward_fill(W).groupby(level="country").last()
    out = pd.DataFrame(index=latest.index)
    out["tfr"] = latest["SP.DYN.TFRT.IN"]
    out["sex_ratio_birth"] = latest["SP.POP.BRTH.MF"]
    # survival to the mean childbearing age (about 29): STATED 0.99 where life expectancy >= 78, else 0.97
    l_m = np.where(latest["SP.DYN.LE00.IN"] >= 78, 0.99, 0.97)
    out["replacement_tfr"] = [dem.replacement_tfr(s, l) for s, l in zip(out["sex_ratio_birth"], l_m)]
    out["fertility_gap"] = out["tfr"] - out["replacement_tfr"]
    out["old_dependency"] = latest["SP.POP.DPND.OL"]
    out["dependents_per_provider"] = wdi.dependents_per_provider(latest)
    return out


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    if isinstance(x, float) and np.isinf(x):
        return "no tail"
    return f"{x:.{nd}f}"


def write_doc(C, L, G, D):
    lines = ["# Ground-up framework: first pass (working notes)", "",
             "> **Working notes, not findings.** One revised vintage of the IMF Public Finances in Modern History "
             "panel and World Bank indicators; nothing here has passed the thesis quality gate. Regenerate with "
             "`python scripts/ground_up.py`.", "",
             "## 1. The curve, country by country", "",
             "A = (1 + r)/(1 + g) - beta, beta = the country's own primary-balance response to last year's debt. "
             "K(1) < 0 is the r - g (Bohn) rung; kappa is the tail index (K(kappa) = 0), with its moving-block "
             "bootstrap 5-95% interval; kappa_regime adds the persistence of stress years (A above its 70th "
             "percentile). 'no tail' = A never exceeded 1 in the sample; 'n/a' = the typical path explodes.", "",
             "Two versions: the market multiplier alone (beta = 0) and with the country's cycle-controlled "
             "fiscal response. The uncontrolled response is shown for comparison: it is biased down because "
             "recessions raise debt and cut the primary balance together.", "",
             "| Country | Tier | Years | Debt now | r - g mean | kappa market (beta=0) | K(1) market | beta no cycle | beta cycle | kappa with beta | 5-95% | kappa normal | kappa regime | P(+20 pts in 10y) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in C.sort_values("kappa_market").iterrows():
        lines.append(f"| {r.country} | {r.tier} | {r.years} | {r.d_now:.2f} | {100 * r.rg_mean:+.1f}% | {fmt(r.kappa_market, 1)} | "
                     f"{r.K1_market:+.4f} | {r.beta_no_cycle:+.3f} | {r.beta:+.3f} | {fmt(r.kappa, 1)} | "
                     f"{fmt(r.kappa_q05, 1)}-{fmt(r.kappa_q95, 1)} | {fmt(r.kappa_normal, 1)} | {fmt(r.kappa_regime, 1)} | "
                     f"{100 * r['P(d10 > d0+20pts)']:.0f}% |")
    lines += ["", "### What moves kappa (change in kappa from one notch, recomputed on the sample)", "",
              "| Country | r +1pp | g -1pp | beta +0.01 | volatility +10% | worst 10% removed |", "| --- | --- | --- | --- | --- | --- |"]
    for _, r in C.sort_values("kappa").iterrows():
        lines.append(f"| {r.country} | {fmt(r['dk[r +1pp]'], 1)} | {fmt(r['dk[g -1pp]'], 1)} | {fmt(r['dk[beta +0.01]'], 1)} | "
                     f"{fmt(r['dk[volatility +10%]'], 1)} | {fmt(r['dk[worst 10% of years removed]'], 1)} |")
    lines += ["", "## 2. The equation library", ""]
    lines += ["Country and year effects are removed (two-way), so each equation explains a country's "
              "deviation from the world that year; the world itself is section 3. Every term is lagged at least "
              "a year. Out of sample: fit to 2012, test 2013-2023; R-squared against country and year effects "
              "alone (zero = no better, negative = worse).", ""]
    for target, (sel, eqs, n_terms, ladder) in L.items():
        lines += [f"### Target: {target}", "",
                  f"{n_terms} candidate terms generated; {sel.n_candidates} with enough coverage; {sel.n_rows} "
                  f"country-years (1997-2023, forward-filled).", "",
                  "| Selection strength (threshold, stability) | Terms kept | Out-of-sample R-squared |",
                  "| --- | --- | --- |"]
        for thr, keep, n_kept, r2 in ladder:
            lines.append(f"| {thr}, {keep} | {n_kept} | {r2:+.2f} |")
        lines += ["", f"Detail at the middle strength ({LADDER[1][0]}, {LADDER[1][1]}):", ""]
        if sel.selected:
            lines += ["| Term | Selection frequency | Pooled coefficient (standardized) |", "| --- | --- | --- |"]
            for t in sel.selected:
                lines.append(f"| {t} | {sel.frequency[t]:.2f} | {sel.pooled[t]:+.3f} |")
            lines.append("")
            for c, eq in eqs.items():
                lines.append(f"{c} own equation (shrunk toward the pool, n = {int(eq['n'].iloc[0]) if len(eq) else 0}): " +
                             ", ".join(f"{t} {b:+.2f}" for t, b in zip(eq["term"], eq["country"])))
                lines.append("")
        else:
            lines += ["Nothing survived selection.", ""]
    lines += ["## 3. The global layer", "",
              f"Log multiplier, {G['countries']} countries (US, T2, T3), {G['years']}: the first principal component "
              f"explains {100 * G['pc1_share']:.0f}% of the variation; mean pairwise correlation {G['mean_pairwise_corr']:.2f}. "
              f"Within-country slope of log A on last year's average world debt ratio: {G['world_debt_slope']:+.4f} "
              f"(naive t = {G['world_debt_t_naive']:.1f}; overlapping years, so read as indicative).", "",
              "## 4. Demography", "",
              "Replacement fertility = (1 + sex ratio at birth) / survival to the mean childbearing age (survival "
              "STATED: 0.99 where life expectancy is 78 or more, else 0.97). Dependents per provider = everyone "
              "not employed per employed person.", "",
              "| Country | TFR | Sex ratio at birth | Replacement TFR | Gap | Old-age dependency | Dependents per provider |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for c, r in D.sort_values("fertility_gap").iterrows():
        lines.append(f"| {c} | {fmt(r.tfr)} | {fmt(r.sex_ratio_birth, 3)} | {fmt(r.replacement_tfr)} | {fmt(r.fertility_gap)} | "
                     f"{fmt(r.old_dependency)} | {fmt(r.dependents_per_provider)} |")
    lines.append("")
    DOC.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    countries = [c for g in cc.GROUPS.values() for c in g]
    P = fpp.panel(countries=countries)
    W = wdi.load(countries)
    C = part_curve(P, a.reps)
    C.to_csv(OUT / "curve.csv", index=False)
    panel = build_panel(P, W)
    L = part_library(panel)
    for target, (sel, eqs, n, ladder) in L.items():
        sel.frequency.to_csv(OUT / f"library_{target}_frequency.csv")
    G = part_global(P)
    D = part_demography(W)
    D.to_csv(OUT / "demography.csv")
    write_doc(C, L, G, D)
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
