"""Leverage capacity across the four evidence tiers (decision 0008). Working notes.

    python scripts/leverage_capacity.py [--K 500] [--J 100] [--quick]

Part A, validation: does a path probability of a debt surge beat r - g?
    For every as_of year 1995-2019 and every country in the own-currency group
    (US + T2), T3 and T4, the tier block is fitted on data up to as_of and the
    five-year surge probability is scored against what happened, next to
    expanding-window logistic forecasts from r - g alone and from (r - g, d, pb).

Part B, leverage capacity as of the last data year (2024) for T1-T3: P(success)
    with and without a program of 5% of GDP, the self-financing probability, and
    the safe leverage L*_0.05, for four uses of funds at 10 and 25 years.

Part C, T4 mechanism illustration (never a calibration, charter A7): the same
    program with and without foreign-currency debt that depreciates in bad years.

Outputs: runs/leverage/*.csv (gitignored) and docs/leverage_capacity_findings.md.
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from bond_sim.data import fpp
from bond_sim.sim import crosscountry as cc
from bond_sim.sim import leverage as lev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "leverage"
DOC = ROOT / "docs" / "leverage_capacity_findings.md"


def envelope(panel: pd.DataFrame, country: str, as_of: int, q: float = 0.9, window: int = 30) -> float:
    s = panel.loc[country]["pb"].dropna()
    s = s[(s.index > as_of - window) & (s.index <= as_of)]
    return float(s.quantile(q))


def recalibrate(v: pd.DataFrame, horizon: int = 5) -> pd.Series:
    """Real-time recalibration of the block probability: at as_of Y, a logistic of
    the outcome on logit(p_block), fitted on the same group's forecasts made at
    as_of <= Y - horizon (whose outcomes were known by Y)."""
    out = pd.Series(np.nan, index=v.index)
    lg = lambda p: np.log(np.clip(p, 0.01, 0.99) / (1 - np.clip(p, 0.01, 0.99)))
    for grp, g in v.groupby("group"):
        for Y in sorted(g["as_of"].unique()):
            past = g[g["as_of"] <= Y - horizon]
            if len(past) < 20 or past["outcome"].nunique() < 2:
                continue
            fit = cc._logit_fit(lg(past[["p_block"]].to_numpy(float)), past["outcome"].to_numpy(float))
            now = g[g["as_of"] == Y]
            out.loc[now.index] = cc._logit_predict(fit, lg(now[["p_block"]].to_numpy(float)))
    return out


def part_a(P: pd.DataFrame, K: int) -> pd.DataFrame:
    frames = []
    for thr in (0.10, 0.15, 0.20):
        v = cc.validate_surge(P, range(1995, 2020), horizon=5, threshold=thr, K=K, seed=7)
        v["threshold"] = thr
        v["p_block_cal"] = recalibrate(v)
        frames.append(v)
    return pd.concat(frames, ignore_index=True)


def part_b(P: pd.DataFrame, K: int, J: int, as_of: int, horizons=(10, 25), L_show: float = 0.05,
           grid=tuple(np.round(np.arange(0.0, 0.405, 0.02), 3))) -> pd.DataFrame:
    rows = []
    blocks = {g: cc.fit_tier_block(P, g, as_of) for g in ("own_currency", "T3")}
    for grp, blk in blocks.items():
        for c in blk.countries:
            tier_name = fpp.COUNTRY_TIER[c]
            tier = lev.TIER_PROFILES[tier_name]
            feas_q = envelope(P, c, as_of)
            for H in horizons:
                rng = np.random.default_rng(zlib.crc32(f"{c}-{H}".encode()))
                base = cc.simulate(blk, c, K, H, rng)
                main = lev.Criteria(horizon_years=H, actual_stance=True, flip_point=True)
                variants = {"stance+flip": (main, tier)}
                if H == horizons[0]:
                    variants["stance only"] = (lev.Criteria(horizon_years=H, actual_stance=True), tier)
                    variants["capacity"] = (lev.Criteria(horizon_years=H,
                                                         feasible=lambda d, f=feas_q: np.full_like(d, f)), tier)
                    if tier_name == "T3":
                        variants["stance+flip, no backstop"] = (main, lev.TIER_PROFILES["T3_no_backstop"])
                for vname, (crit, tier_v) in variants.items():
                    for name, use in lev.USES.items():
                        draws = lev.Draws.sample(use, tier_v, J, np.random.default_rng(11))
                        res = lev.evaluate_leverage(base, L_show, use, tier_v, crit, draws)
                        L_c, cur_c = lev.safe_leverage(base, use, tier_v, crit, draws, alpha=0.05, grid=grid,
                                                       quantile=0.5)
                        L_cons, cur_k = lev.safe_leverage(base, use, tier_v, crit, draws, alpha=0.05, grid=grid,
                                                          quantile=0.05)
                        srow = res.summary()
                        rows.append({**srow.to_dict(), "variant": vname, "country": c, "group": grp,
                                     "feasible_pb_q90": feas_q, "d0": base.d0,
                                     "rg_now": blk.last[c]["r_eff"] - blk.last[c]["g"],
                                     "pb_now": blk.last[c]["pb"],
                                     "P_selffin_q05": float(np.quantile(res.p_self_financing, 0.05)),
                                     "P_selffin_q95": float(np.quantile(res.p_self_financing, 0.95)),
                                     "L_star_central": L_c, "L_star_conservative": L_cons,
                                     "L_selffin_central": cur_c.attrs["L_selffin"],
                                     "L_selffin_conservative": cur_k.attrs["L_selffin"],
                                     "fail_stab": res.fail_reasons["stabilizable"],
                                     "fail_flip": res.fail_reasons["below_flip"]})
    return pd.DataFrame(rows)


def part_c(P: pd.DataFrame, K: int, J: int, as_of: int, H: int = 10) -> pd.DataFrame:
    blk = cc.fit_tier_block(P, "T4", as_of)
    rows = []
    for c in blk.countries:
        rng = np.random.default_rng(zlib.crc32(f"T4-{c}".encode()))
        base = cc.simulate(blk, c, K, H, rng)
        g_trend = float(blk.long_run(c)[1])
        crit = lev.Criteria(horizon_years=H, actual_stance=True, flip_point=True)
        for fx_share in (0.0, 0.4):
            # ILLUSTRATIVE: depreciation of 3 points per point of growth shortfall below trend
            dep = fx_share * 3.0 * np.maximum(g_trend - base.g, 0.0)
            tier = lev.TIER_PROFILES["T4"]
            use = lev.USES["infrastructure"]
            draws = lev.Draws.sample(use, tier, J, np.random.default_rng(13))
            L_c, _ = lev.safe_leverage(base, use, tier, crit, draws, alpha=0.05,
                                       grid=tuple(np.round(np.arange(0.0, 0.205, 0.02), 3)), fx_dep=dep)
            res = lev.evaluate_leverage(base, 0.05, use, tier, crit, draws, fx_dep=dep)
            rows.append({"country": c, "fx_share": fx_share, "P_base": res.p_base,
                         "P_with_med": float(np.median(res.p_with)), "L_star_central": L_c})
    return pd.DataFrame(rows)


def fmt_pct(x, nd=0):
    return "" if pd.isna(x) else f"{100 * x:.{nd}f}%"


def write_doc(A: pd.DataFrame, B: pd.DataFrame, C: pd.DataFrame, as_of: int) -> None:
    lines = ["# Leverage capacity across the four tiers (working notes)", "",
             "> **Working notes, not findings.** Run on one revised data vintage (IMF Public Finances in Modern "
             "History, Dec 2025; WEO inflation), with stated parameter ranges, several of them placeholders "
             "(PARAMETERS.md P-21 to P-26). Nothing here has passed the thesis quality gate. Regenerate with "
             "`python scripts/leverage_capacity.py`.", "",
             "## A. Does a path probability beat r - g at forecasting a debt surge?", "",
             "Out-of-sample, expanding window, as_of 1995-2019, five-year horizon. A surge is a rise in the "
             "debt ratio of more than the threshold. Lower Brier and log loss are better; AUC 0.5 is a coin flip. "
             "Overlapping five-year windows make the effective sample much smaller than n.", ""]
    for thr, sub in A.groupby("threshold"):
        lines += [f"### Threshold {int(thr * 100)} points", ""]
        for grp, g2 in [("all", sub)] + list(sub.groupby("group")):
            sc = cc.score(g2, cols=("p_block", "p_block_cal", "p_logit_rg", "p_logit_rg_d_pb", "p_base_rate"))
            if sc.empty:
                continue
            lines.append(f"**{grp}** (events {int(sc['events'].iloc[0])} of {int(sc['n'].iloc[0])})")
            lines.append("")
            lines.append("| Forecast | n | Brier | Log loss | AUC |")
            lines.append("| --- | --- | --- | --- | --- |")
            for _, r in sc.iterrows():
                lines.append(f"| {r['forecast']} | {r['n']} | {r['brier']:.3f} | {r['log_loss']:.3f} | {r['auc']:.3f} |")
            lines.append("")
    lines += [f"## B. Leverage capacity as of {as_of} (T1-T3)", "",
              "Program: 5% of GDP, borrowed and spent over the use's build period. Default success test "
              "(\"stance+flip\"): at the horizon, (1) the path's own trailing three-year primary balance covers "
              "the balance that stabilizes the debt ratio at trailing r and g (the engine's P-04 benchmark), and "
              "(2) when r < g, the ratio sits below the flipping point where the tier premium lifts r to g. "
              "\"stance only\" drops (2) and is level-blind under r < g. \"capacity\" (10 years only) instead asks "
              "whether the stabilizing balance is within the 90th percentile of the country's own primary "
              "balance over the last 30 years. P_base: the same test with no program on the same paths. "
              "L*: the largest program within 5 points of P_base (grid to 40% of GDP; 40% means the test "
              "never bound); central uses the median across parameter draws, conservative the 5th "
              "percentile. L* self-financing: the largest program whose self-financing probability stays at "
              "or above 95% (0% = even 2% of GDP does not pay for itself). "
              "Self-financing: P(debt ratio at H with the program <= without), median and "
              "5th percentile across parameter draws.", ""]
    for (variant, H), sub in B.groupby(["variant", "H"], sort=False):
        lines += [f"### {variant}, horizon {int(H)} years", "",
                  "| Country | Tier | d0 | r-g now | Use | P_base | P_with (q05-q95) | P self-fin (med, q05) | Debt cost at H | L* sustain (central, cons.) | L* self-financing (central, cons.) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for _, r in sub.sort_values(["tier", "country", "use"]).iterrows():
            lines.append(f"| {r['country']} | {r['tier']} | {r['d0']:.2f} | {100 * r['rg_now']:+.1f} | {r['use']} | "
                         f"{fmt_pct(r['P_base'])} | {fmt_pct(r['P_with_med'])} ({fmt_pct(r['P_with_q05'])}-{fmt_pct(r['P_with_q95'])}) | "
                         f"{fmt_pct(r['P_selffin_med'])}, {fmt_pct(r['P_selffin_q05'])} | {100 * r['debt_cost_med']:+.1f} pts | "
                         f"{fmt_pct(r['L_star_central'])}, {fmt_pct(r['L_star_conservative'])} | "
                         f"{fmt_pct(r['L_selffin_central'])}, {fmt_pct(r['L_selffin_conservative'])} |")
        lines.append("")
    lines += ["## C. T4 mechanism illustration (not a calibration)", "",
              "Infrastructure, 5% of GDP, 10 years, T4 pooled dynamics. With fx_share 0.4 the foreign-currency "
              "part of the debt is revalued by an invented 3 points of depreciation per point of growth "
              "shortfall below trend. The point is the direction, not the size.", "",
              "| Country | FX share | P_base | P_with (median) | L* central |", "| --- | --- | --- | --- | --- |"]
    for _, r in C.iterrows():
        lines.append(f"| {r['country']} | {r['fx_share']:.1f} | {fmt_pct(r['P_base'])} | {fmt_pct(r['P_with_med'])} | "
                     f"{fmt_pct(r['L_star_central'])} |")
    lines.append("")
    DOC.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=500)
    ap.add_argument("--J", type=int, default=100)
    ap.add_argument("--as-of", type=int, default=2024)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    K, J = (150, 30) if a.quick else (a.K, a.J)
    OUT.mkdir(parents=True, exist_ok=True)
    P = fpp.panel(countries=[c for g in cc.GROUPS.values() for c in g])
    A = part_a(P, K)
    A.to_csv(OUT / "validation.csv", index=False)
    B = part_b(P, K, J, a.as_of)
    B.to_csv(OUT / "capacity.csv", index=False)
    C = part_c(P, K, J, a.as_of)
    C.to_csv(OUT / "t4_mechanism.csv", index=False)
    write_doc(A, B, C, a.as_of)
    print(f"wrote {DOC} and {OUT}")


if __name__ == "__main__":
    main()
