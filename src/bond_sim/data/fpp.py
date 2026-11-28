"""IMF Public Finances in Modern History (FPP) plus WEO inflation: the cross-country panel.

Source: the IMF DataMapper API (``https://www.imf.org/external/datamapper/api/v1/<indicator>``),
verified live 2026-11-28. The FPP indicators carry the December 2025 vintage; the
inflation series is the October 2026 World Economic Outlook.

    d        gross public debt, percent of GDP                (FPP)
    pb       primary balance, percent of GDP                  (FPP)
    ie       interest paid on public debt, percent of GDP     (FPP)
    rgc      real GDP growth, percent                         (FPP)
    rltir    real long-term government bond yield, percent    (FPP)
    rev      government revenue, percent of GDP               (FPP)
    PCPIPCH  CPI inflation, annual percent change, 1980+      (WEO; projection years dropped)

Derived, all as decimals (1.0 = 100% of GDP; 0.05 = 5% a year):

    r_eff    effective nominal rate on the stock     = ie_t (1 + g_t) / d_{t-1}
    sfa      stock-flow adjustment (identity residual) = d_t - d_{t-1}(1+r_eff)/(1+g) + pb_t
    infl     CPI inflation
    g        nominal growth                          = (1 + rgc)(1 + infl) - 1
    i_long   nominal long yield (marginal cost)      = (1 + rltir)(1 + infl) - 1

Point-in-time caveat: the API serves one final vintage, so every test on this
panel is a *revised-data* test (charter A7 label). ``panel(as_of=Y)`` keeps only
observations dated Y or earlier, which removes look-ahead in estimation but not
data revisions. CPI stands in for the GDP deflator in ``g`` and ``i_long``
(the panel has no deflator); the identity residual absorbs the gap.

The API ignores a country filter and returns every country, so one call per
indicator is cached and countries are selected locally.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
import requests

from .. import obs
from ..decorators import disk_cache

BASE = "https://www.imf.org/external/datamapper/api/v1"
FPP_INDICATORS = ("d", "pb", "ie", "rgc", "rltir", "rev")
WEO_INFLATION = "PCPIPCH"

# Charter A7 evidence tiers. T4 is mechanisms only: never used to calibrate T1-T3.
TIERS: Dict[str, tuple] = {
    "T1": ("USA",),
    "T2": ("GBR", "JPN", "CAN", "SWE", "AUS"),
    "T3": ("ITA", "GRC", "ESP", "PRT"),
    "T4": ("BRA", "MEX", "TUR", "ZAF", "IDN", "IND", "COL", "PHL", "THA", "POL"),
}
COUNTRY_TIER = {c: t for t, cs in TIERS.items() for c in cs}


@disk_cache("imf_fpp")
def _fetch_indicator(indicator: str) -> pd.DataFrame:
    """One indicator for every country, long format: country, year, value (percent)."""
    url = f"{BASE}/{indicator}"
    with obs.timed(channel="data", kind="imf.fetch", indicator=indicator):
        resp = requests.get(url, timeout=90)
        resp.raise_for_status()
        values = resp.json().get("values", {}).get(indicator, {})
    rows = [(c, int(y), float(v)) for c, series in values.items() for y, v in series.items() if v is not None]
    obs.event(channel="data", kind="imf.parsed", indicator=indicator, rows=len(rows), countries=len(values))
    return pd.DataFrame(rows, columns=["country", "year", "value"])


def parse_payload(payload: dict, indicator: str) -> pd.DataFrame:
    """Parse a raw DataMapper JSON payload (used by tests with a fixture)."""
    values = payload.get("values", {}).get(indicator, {})
    rows = [(c, int(y), float(v)) for c, series in values.items() for y, v in series.items() if v is not None]
    return pd.DataFrame(rows, columns=["country", "year", "value"])


def assemble(raw: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide panel (country, year) with the derived decimal columns. ``raw`` maps
    indicator -> long frame as returned by ``_fetch_indicator`` / ``parse_payload``."""
    wide = None
    for ind, df in raw.items():
        col = df.rename(columns={"value": ind}).set_index(["country", "year"])[[ind]]
        wide = col if wide is None else wide.join(col, how="outer")
    wide = wide.sort_index()
    out = pd.DataFrame(index=wide.index)
    out["d"] = wide["d"] / 100.0
    out["pb"] = wide["pb"] / 100.0
    out["ie"] = wide["ie"] / 100.0
    rgc = wide["rgc"] / 100.0
    infl = wide[WEO_INFLATION] / 100.0 if WEO_INFLATION in wide else np.nan
    out["infl"] = infl
    out["g_real"] = rgc
    out["g"] = (1.0 + rgc) * (1.0 + infl) - 1.0
    out["i_long"] = (1.0 + wide["rltir"] / 100.0) * (1.0 + infl) - 1.0 if "rltir" in wide else np.nan
    d_lag = out.groupby(level="country")["d"].shift(1)
    # ie_t is interest over *this* year's GDP and d_{t-1} is over last year's, so the rate on
    # the stock is ie_t (1 + g_t) / d_{t-1}; with it the identity below holds exactly.
    out["r_eff"] = out["ie"] * (1.0 + out["g"]) / d_lag
    # stock-flow adjustment: what the identity d_t = d_{t-1} (1+r)/(1+g) - pb_t leaves
    # unexplained (bank support, valuation, write-downs, accrual vs cash, data breaks)
    out["sfa"] = out["d"] - d_lag * (1.0 + out["r_eff"]) / (1.0 + out["g"]) + out["pb"]
    out["rev"] = wide["rev"] / 100.0 if "rev" in wide else np.nan
    out["tier"] = [COUNTRY_TIER.get(c, "") for c in out.index.get_level_values("country")]
    # WEO inflation runs into projection years; a row with no fiscal data is not an observation.
    return out[out["d"].notna()]


def load_raw() -> Dict[str, pd.DataFrame]:
    return {ind: _fetch_indicator(ind) for ind in (*FPP_INDICATORS, WEO_INFLATION)}


def panel(countries: Optional[Iterable[str]] = None, as_of: Optional[int] = None,
          start: int = 1980) -> pd.DataFrame:
    """The derived panel, optionally restricted to ``countries`` and to years
    ``start <= year <= as_of``. Nothing dated after ``as_of`` is returned."""
    df = assemble(load_raw())
    years = df.index.get_level_values("year")
    keep = years >= start
    if as_of is not None:
        keep &= years <= int(as_of)
    if countries is not None:
        keep &= df.index.get_level_values("country").isin(list(countries))
    out = df[keep]
    if as_of is not None:
        assert out.index.get_level_values("year").max() <= int(as_of), "look-ahead in FPP panel"
    return out
