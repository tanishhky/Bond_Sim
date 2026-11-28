"""World Bank indicators (WDI, source 2; Worldwide Governance Indicators, source 3).

API verified live 2026-11-28: ``https://api.worldbank.org/v2/country/<ISO3;ISO3>/indicator/<code>
?format=json&per_page=20000&date=1960:2025&source=<n>``. Governance codes carry the
``GOV_WGI_`` prefix under source 3. Every value is one revised vintage (charter A7 label
revised-data). ``panel(as_of=Y)`` keeps observations dated Y or earlier, and
``forward_fill`` carries the last known value forward only (never back-fills, never
interpolates across the future), so a value used at year t was published by t.

The registry is the framework's parameter inventory for the data that exist on this
API: each entry names its domain, the channel through which it can reach the debt
multiplier A or the flow B, and the sign logic predicts. Parameters with no API source
(antitrust stringency, alliance networks, central-bank independence, household
dependents per earner) are listed in ``NOT_ON_API`` with the source that has them.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import requests

from .. import obs
from ..decorators import disk_cache

BASE = "https://api.worldbank.org/v2/country/{countries}/indicator/{code}"


@dataclass(frozen=True)
class Indicator:
    code: str
    name: str
    domain: str
    channel: str          # which of r, g, beta (fiscal response), B (flows), stock-flow jumps
    logic: str            # expected direction, argued from mechanism
    source: int = 2
    pct: bool = True      # published in percent (divided by 100 on load)


REGISTRY: Dict[str, Indicator] = {i.code: i for i in [
    # demography
    Indicator("SP.POP.DPND.OL", "old-age dependency", "demography", "B, g",
              "more retirees per worker raises pension and health outlays (B up) and slows labor growth (g down)"),
    Indicator("SP.POP.DPND.YG", "young-age dependency", "demography", "B now, g later",
              "more children raise education outlays now and the labor force in 15-25 years"),
    Indicator("SP.DYN.TFRT.IN", "total fertility", "demography", "g (lagged)",
              "births today are workers in two decades", pct=False),
    Indicator("SP.POP.BRTH.MF", "sex ratio at birth (male per female)", "demography", "g (lagged)",
              "fewer girls per birth means fewer future mothers: replacement fertility rises", pct=False),
    Indicator("SP.DYN.LE00.IN", "life expectancy", "demography", "B",
              "longer retirements at a fixed retirement age raise pension outlays", pct=False),
    Indicator("SP.POP.GROW", "population growth", "demography", "g", "more people, more output"),
    Indicator("SM.POP.NETM", "net migration (people)", "demography", "g",
              "working-age inflow adds labor", pct=False),
    Indicator("SL.EMP.TOTL.SP.ZS", "employment to population (15+)", "demography", "g, B",
              "more providers per person: higher output per head and tax base"),
    Indicator("SL.TLF.CACT.FE.ZS", "female labor participation", "demography", "g",
              "untapped labor supply raises potential output when it enters"),
    Indicator("SP.URB.TOTL.IN.ZS", "urban population share", "demography", "g",
              "agglomeration raises productivity, with diminishing gains"),
    # distribution and social
    Indicator("SI.POV.GINI", "Gini index", "distribution", "beta, r (global), g",
              "polarized societies agree on adjustment less often (beta down); the rich save more (world r down)", pct=False),
    Indicator("GOV_WGI_PV.EST", "political stability", "politics", "r, beta",
              "instability raises the premium and stalls fiscal decisions", source=3, pct=False),
    Indicator("GOV_WGI_VA.EST", "voice and accountability", "politics", "beta",
              "accountable governments face voters who punish both default and austerity", source=3, pct=False),
    # market structure and institutions
    Indicator("GOV_WGI_RQ.EST", "regulatory quality (competition proxy)", "market structure", "g",
              "rules that let entrants compete raise productivity growth", source=3, pct=False),
    Indicator("GOV_WGI_RL.EST", "rule of law", "institutions", "r",
              "creditors charge less where contracts are enforced", source=3, pct=False),
    Indicator("GOV_WGI_GE.EST", "government effectiveness", "institutions", "g (returns on spending)",
              "effective states turn spending into capital, not leakage", source=3, pct=False),
    Indicator("GOV_WGI_CC.EST", "control of corruption", "institutions", "g, r",
              "corruption taxes investment and raises the premium", source=3, pct=False),
    # real economy
    Indicator("NE.GDI.TOTL.ZS", "investment / GDP", "real economy", "g", "capital accumulation raises output"),
    Indicator("NY.GDS.TOTL.ZS", "gross saving / GDP", "real economy", "r",
              "domestic saving funds the state at home, lowering dependence on foreign creditors"),
    Indicator("NE.TRD.GNFS.ZS", "trade / GDP", "real economy", "g (variance)",
              "openness raises growth and exposure to foreign shocks"),
    Indicator("GB.XPD.RSDV.GD.ZS", "R&D / GDP", "real economy", "g (lagged)", "knowledge capital raises productivity"),
    Indicator("SE.XPD.TOTL.GD.ZS", "education spending / GDP", "real economy", "B now, g later",
              "human capital pays back over decades"),
    Indicator("SH.XPD.CHEX.GD.ZS", "health spending / GDP", "real economy", "B", "rises with age and prices"),
    Indicator("SL.UEM.TOTL.ZS", "unemployment", "real economy", "B, g",
              "slack lowers revenue and raises transfers"),
    Indicator("EG.IMP.CONS.ZS", "net energy imports / energy use", "real economy", "g (skew)",
              "importers take terms-of-trade hits when energy spikes"),
    Indicator("GC.TAX.TOTL.GD.ZS", "tax revenue / GDP", "fiscal", "beta, B",
              "a broad tax base is fiscal capacity to respond"),
    # external and financial
    Indicator("BN.CAB.XOKA.GD.ZS", "current account / GDP", "external", "r",
              "persistent deficits mean dependence on foreign savings, a premium in stress"),
    Indicator("FI.RES.TOTL.CD", "total reserves (USD)", "external", "stock-flow jumps",
              "reserves buffer rollover and currency shocks", pct=False),
    Indicator("FS.AST.DOMS.GD.ZS", "domestic credit by the financial sector / GDP", "financial", "r, stock-flow jumps",
              "deep markets absorb issuance; big banks also mean bigger rescue bills"),
    Indicator("FP.CPI.TOTL.ZG", "CPI inflation", "monetary", "r, g",
              "surprise inflation erodes nominal debt; volatile inflation raises the premium"),
    # military and geopolitical
    Indicator("MS.MIL.XPND.GD.ZS", "military expenditure / GDP", "military", "B; r for the hegemon",
              "defense is a budget line; for a reserve issuer, security underwrites demand for its debt"),
    Indicator("MS.MIL.TOTL.TF.ZS", "armed forces / labor force", "military", "g",
              "soldiers are labor not in the civilian economy"),
]}

NOT_ON_API = {
    "antitrust stringency / product-market regulation": "OECD Product Market Regulation indicators",
    "markups and concentration": "firm-level markup estimates (national accounts and listed-firm data)",
    "central-bank independence": "Garriga central bank independence dataset",
    "fiscal rules": "IMF Fiscal Rules Dataset",
    "alliance network and security guarantees": "Correlates of War alliance data",
    "composite military capability": "Correlates of War national material capabilities (CINC)",
    "war and conflict episodes": "UCDP / Correlates of War; Reinhart-Rogoff war years",
    "sanctions exposure": "Global Sanctions Database",
    "reserve-currency share": "IMF COFER",
    "foreign-currency share of public debt": "World Bank / IMF public sector debt statistics",
    "domestic-bank holdings of public debt": "IMF sovereign investor base estimates",
    "household dependents per earner": "household surveys (LIS, national labor force surveys)",
    "top income shares": "World Inequality Database",
    "labor share": "Penn World Table",
    "disaster losses": "EM-DAT",
}


@disk_cache("worldbank")
def _fetch(code: str, countries: str, source: int) -> pd.DataFrame:
    """Raises on failure, so a failed fetch is never written to the cache."""
    url = BASE.format(countries=countries, code=code)
    params = {"format": "json", "per_page": 20000, "date": "1960:2025", "source": source}
    last = None
    for attempt in range(3):
        try:
            with obs.timed(channel="data", kind="worldbank.fetch", code=code, attempt=attempt):
                resp = requests.get(url, params=params, timeout=90)
                resp.raise_for_status()
                return parse(resp.json(), code)
        except requests.RequestException as e:      # the API times out intermittently
            last = e
            time.sleep(5 * (attempt + 1))
    raise last


def parse(payload, code: str) -> pd.DataFrame:
    """API JSON -> long frame (country ISO3, year, value). An error payload returns empty."""
    if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
        return pd.DataFrame(columns=["country", "year", "code", "value"])
    rows = [(r["countryiso3code"], int(r["date"]), code, float(r["value"]))
            for r in payload[1] if r.get("value") is not None and r.get("countryiso3code")]
    return pd.DataFrame(rows, columns=["country", "year", "code", "value"])


def load(countries: Iterable[str], codes: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Wide panel (country, year) x indicator codes, in decimals where published in percent.
    Indicators the API does not return are reported in ``attrs['missing']``."""
    countries = sorted(set(countries))
    joined = ";".join(countries)
    frames, missing = [], []
    for code in (codes or REGISTRY):
        ind = REGISTRY[code]
        try:
            df = _fetch(code, joined, ind.source)
        except requests.RequestException:
            missing.append(code)
            continue
        if df.empty:
            missing.append(code)
            continue
        if ind.pct:
            df = df.assign(value=df["value"] / 100.0)
        frames.append(df)
    wide = pd.concat(frames).pivot_table(index=["country", "year"], columns="code", values="value")
    wide.attrs["missing"] = missing
    obs.event(channel="data", kind="worldbank.loaded", indicators=wide.shape[1], missing=missing)
    return wide.sort_index()


def as_of(panel: pd.DataFrame, year: int) -> pd.DataFrame:
    out = panel[panel.index.get_level_values("year") <= year]
    if len(out):
        assert out.index.get_level_values("year").max() <= year, "look-ahead in WDI panel"
    return out


def forward_fill(panel: pd.DataFrame) -> pd.DataFrame:
    """Carry each country's last published value forward in time only."""
    return panel.groupby(level="country").ffill()


def dependents_per_provider(panel: pd.DataFrame) -> pd.Series:
    """Economy-wide dependents per employed person, from the employment-to-population
    ratio e (ages 15+) and the share of the population aged 15+: everyone not employed is
    a dependent of someone who is. D/P = 1 / (e * s15) - 1, with s15 = 1 / (1 + young
    dependency ratio * w) approximated by the working-age and old shares."""
    e = panel["SL.EMP.TOTL.SP.ZS"]
    young = panel["SP.POP.DPND.YG"]          # children per working-age person
    old = panel["SP.POP.DPND.OL"]            # retirees per working-age person
    share_15plus = (1.0 + old) / (1.0 + young + old)
    return 1.0 / (e * share_15plus) - 1.0
