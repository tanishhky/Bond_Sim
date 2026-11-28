# Ground-up framework: first pass (working notes)

> **Working notes, not findings.** One revised vintage of the IMF Public Finances in Modern History panel and World Bank indicators; nothing here has passed the thesis quality gate. Regenerate with `python scripts/ground_up.py`.

## 1. The curve, country by country

A = (1 + r)/(1 + g) - beta, beta = the country's own primary-balance response to last year's debt. K(1) < 0 is the r - g (Bohn) rung; kappa is the tail index (K(kappa) = 0), with its moving-block bootstrap 5-95% interval; kappa_regime adds the persistence of stress years (A above its 70th percentile). 'no tail' = A never exceeded 1 in the sample; 'n/a' = the typical path explodes.

Two versions: the market multiplier alone (beta = 0) and with the country's cycle-controlled fiscal response. The uncontrolled response is shown for comparison: it is biased down because recessions raise debt and cut the primary balance together.

| Country | Tier | Years | Debt now | r - g mean | kappa market (beta=0) | K(1) market | beta no cycle | beta cycle | kappa with beta | 5-95% | kappa normal | kappa regime | P(+20 pts in 10y) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COL | T4 | 2000-2024 | 0.61 | -0.3% | 2.8 | -0.0012 | -0.141 | -0.141 | n/a | n/a-n/a | n/a | n/a | 25% |
| PRT | T3 | 1980-2024 | 0.95 | -1.1% | 7.3 | -0.0072 | +0.010 | +0.017 | 22.4 | 4.9-39.1 | 21.3 | 10.8 | 38% |
| ESP | T3 | 1980-2024 | 1.02 | -1.2% | 8.6 | -0.0091 | -0.005 | -0.007 | 2.6 | 0.4-14.3 | 2.6 | 0.9 | 49% |
| GRC | T3 | 1980-2024 | 1.55 | -2.0% | 9.0 | -0.0144 | +0.028 | +0.029 | 23.0 | 8.3-37.3 | 26.1 | 11.9 | 44% |
| PHL | T4 | 2000-2024 | 0.57 | -3.1% | 20.2 | -0.0275 | +0.045 | +0.035 | 34.5 | 21.4-34.9 | 81.7 | 32.6 | 8% |
| TUR | T4 | 2000-2024 | 0.24 | -12.4% | 21.5 | -0.0852 | +0.145 | +0.144 | no tail | n/a-n/a | 20.6 | no tail | 1% |
| THA | T4 | 2000-2024 | 0.63 | -2.6% | 24.8 | -0.0237 | -0.100 | -0.124 | n/a | n/a-n/a | n/a | n/a | 10% |
| POL | T4 | 2000-2024 | 0.55 | -2.3% | 36.8 | -0.0202 | +0.067 | +0.009 | 62.2 | 34.3-136.0 | 34.0 | 55.4 | 3% |
| USA | T1 | 1980-2024 | 1.22 | -1.7% | 40.2 | -0.0150 | -0.083 | -0.080 | n/a | n/a-n/a | n/a | n/a | 32% |
| IND | T4 | 2000-2024 | 0.81 | -5.2% | 40.6 | -0.0458 | -0.030 | -0.067 | n/a | 0.8-34.2 | n/a | n/a | 4% |
| IDN | T4 | 2000-2024 | 0.40 | -5.4% | 46.3 | -0.0482 | +0.079 | +0.086 | no tail | n/a-n/a | 163.3 | no tail | 4% |
| AUS | T2 | 1980-2024 | 0.50 | +5.6% | n/a | +0.0507 | -0.076 | -0.072 | n/a | n/a-n/a | n/a | n/a | 68% |
| BRA | T4 | 2000-2024 | 0.87 | +4.1% | n/a | +0.0381 | -0.090 | -0.085 | n/a | n/a-n/a | n/a | n/a | 48% |
| CAN | T2 | 1980-2024 | 1.11 | +2.6% | n/a | +0.0246 | +0.033 | +0.015 | n/a | 0.5-20.6 | n/a | n/a | 59% |
| GBR | T2 | 1980-2024 | 1.01 | +1.6% | n/a | +0.0157 | -0.052 | -0.051 | n/a | n/a-n/a | n/a | n/a | 62% |
| ITA | T3 | 1980-2024 | 1.35 | +1.2% | n/a | +0.0135 | +0.043 | +0.043 | 34.4 | 19.7-70.5 | 28.1 | 22.3 | 63% |
| JPN | T2 | 1980-2024 | 2.37 | +0.3% | n/a | +0.0031 | -0.029 | -0.019 | n/a | n/a-n/a | n/a | n/a | 85% |
| MEX | T4 | 2000-2024 | 0.58 | +2.0% | n/a | +0.0196 | +0.038 | +0.038 | 17.8 | 5.6-48.3 | 23.2 | 10.2 | 14% |
| SWE | T2 | 1980-2024 | 0.33 | +1.3% | n/a | +0.0121 | +0.114 | +0.101 | 115.9 | 81.2-116.5 | 85.2 | 89.2 | 9% |
| ZAF | T4 | 2000-2024 | 0.76 | +0.9% | n/a | +0.0090 | -0.048 | -0.010 | n/a | n/a-n/a | n/a | n/a | 55% |

### What moves kappa (change in kappa from one notch, recomputed on the sample)

| Country | r +1pp | g -1pp | beta +0.01 | volatility +10% | worst 10% removed |
| --- | --- | --- | --- | --- | --- |
| ESP | n/a | n/a | 8.1 | -0.5 | 5.9 |
| MEX | -7.6 | -8.0 | 6.7 | -2.8 | 45.6 |
| PRT | -8.3 | -8.6 | 8.6 | -3.9 | 35.6 |
| GRC | -4.8 | -5.1 | 5.0 | -4.0 | 42.5 |
| ITA | -11.1 | -11.8 | 10.8 | -5.9 | no tail |
| PHL | -4.4 | -4.8 | 4.7 | -5.6 | no tail |
| POL | -27.4 | -28.0 | 45.3 | -13.9 | 34.9 |
| SWE | -27.3 | -30.2 | 49.9 | -33.3 | no tail |
| IDN | n/a | n/a | n/a | n/a | n/a |
| TUR | n/a | n/a | n/a | no tail | n/a |
| AUS | n/a | n/a | n/a | n/a | n/a |
| BRA | n/a | n/a | n/a | n/a | n/a |
| CAN | n/a | n/a | n/a | n/a | n/a |
| COL | n/a | n/a | n/a | n/a | n/a |
| GBR | n/a | n/a | n/a | n/a | n/a |
| IND | n/a | n/a | n/a | n/a | n/a |
| JPN | n/a | n/a | n/a | n/a | n/a |
| THA | n/a | n/a | n/a | n/a | n/a |
| USA | n/a | n/a | n/a | n/a | n/a |
| ZAF | n/a | n/a | n/a | n/a | n/a |

## 2. The equation library

Country and year effects are removed (two-way), so each equation explains a country's deviation from the world that year; the world itself is section 3. Every term is lagged at least a year. Out of sample: fit to 2012, test 2013-2023; R-squared against country and year effects alone (zero = no better, negative = worse).

### Target: g

925 candidate terms generated; 882 with enough coverage; 395 country-years (1997-2023, forward-filled).

| Selection strength (threshold, stability) | Terms kept | Out-of-sample R-squared |
| --- | --- | --- |
| 0.08, 0.6 | 0 | +0.00 |
| 0.04, 0.5 | 10 | -0.06 |
| 0.02, 0.5 | 117 | -0.45 |

Detail at the middle strength (0.04, 0.5):

| Term | Selection frequency | Pooled coefficient (standardized) |
| --- | --- | --- |
| MS.MIL.XPND.GD.ZS x SP.URB.TOTL.IN.ZS[t-1] | 0.60 | -0.028 |
| GOV_WGI_VA.EST x MS.MIL.XPND.GD.ZS[t-1] | 0.57 | -0.027 |
| (MS.MIL.XPND.GD.ZS-med)+[t-1] | 0.57 | +0.108 |
| NE.TRD.GNFS.ZS x i_long[t-1] | 0.57 | +0.129 |
| NE.GDI.TOTL.ZS x rg[t-1] | 0.55 | -0.389 |
| NY.GDS.TOTL.ZS x rg[t-1] | 0.55 | -0.186 |
| BN.CAB.XOKA.GD.ZS x GOV_WGI_VA.EST[t-1] | 0.53 | -0.052 |
| NY.GDS.TOTL.ZS x SP.DYN.TFRT.IN[t-1] | 0.53 | -0.113 |
| BN.CAB.XOKA.GD.ZS x i_long[t-1] | 0.53 | +0.366 |
| SE.XPD.TOTL.GD.ZS x SL.UEM.TOTL.ZS[t-1] | 0.50 | -0.174 |

USA own equation (shrunk toward the pool, n = 9): MS.MIL.XPND.GD.ZS x SP.URB.TOTL.IN.ZS[t-1] -0.08, GOV_WGI_VA.EST x MS.MIL.XPND.GD.ZS[t-1] -0.12, (MS.MIL.XPND.GD.ZS-med)+[t-1] +0.06, NE.TRD.GNFS.ZS x i_long[t-1] +0.20, NE.GDI.TOTL.ZS x rg[t-1] -0.28, NY.GDS.TOTL.ZS x rg[t-1] -0.10, BN.CAB.XOKA.GD.ZS x GOV_WGI_VA.EST[t-1] -0.13, NY.GDS.TOTL.ZS x SP.DYN.TFRT.IN[t-1] -0.00, BN.CAB.XOKA.GD.ZS x i_long[t-1] +0.51, SE.XPD.TOTL.GD.ZS x SL.UEM.TOTL.ZS[t-1] -0.13

ITA own equation (shrunk toward the pool, n = 27): MS.MIL.XPND.GD.ZS x SP.URB.TOTL.IN.ZS[t-1] -0.02, GOV_WGI_VA.EST x MS.MIL.XPND.GD.ZS[t-1] +0.06, (MS.MIL.XPND.GD.ZS-med)+[t-1] +0.24, NE.TRD.GNFS.ZS x i_long[t-1] +0.06, NE.GDI.TOTL.ZS x rg[t-1] -0.28, NY.GDS.TOTL.ZS x rg[t-1] -0.20, BN.CAB.XOKA.GD.ZS x GOV_WGI_VA.EST[t-1] +0.06, NY.GDS.TOTL.ZS x SP.DYN.TFRT.IN[t-1] -0.29, BN.CAB.XOKA.GD.ZS x i_long[t-1] +0.20, SE.XPD.TOTL.GD.ZS x SL.UEM.TOTL.ZS[t-1] -0.08

JPN own equation (shrunk toward the pool, n = 27): MS.MIL.XPND.GD.ZS x SP.URB.TOTL.IN.ZS[t-1] -0.05, GOV_WGI_VA.EST x MS.MIL.XPND.GD.ZS[t-1] -0.01, (MS.MIL.XPND.GD.ZS-med)+[t-1] +0.11, NE.TRD.GNFS.ZS x i_long[t-1] +0.18, NE.GDI.TOTL.ZS x rg[t-1] -0.41, NY.GDS.TOTL.ZS x rg[t-1] -0.13, BN.CAB.XOKA.GD.ZS x GOV_WGI_VA.EST[t-1] -0.03, NY.GDS.TOTL.ZS x SP.DYN.TFRT.IN[t-1] -0.05, BN.CAB.XOKA.GD.ZS x i_long[t-1] +0.23, SE.XPD.TOTL.GD.ZS x SL.UEM.TOTL.ZS[t-1] -0.09

### Target: pb

925 candidate terms generated; 882 with enough coverage; 395 country-years (1997-2023, forward-filled).

| Selection strength (threshold, stability) | Terms kept | Out-of-sample R-squared |
| --- | --- | --- |
| 0.08, 0.6 | 0 | +0.00 |
| 0.04, 0.5 | 27 | -0.45 |
| 0.02, 0.5 | 302 | -0.33 |

Detail at the middle strength (0.04, 0.5):

| Term | Selection frequency | Pooled coefficient (standardized) |
| --- | --- | --- |
| BN.CAB.XOKA.GD.ZS x d[t-1] | 0.88 | -0.172 |
| BN.CAB.XOKA.GD.ZS x SP.URB.TOTL.IN.ZS[t-1] | 0.85 | +0.048 |
| SH.XPD.CHEX.GD.ZS x rev[t-1] | 0.75 | -0.080 |
| GOV_WGI_VA.EST x SL.EMP.TOTL.SP.ZS[t-1] | 0.72 | -0.031 |
| MS.MIL.XPND.GD.ZS x rev[t-1] | 0.70 | -0.206 |
| log NY.GDS.TOTL.ZS[t-1] | 0.68 | +0.152 |
| SL.TLF.CACT.FE.ZS x SP.DYN.LE00.IN[t-1] | 0.65 | -0.116 |
| SL.TLF.CACT.FE.ZS x d[t-1] | 0.65 | +0.166 |
| SM.POP.NETM[t-2] | 0.62 | -0.134 |
| EG.IMP.CONS.ZS x MS.MIL.XPND.GD.ZS[t-1] | 0.62 | +0.044 |
| MS.MIL.XPND.GD.ZS x NY.GDS.TOTL.ZS[t-1] | 0.60 | -0.194 |
| BN.CAB.XOKA.GD.ZS^2[t-1] | 0.60 | -0.220 |
| GOV_WGI_VA.EST x SL.UEM.TOTL.ZS[t-1] | 0.60 | -0.199 |
| (BN.CAB.XOKA.GD.ZS-med)+[t-1] | 0.60 | +0.120 |
| SE.XPD.TOTL.GD.ZS[t-2] | 0.57 | -0.303 |
| GOV_WGI_RL.EST x d_world[t-1] | 0.57 | +0.155 |
| GOV_WGI_PV.EST x MS.MIL.XPND.GD.ZS[t-1] | 0.57 | -0.075 |
| NY.GDS.TOTL.ZS x SL.TLF.CACT.FE.ZS[t-1] | 0.57 | +0.048 |
| GC.TAX.TOTL.GD.ZS[t-2] | 0.57 | +0.382 |
| NY.GDS.TOTL.ZS[t-1] | 0.55 | +0.013 |
| GOV_WGI_RQ.EST x SM.POP.NETM[t-1] | 0.55 | +0.081 |
| FI.RES.TOTL.CD x SE.XPD.TOTL.GD.ZS[t-1] | 0.53 | +0.071 |
| SP.POP.GROW x rg[t-1] | 0.53 | +0.010 |
| drev[t-1] | 0.50 | +0.085 |
| GOV_WGI_CC.EST x SP.POP.DPND.OL[t-1] | 0.50 | -0.065 |
| GOV_WGI_RL.EST[t-2] | 0.50 | -0.090 |
| MS.MIL.XPND.GD.ZS x d_world[t-1] | 0.50 | +0.045 |

USA own equation (shrunk toward the pool, n = 8): BN.CAB.XOKA.GD.ZS x d[t-1] -0.20, BN.CAB.XOKA.GD.ZS x SP.URB.TOTL.IN.ZS[t-1] +0.00, SH.XPD.CHEX.GD.ZS x rev[t-1] -0.03, GOV_WGI_VA.EST x SL.EMP.TOTL.SP.ZS[t-1] -0.01, MS.MIL.XPND.GD.ZS x rev[t-1] -0.14, log NY.GDS.TOTL.ZS[t-1] +0.00, SL.TLF.CACT.FE.ZS x SP.DYN.LE00.IN[t-1] -0.16, SL.TLF.CACT.FE.ZS x d[t-1] +0.09, SM.POP.NETM[t-2] -0.20, EG.IMP.CONS.ZS x MS.MIL.XPND.GD.ZS[t-1] +0.11, MS.MIL.XPND.GD.ZS x NY.GDS.TOTL.ZS[t-1] -0.21, BN.CAB.XOKA.GD.ZS^2[t-1] -0.17, GOV_WGI_VA.EST x SL.UEM.TOTL.ZS[t-1] -0.25, (BN.CAB.XOKA.GD.ZS-med)+[t-1] +0.12, SE.XPD.TOTL.GD.ZS[t-2] -0.20, GOV_WGI_RL.EST x d_world[t-1] +0.15, GOV_WGI_PV.EST x MS.MIL.XPND.GD.ZS[t-1] -0.00, NY.GDS.TOTL.ZS x SL.TLF.CACT.FE.ZS[t-1] -0.13, GC.TAX.TOTL.GD.ZS[t-2] +0.54, NY.GDS.TOTL.ZS[t-1] -0.14, GOV_WGI_RQ.EST x SM.POP.NETM[t-1] +0.17, FI.RES.TOTL.CD x SE.XPD.TOTL.GD.ZS[t-1] +0.08, SP.POP.GROW x rg[t-1] +0.14, drev[t-1] +0.06, GOV_WGI_CC.EST x SP.POP.DPND.OL[t-1] -0.04, GOV_WGI_RL.EST[t-2] -0.01, MS.MIL.XPND.GD.ZS x d_world[t-1] -0.01

ITA own equation (shrunk toward the pool, n = 24): BN.CAB.XOKA.GD.ZS x d[t-1] -0.22, BN.CAB.XOKA.GD.ZS x SP.URB.TOTL.IN.ZS[t-1] -0.09, SH.XPD.CHEX.GD.ZS x rev[t-1] -0.21, GOV_WGI_VA.EST x SL.EMP.TOTL.SP.ZS[t-1] +0.03, MS.MIL.XPND.GD.ZS x rev[t-1] -0.15, log NY.GDS.TOTL.ZS[t-1] +0.06, SL.TLF.CACT.FE.ZS x SP.DYN.LE00.IN[t-1] -0.12, SL.TLF.CACT.FE.ZS x d[t-1] +0.22, SM.POP.NETM[t-2] -0.17, EG.IMP.CONS.ZS x MS.MIL.XPND.GD.ZS[t-1] +0.08, MS.MIL.XPND.GD.ZS x NY.GDS.TOTL.ZS[t-1] -0.09, BN.CAB.XOKA.GD.ZS^2[t-1] -0.34, GOV_WGI_VA.EST x SL.UEM.TOTL.ZS[t-1] -0.10, (BN.CAB.XOKA.GD.ZS-med)+[t-1] +0.09, SE.XPD.TOTL.GD.ZS[t-2] -0.26, GOV_WGI_RL.EST x d_world[t-1] -0.04, GOV_WGI_PV.EST x MS.MIL.XPND.GD.ZS[t-1] -0.11, NY.GDS.TOTL.ZS x SL.TLF.CACT.FE.ZS[t-1] +0.13, GC.TAX.TOTL.GD.ZS[t-2] +0.27, NY.GDS.TOTL.ZS[t-1] -0.07, GOV_WGI_RQ.EST x SM.POP.NETM[t-1] +0.06, FI.RES.TOTL.CD x SE.XPD.TOTL.GD.ZS[t-1] +0.12, SP.POP.GROW x rg[t-1] -0.06, drev[t-1] +0.02, GOV_WGI_CC.EST x SP.POP.DPND.OL[t-1] -0.08, GOV_WGI_RL.EST[t-2] +0.05, MS.MIL.XPND.GD.ZS x d_world[t-1] +0.12

JPN own equation (shrunk toward the pool, n = 24): BN.CAB.XOKA.GD.ZS x d[t-1] -0.14, BN.CAB.XOKA.GD.ZS x SP.URB.TOTL.IN.ZS[t-1] +0.08, SH.XPD.CHEX.GD.ZS x rev[t-1] -0.04, GOV_WGI_VA.EST x SL.EMP.TOTL.SP.ZS[t-1] +0.00, MS.MIL.XPND.GD.ZS x rev[t-1] -0.25, log NY.GDS.TOTL.ZS[t-1] +0.15, SL.TLF.CACT.FE.ZS x SP.DYN.LE00.IN[t-1] -0.13, SL.TLF.CACT.FE.ZS x d[t-1] +0.15, SM.POP.NETM[t-2] -0.21, EG.IMP.CONS.ZS x MS.MIL.XPND.GD.ZS[t-1] -0.02, MS.MIL.XPND.GD.ZS x NY.GDS.TOTL.ZS[t-1] -0.19, BN.CAB.XOKA.GD.ZS^2[t-1] -0.13, GOV_WGI_VA.EST x SL.UEM.TOTL.ZS[t-1] -0.26, (BN.CAB.XOKA.GD.ZS-med)+[t-1] +0.18, SE.XPD.TOTL.GD.ZS[t-2] -0.14, GOV_WGI_RL.EST x d_world[t-1] +0.18, GOV_WGI_PV.EST x MS.MIL.XPND.GD.ZS[t-1] -0.14, NY.GDS.TOTL.ZS x SL.TLF.CACT.FE.ZS[t-1] +0.00, GC.TAX.TOTL.GD.ZS[t-2] +0.38, NY.GDS.TOTL.ZS[t-1] +0.01, GOV_WGI_RQ.EST x SM.POP.NETM[t-1] +0.08, FI.RES.TOTL.CD x SE.XPD.TOTL.GD.ZS[t-1] +0.06, SP.POP.GROW x rg[t-1] +0.20, drev[t-1] +0.18, GOV_WGI_CC.EST x SP.POP.DPND.OL[t-1] -0.05, GOV_WGI_RL.EST[t-2] -0.13, MS.MIL.XPND.GD.ZS x d_world[t-1] +0.02

### Target: logrho

925 candidate terms generated; 882 with enough coverage; 395 country-years (1997-2023, forward-filled).

| Selection strength (threshold, stability) | Terms kept | Out-of-sample R-squared |
| --- | --- | --- |
| 0.08, 0.6 | 0 | +0.00 |
| 0.04, 0.5 | 14 | +0.37 |
| 0.02, 0.5 | 163 | -0.72 |

Detail at the middle strength (0.04, 0.5):

| Term | Selection frequency | Pooled coefficient (standardized) |
| --- | --- | --- |
| NE.TRD.GNFS.ZS x i_long[t-1] | 0.62 | -0.150 |
| SI.POV.GINI[t-2] | 0.62 | -0.116 |
| log NE.TRD.GNFS.ZS[t-1] | 0.60 | -0.195 |
| SE.XPD.TOTL.GD.ZS x SL.UEM.TOTL.ZS[t-1] | 0.57 | +0.154 |
| BN.CAB.XOKA.GD.ZS x GOV_WGI_VA.EST[t-1] | 0.57 | +0.063 |
| infl[t-2] | 0.55 | -0.170 |
| NE.GDI.TOTL.ZS x rg[t-1] | 0.55 | +0.321 |
| GOV_WGI_VA.EST x MS.MIL.XPND.GD.ZS[t-1] | 0.55 | -0.000 |
| MS.MIL.XPND.GD.ZS x SP.URB.TOTL.IN.ZS[t-1] | 0.55 | -0.029 |
| BN.CAB.XOKA.GD.ZS x SP.DYN.LE00.IN[t-1] | 0.53 | -0.043 |
| dSL.UEM.TOTL.ZS[t-1] | 0.53 | +0.137 |
| MS.MIL.TOTL.TF.ZS x SP.DYN.TFRT.IN[t-1] | 0.50 | +0.227 |
| BN.CAB.XOKA.GD.ZS x rg[t-1] | 0.50 | -0.014 |
| BN.CAB.XOKA.GD.ZS x i_long[t-1] | 0.50 | -0.270 |

USA own equation (shrunk toward the pool, n = 9): NE.TRD.GNFS.ZS x i_long[t-1] -0.27, SI.POV.GINI[t-2] -0.03, log NE.TRD.GNFS.ZS[t-1] -0.00, SE.XPD.TOTL.GD.ZS x SL.UEM.TOTL.ZS[t-1] +0.08, BN.CAB.XOKA.GD.ZS x GOV_WGI_VA.EST[t-1] +0.14, infl[t-2] -0.12, NE.GDI.TOTL.ZS x rg[t-1] +0.27, GOV_WGI_VA.EST x MS.MIL.XPND.GD.ZS[t-1] +0.14, MS.MIL.XPND.GD.ZS x SP.URB.TOTL.IN.ZS[t-1] -0.02, BN.CAB.XOKA.GD.ZS x SP.DYN.LE00.IN[t-1] -0.10, dSL.UEM.TOTL.ZS[t-1] +0.03, MS.MIL.TOTL.TF.ZS x SP.DYN.TFRT.IN[t-1] +0.13, BN.CAB.XOKA.GD.ZS x rg[t-1] -0.04, BN.CAB.XOKA.GD.ZS x i_long[t-1] -0.44

ITA own equation (shrunk toward the pool, n = 26): NE.TRD.GNFS.ZS x i_long[t-1] -0.10, SI.POV.GINI[t-2] -0.08, log NE.TRD.GNFS.ZS[t-1] -0.27, SE.XPD.TOTL.GD.ZS x SL.UEM.TOTL.ZS[t-1] +0.07, BN.CAB.XOKA.GD.ZS x GOV_WGI_VA.EST[t-1] -0.06, infl[t-2] -0.00, NE.GDI.TOTL.ZS x rg[t-1] +0.33, GOV_WGI_VA.EST x MS.MIL.XPND.GD.ZS[t-1] -0.15, MS.MIL.XPND.GD.ZS x SP.URB.TOTL.IN.ZS[t-1] -0.01, BN.CAB.XOKA.GD.ZS x SP.DYN.LE00.IN[t-1] -0.05, dSL.UEM.TOTL.ZS[t-1] +0.17, MS.MIL.TOTL.TF.ZS x SP.DYN.TFRT.IN[t-1] +0.12, BN.CAB.XOKA.GD.ZS x rg[t-1] +0.08, BN.CAB.XOKA.GD.ZS x i_long[t-1] -0.11

JPN own equation (shrunk toward the pool, n = 15): NE.TRD.GNFS.ZS x i_long[t-1] -0.13, SI.POV.GINI[t-2] -0.05, log NE.TRD.GNFS.ZS[t-1] -0.23, SE.XPD.TOTL.GD.ZS x SL.UEM.TOTL.ZS[t-1] +0.15, BN.CAB.XOKA.GD.ZS x GOV_WGI_VA.EST[t-1] +0.10, infl[t-2] -0.07, NE.GDI.TOTL.ZS x rg[t-1] +0.32, GOV_WGI_VA.EST x MS.MIL.XPND.GD.ZS[t-1] -0.08, MS.MIL.XPND.GD.ZS x SP.URB.TOTL.IN.ZS[t-1] -0.04, BN.CAB.XOKA.GD.ZS x SP.DYN.LE00.IN[t-1] -0.07, dSL.UEM.TOTL.ZS[t-1] -0.04, MS.MIL.TOTL.TF.ZS x SP.DYN.TFRT.IN[t-1] +0.06, BN.CAB.XOKA.GD.ZS x rg[t-1] -0.11, BN.CAB.XOKA.GD.ZS x i_long[t-1] -0.25

## 3. The global layer

Log multiplier, 10 countries (US, T2, T3), 1980-2024: the first principal component explains 58% of the variation; mean pairwise correlation 0.51. Within-country slope of log A on last year's average world debt ratio: +0.0748 (naive t = 4.2; overlapping years, so read as indicative).

## 4. Demography

Replacement fertility = (1 + sex ratio at birth) / survival to the mean childbearing age (survival STATED: 0.99 where life expectancy is 78 or more, else 0.97). Dependents per provider = everyone not employed per employed person.

| Country | TFR | Sex ratio at birth | Replacement TFR | Gap | Old-age dependency | Dependents per provider |
| --- | --- | --- | --- | --- | --- | --- |
| ESP | 1.10 | 1.065 | 2.09 | -0.99 | 0.33 | 1.22 |
| POL | 1.14 | 1.061 | 2.08 | -0.94 | 0.32 | 1.07 |
| THA | 1.20 | 1.064 | 2.13 | -0.92 | 0.23 | 0.77 |
| JPN | 1.15 | 1.051 | 2.07 | -0.92 | 0.51 | 0.82 |
| ITA | 1.18 | 1.059 | 2.08 | -0.90 | 0.40 | 1.45 |
| GRC | 1.24 | 1.064 | 2.08 | -0.84 | 0.39 | 1.41 |
| CAN | 1.25 | 1.055 | 2.08 | -0.83 | 0.31 | 0.96 |
| PRT | 1.41 | 1.057 | 2.08 | -0.67 | 0.40 | 1.10 |
| SWE | 1.43 | 1.056 | 2.08 | -0.65 | 0.34 | 1.04 |
| TUR | 1.48 | 1.050 | 2.11 | -0.63 | 0.15 | 1.55 |
| AUS | 1.48 | 1.056 | 2.08 | -0.60 | 0.28 | 0.90 |
| GBR | 1.55 | 1.055 | 2.08 | -0.52 | 0.31 | 1.06 |
| BRA | 1.61 | 1.045 | 2.11 | -0.49 | 0.17 | 1.09 |
| COL | 1.63 | 1.046 | 2.11 | -0.48 | 0.15 | 1.15 |
| USA | 1.63 | 1.049 | 2.07 | -0.44 | 0.29 | 1.04 |
| PHL | 1.89 | 1.077 | 2.14 | -0.25 | 0.09 | 1.29 |
| MEX | 1.89 | 1.039 | 2.10 | -0.21 | 0.13 | 1.20 |
| IND | 1.96 | 1.071 | 2.14 | -0.17 | 0.11 | 1.47 |
| IDN | 2.12 | 1.060 | 2.12 | -0.01 | 0.11 | 1.01 |
| ZAF | 2.21 | 1.040 | 2.10 | 0.10 | 0.10 | 2.58 |
