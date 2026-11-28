"""Demography from first principles (decision 0009): who provides, who depends, and why.

Only women give birth, so a population replaces itself when each woman is replaced by
one daughter who survives to the age of childbearing. With S boys born per girl, a
share 1/(1+S) of births are girls, and if l_m is the chance a girl survives to the mean
childbearing age:

    NRR = TFR * l_m / (1 + S)          net reproduction rate (daughters per woman)
    TFR* = (1 + S) / l_m               replacement fertility

At S = 1.05 and l_m = 0.98, TFR* = 2.09; a sex ratio of 1.15 lifts it to 2.19, which is
how a skewed sex ratio lowers future births per person at a fixed fertility rate.

Population by age evolves by a Leslie matrix (female-dominant): the first row holds
age-specific daughters per woman, the subdiagonal holds survival. Its dominant
(Perron) eigenvalue is the long-run growth factor, its eigenvector the stable age
structure, and from that structure comes the support ratio: workers per dependent.
Growth of the working-age population feeds g in the debt multiplier; the dependent
share feeds pension, health and education outlays in B.

The inverse problem a planner asks, "what fertility keeps the support ratio above S*",
is solved by ``tfr_for_support_ratio`` (bisection on a scaled fertility schedule).
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


def replacement_tfr(sex_ratio: float, survival_to_mean_age: float) -> float:
    return (1.0 + sex_ratio) / survival_to_mean_age


def net_reproduction_rate(tfr: float, sex_ratio: float, survival_to_mean_age: float) -> float:
    return tfr * survival_to_mean_age / (1.0 + sex_ratio)


def leslie(fertility: Sequence[float], survival: Sequence[float], sex_ratio: float) -> np.ndarray:
    """Leslie matrix for n age groups. ``fertility[a]``: births per woman in group a per
    period; ``survival[a]``: probability of surviving from group a to a+1 (length n-1).
    Only the daughter share of births, 1/(1+S), enters the first row."""
    f = np.asarray(fertility, float)
    s = np.asarray(survival, float)
    n = len(f)
    assert len(s) == n - 1, "survival needs one entry fewer than fertility"
    L = np.zeros((n, n))
    L[0, :] = f / (1.0 + sex_ratio)
    L[np.arange(1, n), np.arange(n - 1)] = s
    return L


def perron(L: np.ndarray) -> Tuple[float, np.ndarray]:
    """Dominant eigenvalue (long-run growth factor per period) and the stable age
    structure (shares summing to one)."""
    w, v = np.linalg.eig(L)
    k = int(np.argmax(w.real))
    vec = np.abs(v[:, k].real)
    return float(w[k].real), vec / vec.sum()


def support_ratio(age_structure: np.ndarray, working: Sequence[int]) -> float:
    """Workers per dependent: working-age share over everyone else."""
    a = np.asarray(age_structure, float)
    w = a[list(working)].sum()
    return float(w / (a.sum() - w))


def tfr_for_support_ratio(target: float, fertility_shape: Sequence[float], survival: Sequence[float],
                          sex_ratio: float, working: Sequence[int], period_years: float = 5.0,
                          lo: float = 0.3, hi: float = 6.0) -> Optional[float]:
    """Total fertility (per woman, over her life) whose stable age structure gives the
    target support ratio. ``fertility_shape`` is the age pattern (any scale); it is
    rescaled so the per-period rates sum to TFR / period_years * period_years = TFR.
    Returns None when no TFR in [lo, hi] reaches the target."""
    shape = np.asarray(fertility_shape, float)
    shape = shape / shape.sum()

    def ratio(tfr: float) -> float:
        _, a = perron(leslie(shape * tfr, survival, sex_ratio))
        return support_ratio(a, working)

    r_lo, r_hi = ratio(lo), ratio(hi)
    # more births mean more children now: the support ratio is not monotone in TFR in
    # general; search the bracket and report None if the target is outside it
    grid = np.linspace(lo, hi, 400)
    vals = np.array([ratio(x) for x in grid])
    hit = np.nonzero(np.diff(np.sign(vals - target)))[0]
    if not len(hit):
        return None
    i = hit[0]
    a, b = grid[i], grid[i + 1]
    for _ in range(60):
        m = 0.5 * (a + b)
        if np.sign(ratio(m) - target) == np.sign(ratio(a) - target):
            a = m
        else:
            b = m
    return 0.5 * (a + b)
