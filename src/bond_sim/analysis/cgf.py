"""The debt multiplier's curve: distribution-free sustainability from the empirical MGF.

Debt follows d_t = A_t d_{t-1} + B_t with A_t = (1 + r_t)/(1 + g_t) - beta. Everything
about the multiplier's risk is in K(theta) = log E[A^theta], computed here directly from
a country's own history, with no assumed distribution:

    lambda = K'(0) = E[log A]           Lyapunov exponent: typical-path stability
    kappa : K(kappa) = 0, kappa > 0     tail index: P(d > x) ~ C x^(-kappa) (Kesten 1973,
                                        Goldie 1991); E[d^p] finite iff p < kappa
    K(1) < 0  <=>  E[A] < 1              the r - g (beta = 0) or Bohn (beta > 0) test: one
                                        rung of the ladder, kappa > 1

Cumulants of log A (mean, variance, third cumulant) give the second- and third-order
approximations kappa_2 = -2 lambda / v and the root of lambda + v k/2 + s k^2/6 = 0,
which show how much of kappa the variance and the skew explain beyond the mean.

Regimes: if A's law depends on a two-state Markov chain, kappa solves
rho(M(kappa)) = 1 with M(theta)_ij = P_ij E[A^theta | s = j] (spectral radius; Saporta
2005, Roitershtein 2007 for the theory). Persistence lowers kappa at a fixed mix.

Assumption stated once: the history used is informative about the future within its
regime (stationarity). Everything else is computed from the sample. With 40-odd annual
observations kappa is noisy; ``bootstrap_kappa`` reports a moving-block interval.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np


# ── the curve ───────────────────────────────────────────────────────────────

def K(A: np.ndarray, theta) -> np.ndarray:
    """Empirical log-MGF of log A, K(theta) = log mean(A^theta), stable via log-sum-exp.
    A must be positive (the debt multiplier is; non-positive values are rejected)."""
    A = np.asarray(A, float)
    if np.any(A <= 0):
        raise ValueError("multiplier A must be positive to take logs")
    la = np.log(A)
    th = np.atleast_1d(np.asarray(theta, float))
    z = th[:, None] * la[None, :]
    m = z.max(axis=1, keepdims=True)
    out = (m[:, 0] + np.log(np.exp(z - m).mean(axis=1)))
    return out if np.ndim(theta) else float(out[0])


def lyapunov(A: np.ndarray) -> float:
    return float(np.mean(np.log(np.asarray(A, float))))


def cumulants(A: np.ndarray) -> Tuple[float, float, float]:
    """Mean, variance and third cumulant of log A."""
    la = np.log(np.asarray(A, float))
    m = la.mean()
    c = la - m
    return float(m), float((c ** 2).mean()), float((c ** 3).mean())


def tail_index(A: np.ndarray, theta_max: float = 400.0, tol: float = 1e-10) -> float:
    """Positive root of K. Returns +inf when no root exists because A never exceeds 1
    (no power tail: shocks can never push the multiplier above one), and nan when
    lambda >= 0 (the typical path explodes; there is no stationary law)."""
    A = np.asarray(A, float)
    lam = lyapunov(A)
    if lam >= 0:
        return float("nan")
    if A.max() <= 1.0:
        return float("inf")
    lo, hi = 1e-9, 1.0
    while K(A, hi) < 0:
        hi *= 2.0
        if hi > theta_max:
            return float("inf")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if K(A, mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def kappa_gaussian(A: np.ndarray) -> float:
    """Second-order (normal) approximation, -2 lambda / v."""
    m, v, _ = cumulants(A)
    return float("nan") if m >= 0 else -2.0 * m / v


def kappa_third_order(A: np.ndarray) -> float:
    """Positive root of lambda + v k / 2 + s k^2 / 6 = 0 (adds skew to the normal case)."""
    m, v, s = cumulants(A)
    if m >= 0:
        return float("nan")
    if abs(s) < 1e-14:
        return -2.0 * m / v
    a, b, c = s / 6.0, v / 2.0, m
    disc = b * b - 4 * a * c
    if disc < 0:
        return float("inf")
    roots = [(-b + sgn * np.sqrt(disc)) / (2 * a) for sgn in (1.0, -1.0)]
    pos = [r for r in roots if r > 0]
    return float(min(pos)) if pos else float("inf")


def chernoff_bound(A: np.ndarray, growth_factor: float, horizon: int) -> float:
    """Upper bound on P(prod_{t<=H} A_t >= growth_factor) from the curve alone:
    exp(-sup_theta [theta a - H K(theta)]), a = log(growth_factor). Assumes independent
    years; ``block_bootstrap_paths`` is the dependent, full-process check."""
    a = np.log(growth_factor)
    grid = np.linspace(1e-4, 60.0, 6000)
    rate = np.max(grid * a - horizon * K(A, grid))
    return float(min(1.0, np.exp(-max(rate, 0.0))))


# ── regimes ─────────────────────────────────────────────────────────────────

def markov_kappa(A: np.ndarray, states: np.ndarray, theta_max: float = 400.0) -> Tuple[float, np.ndarray]:
    """Tail index under a two-state (or k-state) Markov chain estimated from ``states``
    (integer labels, same length as A): kappa solves spectral_radius(M(kappa)) = 1 with
    M(theta)_ij = P_ij * mean(A^theta | state j). Returns (kappa, transition matrix)."""
    A = np.asarray(A, float)
    s = np.asarray(states, int)
    ks = np.unique(s)
    idx = {k: i for i, k in enumerate(ks)}
    n = len(ks)
    P = np.zeros((n, n))
    for a, b in zip(s[:-1], s[1:]):
        P[idx[a], idx[b]] += 1
    P = P / np.maximum(P.sum(axis=1, keepdims=True), 1)
    # rows with no exits (a state seen only at the end) stay put
    for i in range(n):
        if P[i].sum() == 0:
            P[i, i] = 1.0
    groups = [A[s == k] for k in ks]

    def rho(theta: float) -> float:
        m = np.array([np.mean(g ** theta) for g in groups])
        return float(np.max(np.abs(np.linalg.eigvals(P * m[None, :]))))

    if lyapunov(A) >= 0:
        return float("nan"), P
    if A.max() <= 1.0:
        return float("inf"), P
    lo, hi = 1e-9, 1.0
    while rho(hi) < 1.0:
        hi *= 2.0
        if hi > theta_max:
            return float("inf"), P
    # spectral radius is log-convex in theta and equals 1 at 0; find its positive crossing
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if rho(mid) < 1.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    return 0.5 * (lo + hi), P


# ── what decides ────────────────────────────────────────────────────────────

def sensitivities(rho_t: np.ndarray, beta: float, r: np.ndarray, g: np.ndarray, step: float = 0.01) -> Dict[str, float]:
    """Change in kappa from one-notch moves in each primitive, holding the rest of the
    sample fixed (recomputing the empirical root, not a local approximation):
        r +1pp every year, g -1pp every year, beta +0.01, volatility of log A +10%
        around its mean, the worst 10% of years removed (crash risk)."""
    base_A = rho_t - beta
    k0 = tail_index(base_A)
    out = {"kappa": k0}
    out["r +1pp"] = tail_index((1 + r + step) / (1 + g) - beta) - k0
    out["g -1pp"] = tail_index((1 + r) / (1 + g - step) - beta) - k0
    out["beta +0.01"] = tail_index(rho_t - beta - step) - k0
    la = np.log(base_A)
    out["volatility +10%"] = tail_index(np.exp(la.mean() + 1.1 * (la - la.mean()))) - k0
    cut = np.quantile(base_A, 0.9)
    out["worst 10% of years removed"] = tail_index(np.minimum(base_A, cut)) - k0
    return out


# ── uncertainty ─────────────────────────────────────────────────────────────

def block_indices(n: int, block: int, rng: np.random.Generator, length: Optional[int] = None) -> np.ndarray:
    """Moving-block bootstrap indices of the requested length (default n)."""
    length = n if length is None else length
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(length / block)))
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()
    return idx[:length]


def bootstrap_kappa(A: np.ndarray, reps: int = 1000, block: int = 5, seed: int = 0) -> Dict[str, float]:
    """Moving-block bootstrap of the tail index: median, 5th and 95th percentiles over
    resamples with a finite root, plus the shares that were explosive or root-free."""
    A = np.asarray(A, float)
    rng = np.random.default_rng(seed)
    ks = np.array([tail_index(A[block_indices(len(A), block, rng)]) for _ in range(reps)])
    finite = ks[np.isfinite(ks)]
    return {"kappa_med": float(np.median(finite)) if len(finite) else float("nan"),
            "kappa_q05": float(np.quantile(finite, 0.05)) if len(finite) else float("nan"),
            "kappa_q95": float(np.quantile(finite, 0.95)) if len(finite) else float("nan"),
            "share_explosive": float(np.mean(np.isnan(ks))),
            "share_no_tail": float(np.mean(np.isinf(ks)))}


def block_bootstrap_paths(A: np.ndarray, B: np.ndarray, d0: float, horizon: int, reps: int = 5000,
                          block: int = 5, seed: int = 0) -> np.ndarray:
    """(reps, horizon) debt paths built by resampling historical (A_t, B_t) pairs in
    blocks: the full process, both parts, their joint timing kept, no distribution."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    rng = np.random.default_rng(seed)
    out = np.empty((reps, horizon))
    for k in range(reps):
        idx = block_indices(len(A), block, rng, horizon)
        d = d0
        for t, i in enumerate(idx):
            d = A[i] * d + B[i]
            out[k, t] = d
    return out
