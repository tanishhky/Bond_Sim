"""The borrowing game between sovereigns (decision 0009): why the world over-borrows.

N governments draw on one pool of world savings. Government i borrows b_i (share of
world GDP), values it at a_i b_i - (c/2) b_i^2 (diminishing returns to what borrowing
buys; a_i is higher for a reserve issuer whose debt is wanted for its safety), and pays
the world rate on it. The world rate rises with total borrowing B = sum_j b_j:

    r(B) = r0 + gamma * B

Each government takes the others' borrowing as given (Nash). Its first-order condition
counts the rate rise only on its own debt:

    a_i - c b_i - r0 - gamma B - gamma b_i = 0

A planner who maximizes the sum counts the rate rise on everyone's debt:

    a_i - c b_i - r0 - gamma B - gamma B = 0

With identical players this gives closed forms and the over-borrowing ratio

    b_Nash / b_planner = (c + 2 gamma N) / (c + gamma (N + 1))  ->  2 as N grows

so in a world of many small borrowers sharing one savings pool, borrowing approaches
twice the cooperative level. The externality is the reason a single country's debt
capacity cannot be judged in isolation: the rate it faces depends on everyone's choices.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def nash(a: Sequence[float], r0: float, c: float, gamma: float) -> np.ndarray:
    """Nash borrowing for heterogeneous a_i (closed form of the linear system)."""
    a = np.asarray(a, float)
    N = len(a)
    B = np.sum(a - r0) / (c + gamma * (N + 1))
    return (a - r0 - gamma * B) / (c + gamma)


def planner(a: Sequence[float], r0: float, c: float, gamma: float) -> np.ndarray:
    a = np.asarray(a, float)
    N = len(a)
    B = np.sum(a - r0) / (c + 2 * gamma * N)
    return (a - r0 - 2 * gamma * B) / c


def overborrowing_ratio(c: float, gamma: float, N: int) -> float:
    return (c + 2 * gamma * N) / (c + gamma * (N + 1))


def world_rate(b: Sequence[float], r0: float, gamma: float) -> float:
    return r0 + gamma * float(np.sum(b))


def best_response_check(a: Sequence[float], r0: float, c: float, gamma: float) -> float:
    """Largest gain any player could get by deviating from the Nash profile (should be ~0)."""
    a = np.asarray(a, float)
    b = nash(a, r0, c, gamma)
    worst = 0.0
    for i in range(len(a)):
        others = b.sum() - b[i]
        payoff = lambda x: a[i] * x - 0.5 * c * x * x - (r0 + gamma * (others + x)) * x
        grid = np.linspace(b[i] - 1, b[i] + 1, 2001)
        worst = max(worst, max(payoff(x) for x in grid) - payoff(b[i]))
    return float(worst)
