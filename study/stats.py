"""The statistics of the study: exact intervals, McNemar, a sign-flip test per clause."""

from __future__ import annotations

from itertools import product
from math import comb

import numpy as np

SEED = 20261229
DRAWS = 100_000
EXACT_GROUPS = 20


def interval(k: int, n: int) -> tuple[float, float]:
    """Exact Clopper-Pearson 95% interval of k out of n, in percent."""
    def cdf(x: int, p: float) -> float:
        return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(x + 1))

    def solve(f) -> float:  # f falls as p grows
        a, b = 0.0, 1.0
        for _ in range(60):
            c = (a + b) / 2
            a, b = (c, b) if f(c) > 0 else (a, c)
        return round(100 * a, 1)

    low = 0.0 if k == 0 else solve(lambda p: cdf(k - 1, p) - 0.975)
    high = 100.0 if k == n else solve(lambda p: cdf(k, p) - 0.025)
    return low, high


def mcnemar_one_sided(gains: int, losses: int) -> float:
    n = gains + losses
    return sum(comb(n, k) for k in range(gains, n + 1)) / 2**n


def mcnemar_two_sided(gains: int, losses: int) -> float:
    return min(1.0, 2 * mcnemar_one_sided(max(gains, losses), min(gains, losses)))


def sign_flip_one_sided(group_sums: list[int]) -> float:
    """Chance of a sum at least this large if the sign of each clause's difference were random."""
    values = np.array([v for v in group_sums if v], dtype=np.int64)
    observed = int(values.sum()) if len(values) else 0
    if len(values) <= EXACT_GROUPS:
        sums = [sum(s * v for s, v in zip(signs, values)) for signs in product((-1, 1), repeat=len(values))]
        return sum(s >= observed for s in sums) / len(sums)
    rng = np.random.default_rng(SEED)
    signs = rng.integers(0, 2, size=(DRAWS, len(values)), dtype=np.int8) * 2 - 1
    hits = int(np.count_nonzero(signs @ values >= observed))
    return (hits + 1) / (DRAWS + 1)


def compare(rows: list[dict], method: str, base: str) -> dict:
    """Paired comparison of ``found_<method>`` against ``found_<base>`` over the same questions."""
    gains = losses = 0
    groups: dict[str, int] = {}
    for r in rows:
        a, b = int(r[f"found_{method}"]), int(r[f"found_{base}"])
        gains += a > b
        losses += b > a
        groups[r["clause"]] = groups.get(r["clause"], 0) + a - b
    n = len(rows)
    if gains + losses:
        low, high = interval(gains, gains + losses)
        bounds = tuple(round((2 * x / 100 - 1) * (gains + losses) / n * 100, 1) for x in (low, high))
    else:
        bounds = (0.0, 0.0)
    up = sum(v > 0 for v in groups.values())
    down = sum(v < 0 for v in groups.values())
    return {"gains": gains, "losses": losses, "difference": round(100 * (gains - losses) / n, 1),
            "difference_interval": bounds, "clauses": (up, down, len(groups) - up - down),
            "mcnemar_p": mcnemar_one_sided(gains, losses),
            "sign_flip_p": sign_flip_one_sided(list(groups.values()))}
