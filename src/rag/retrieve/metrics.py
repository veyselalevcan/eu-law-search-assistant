"""Ranking metrics over gold quotes.

Input per question: ``cov`` = list over ranked results (rank 1 first) of the set of gold-quote
indices each result covers, and ``n_gold`` = number of gold quotes.

* Recall@k: fraction of gold quotes covered by at least one of the top k results.
* MRR@10: 1 / rank of the first result that covers any gold quote (0 if none in the top 10).
* nDCG@10: binary gain with *novelty*: a result gains 1 only if it covers a gold quote not covered
  by an earlier result, so duplicate hits on the same quote do not inflate DCG. Ideal DCG puts
  min(n_gold, 10) gains at ranks 1..; the value is therefore in [0, 1].
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def recall_at(cov: Sequence[set[int]], n_gold: int, k: int) -> float:
    if n_gold == 0:
        raise ValueError("recall undefined without gold")
    got: set[int] = set()
    for c in cov[:k]:
        got |= set(c)
    return len(got) / n_gold


def mrr_at(cov: Sequence[set[int]], k: int = 10) -> float:
    for r, c in enumerate(cov[:k], 1):
        if c:
            return 1.0 / r
    return 0.0


def ndcg_at(cov: Sequence[set[int]], n_gold: int, k: int = 10) -> float:
    seen: set[int] = set()
    dcg = 0.0
    for r, c in enumerate(cov[:k], 1):
        new = set(c) - seen
        if new:
            dcg += 1.0 / math.log2(r + 1)
            seen |= new
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(n_gold, k) + 1))
    return dcg / idcg if idcg else 0.0


def first_rank(cov: Sequence[set[int]], gi: int) -> int | None:
    for r, c in enumerate(cov, 1):
        if gi in c:
            return r
    return None


def bootstrap_ci(values: Sequence[float], n: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI of the mean, resampling questions with replacement."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    m = len(values)
    means = sorted(sum(values[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    lo = means[int(n * alpha / 2)]
    hi = means[min(n - 1, int(n * (1 - alpha / 2)) - 1)]
    return (lo, hi)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 1000, seed: int = 0) -> tuple[float, float, float, float]:
    """Mean difference a-b with 95% CI and the share of resamples where a <= b."""
    assert len(a) == len(b)
    d = [x - y for x, y in zip(a, b)]
    lo, hi = bootstrap_ci(d, n, seed)
    rng = random.Random(seed + 1)
    m = len(d)
    le = sum(sum(d[rng.randrange(m)] for _ in range(m)) <= 0 for _ in range(n)) / n
    return (sum(d) / m, lo, hi, le)


def percentile(xs: Sequence[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = (len(s) - 1) * p / 100
    lo, hi = math.floor(i), math.ceil(i)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)
