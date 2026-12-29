"""Retrievers over the LanceDB tables: dense, BM25, hybrid (RRF) and parent expansion.

Every retriever returns a ranked list of ``Hit`` and takes an optional LanceDB SQL ``where``
predicate (see ``catalog.Catalog.where``), applied with ``prefilter=True`` so filtered-out rows
never take a slot in the top k.

RRF: score(d) = sum over retrievers r of 1 / (k + rank_r(d)), rank 1-based, k = 60 (Cormack et al.
2009; the usual default). k damps the head of each list: with k = 60 rank 1 is worth 1/61 and
rank 10 is worth 1/70, so a chunk ranked well by *both* retrievers beats one ranked first by only
one. Chunks missing from a list contribute nothing from it. Ties break on the best single-list
rank, then chunk_id, so the order is deterministic.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace

import numpy as np

RRF_K = 60
COLS = ["chunk_id", "doc_id", "text", "text_hash", "parent_id", "private"]
_FTS_SAFE = re.compile(r"[^\w\s]+")


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    text: str
    text_hash: str
    score: float
    parent_id: str | None = None
    private: bool = False
    ranks: dict = field(default_factory=dict)  # retriever -> rank, for diagnostics


def _hits(rows: list[dict], score_key: str, name: str, transform=lambda s: s) -> list[Hit]:
    out = []
    for r, row in enumerate(rows, 1):
        out.append(Hit(row["chunk_id"], row["doc_id"], row["text"], row["text_hash"], float(transform(row[score_key])),
                       row.get("parent_id"), bool(row.get("private")), {name: r}))
    return out


def dense(table, qvec: np.ndarray, k: int = 100, where: str | None = None) -> list[Hit]:
    q = table.search(np.asarray(qvec, dtype=np.float32), vector_column_name="vector").distance_type("cosine")
    q = q.limit(k).select(COLS)
    if where:
        q = q.where(where, prefilter=True)
    return _hits(q.to_list(), "_distance", "dense", lambda d: 1.0 - d)


def fts_query(text: str) -> str:
    """Strip punctuation the FTS query parser could read as syntax; the index tokenizer splits on
    punctuation anyway, so no searchable term is lost."""
    return " ".join(_FTS_SAFE.sub(" ", text).split())


def bm25(table, query: str, k: int = 100, where: str | None = None) -> list[Hit]:
    q = table.search(fts_query(query), query_type="fts").limit(k).select(COLS)
    if where:
        q = q.where(where, prefilter=True)
    return _hits(q.to_list(), "_score", "bm25")


def rrf(lists: dict[str, list[Hit]], k: int = RRF_K, limit: int = 100) -> list[Hit]:
    """Reciprocal rank fusion of ranked lists keyed by retriever name."""
    acc: dict[str, Hit] = {}
    score: dict[str, float] = {}
    for name, hits in lists.items():
        for r, h in enumerate(hits, 1):
            score[h.chunk_id] = score.get(h.chunk_id, 0.0) + 1.0 / (k + r)
            if h.chunk_id not in acc:
                acc[h.chunk_id] = replace(h, ranks={})
            acc[h.chunk_id].ranks[name] = r
    order = sorted(acc, key=lambda c: (-score[c], min(acc[c].ranks.values()), c))
    return [replace(acc[c], score=score[c]) for c in order[:limit]]


def expand_parents(hits: list[Hit], parents: dict[str, dict]) -> list[Hit]:
    """Map child hits to their parents, keep each parent at its best child's rank."""
    out, seen = [], set()
    for h in hits:
        pid = h.parent_id
        if not pid or pid in seen:
            continue
        seen.add(pid)
        p = parents[pid]
        out.append(Hit(pid, p["doc_id"], p["text"], p["text_hash"], h.score, None, bool(p.get("private")),
                       dict(h.ranks, child=h.chunk_id)))
    return out


class Timer:
    def __init__(self):
        self.t: dict[str, float] = {}

    def run(self, name: str, fn, *a, **kw):
        t0 = time.perf_counter()
        r = fn(*a, **kw)
        self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0
        return r
