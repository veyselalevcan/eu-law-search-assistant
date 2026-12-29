"""Four ways to pick the 20 passages that the reranker then orders.

plain          keyword search (BM25) on the question
free           keyword search with a hand-made synonym list, Portuguese stemming for Portuguese
               questions and a small multilingual embedding model; the ranked lists are fused
rewrite        keyword search on the question and on one language-model rewrite of it, fused
rewrite-free   the free method run on both the question and the rewrite, all lists fused

Lists are fused with reciprocal rank fusion. The reranker always scores the original question.
"""

from __future__ import annotations

import sys
from functools import cached_property
from pathlib import Path

import numpy as np

from ..generate.context import COLS, bm25_rows
from ..index import EmbeddingCache, get_embedder
from ..index.store import FTS_OPTS
from .language import expand, language, load_synonyms
from .search import Hit, fts_query, rrf

METHODS = ("plain", "free", "rewrite", "rewrite-free")
NEEDS_REWRITE = ("rewrite", "rewrite-free")
TOP = 20
DEPTH = 100
# Documents that get the Portuguese keyword list; if a collection holds none of them, all do.
PT_DOCS = ("src-pt-dl-125-2025", "src-pt-reg-756-2026")
DENSE_MODEL = "me5-small"


def fuse(original: dict[str, list[Hit]], rewritten: dict[str, list[Hit]], keep: int = TOP) -> list[Hit]:
    """Fuse the lists for the question with the same lists for the rewrite."""
    lists = dict(original) | {f"rw_{name}": hits for name, hits in rewritten.items()}
    return rrf(lists)[:keep]


class Searcher:
    """Candidate search over one keyword table. Heavy parts are built only when a method needs them."""

    def __init__(self, table, data_dir: Path, where: str | None = None):
        self.table, self.data_dir, self.where = table, Path(data_dir), where

    @cached_property
    def rows(self) -> dict[str, dict]:
        q = self.table.search()
        if self.where:
            q = q.where(self.where)
        got = q.limit(1_000_000).select(COLS).to_list()
        return {r["chunk_id"]: r for r in sorted(got, key=lambda r: r["chunk_id"])}

    @cached_property
    def synonyms(self) -> dict:
        return load_synonyms()

    @cached_property
    def pt_table(self):
        """Keyword table with Portuguese stemming and stop words, rebuilt when the passages change."""
        import lancedb

        rows = [r for r in self.rows.values() if r["doc_id"] in PT_DOCS] or list(self.rows.values())
        want = [{c: r[c] for c in ("chunk_id", "doc_id", "text", "text_hash")} for r in rows]
        db = lancedb.connect(str(self.data_dir / "index" / "pt"))
        listed = db.list_tables()
        if "pt" in getattr(listed, "tables", listed):
            old = db.open_table("pt")
            have = old.search().limit(1_000_000).select(["chunk_id", "text_hash"]).to_list()
            if {(r["chunk_id"], r["text_hash"]) for r in have} == {(r["chunk_id"], r["text_hash"]) for r in want} \
                    and old.list_indices():
                return old
        table = db.create_table("pt", data=want, mode="overwrite")
        table.create_fts_index("text", use_tantivy=False, replace=True, **{**FTS_OPTS, "language": "Portuguese"})
        return table

    @cached_property
    def _embedder(self):
        return get_embedder(DENSE_MODEL, threads=2)

    @cached_property
    def _vectors(self) -> np.ndarray:
        """One vector per passage, from the cache; missing ones are computed once (slow on a CPU)."""
        rows = list(self.rows.values())
        (self.data_dir / "index").mkdir(parents=True, exist_ok=True)
        cache = EmbeddingCache(self.data_dir / "index" / "me5_vectors.sqlite")
        try:
            vec = cache.get(DENSE_MODEL, [r["text_hash"] for r in rows])
            todo = list({r["text_hash"]: r["text"] for r in rows if r["text_hash"] not in vec}.items())
            for k in range(0, len(todo), 128):
                part = todo[k:k + 128]
                out = self._embedder.embed_passages([t for _, t in part])
                cache.put(DENSE_MODEL, [h for h, _ in part], out)
                vec.update(zip([h for h, _ in part], out))
                print(f"embedding passages for the free method: {k + len(part)}/{len(todo)}", file=sys.stderr)
        finally:
            cache.close()
        return np.stack([vec[r["text_hash"]] for r in rows])

    def _hits(self, rows: list[dict]) -> list[Hit]:
        return [Hit(r["chunk_id"], r["doc_id"], r["text"], r["text_hash"], 0.0) for r in rows]

    def _keyword(self, query: str, k: int) -> list[Hit]:
        return self._hits(bm25_rows(self.table, query, k, self.where))

    def _dense(self, question: str) -> list[Hit]:
        sims = self._vectors @ self._embedder.embed_queries([question])[0]
        top = np.argsort(-sims, kind="stable")[:DEPTH]
        rows = list(self.rows.values())
        return self._hits([rows[i] for i in top])

    def lists(self, base: str, query: str, lang: str) -> dict[str, list[Hit]]:
        """The ranked lists of ``base`` ("plain" or "free") for one query text."""
        if base == "plain":
            return {"keyword": self._keyword(query, DEPTH)}
        expanded = expand(query, self.synonyms, lang)
        out = {"keyword": self._keyword(expanded, DEPTH)}
        if lang == "pt":
            pt = self.pt_table.search(fts_query(expanded), query_type="fts").limit(DEPTH)
            out["portuguese"] = self._hits(pt.select(["chunk_id", "doc_id", "text", "text_hash"]).to_list())
        out["dense"] = self._dense(query)
        return out

    def candidates(self, method: str, question: str, rewrite: str | None = None) -> list[dict]:
        """At most 20 passages for ``question``, in fused order, before reranking."""
        if method not in METHODS:
            raise ValueError(f"method {method!r}: use one of {METHODS}")
        lang = language(question)
        if method == "plain":
            return bm25_rows(self.table, question, TOP, self.where)
        base = "free" if method in ("free", "rewrite-free") else "plain"
        lists = self.lists(base, question, lang)
        if method in NEEDS_REWRITE:
            hits = fuse(lists, self.lists(base, rewrite or question, lang))
        else:
            hits = rrf(lists)[:TOP]
        return [dict(self.rows[h.chunk_id]) for h in hits]
