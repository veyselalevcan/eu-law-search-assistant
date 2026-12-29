"""Public Python API: ``retrieve(query, k)`` and ``ask(question)``.

    from rag import retrieve
    hits = retrieve("Within how many hours must an early warning be sent under NIS2?", k=5)

A *collection* is one index. ``default`` is the public corpus listed in ``sources.yaml``; any other name
is a folder of documents indexed with ``rag index --docs FOLDER --collection NAME``.

Modes: ``rerank`` (20 candidates, then the cross-encoder; seconds per query on a CPU) and ``fast``
(candidates only). Reranker scores are cached, so a repeated query is fast.

``method`` picks the 20 candidates (see ``rag.retrieve.methods``): ``plain`` (keyword search, the
default), ``free`` (synonyms, Portuguese stemming and a small embedding model, all local) or
``rewrite`` / ``rewrite-free``, which send the question to a language model for one rewrite.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from .generate.agy import AgyClient
from .generate.context import DocIndex, bm25_rows, budget_cut, rerank_from_cache
from .generate.pipeline import answer
from .generate.prompt import PROMPTS
from .index import Store
from .manifest import ROOT
from .retrieve.methods import METHODS, NEEDS_REWRITE, Searcher
from .retrieve.rerank import OnnxReranker, ScoreCache
from .retrieve.rewrite import rewrite_question

VARIANT = "C"
HEAD = 20
MODES = ("rerank", "fast")
PUBLIC_ONLY = "private = false"


class NoIndexError(RuntimeError):
    pass


def home(collection: str = "default") -> Path:
    """Directory whose ``data/`` holds the parsed documents and the index of a collection."""
    if collection == "default":
        return ROOT
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", collection):
        raise ValueError(f"collection name {collection!r}: use letters, digits, '-' and '_'")
    return ROOT / "data" / "collections" / collection


def open_table(collection: str = "default"):
    index = home(collection) / "data" / "index"
    for name in ("keyword", "bge-small"):  # same rows; the second also holds embeddings
        if (index / name / f"{VARIANT}.lance").exists():
            return Store(index, name).open(VARIANT)
    raise NoIndexError(f"collection {collection!r} has no index yet: run `rag index` first")


@lru_cache(maxsize=1)
def _reranker() -> OnnxReranker:
    return OnnxReranker()


def _rank(question: str, rows: list[dict], base: Path) -> list[dict]:
    """Order rows by reranker score: cached scores first, then the model."""
    hashes = [r["text_hash"] for r in rows]
    items = [(r["text_hash"], r["text"]) for r in rows]
    cache = ScoreCache(base / "data" / "cache" / "rerank.sqlite")
    try:
        logits = dict(zip(hashes, cache.rerank(_reranker(), question, items, "live", question)))
    finally:
        cache.close()
    return rerank_from_cache(rows, logits)[0]


def _ranked(question: str, head: int, mode: str, collection: str, public_only: bool, method: str = "plain",
            client: AgyClient | None = None) -> tuple[list[dict], DocIndex]:
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}: use one of {MODES}")
    if not re.search(r"\w", question):
        raise ValueError("the question is empty")
    if method not in METHODS:
        raise ValueError(f"method {method!r}: use one of {METHODS}")
    base = home(collection)
    where = PUBLIC_ONLY if public_only else None
    if method == "plain":
        rows = bm25_rows(open_table(collection), question, head, where)
    else:
        rewrite = None
        if method in NEEDS_REWRITE:
            rewrite = rewrite_question(question, client or default_client(collection))
        rows = Searcher(open_table(collection), base / "data", where).candidates(method, question, rewrite)
    if rows and mode == "rerank":
        rows = _rank(question, rows, base)
    docs = DocIndex(base)
    for r in rows:
        r["title"] = docs.get(r["doc_id"]).title
    return rows, docs


def default_client(collection: str = "default") -> AgyClient:
    gen = home(collection) / "data" / "gen"
    return AgyClient(gen / "cache", gen / "agy_cwd")


def retrieve(query: str, k: int = 10, mode: str = "rerank", collection: str = "default",
             public_only: bool = False, method: str = "plain", client: AgyClient | None = None) -> list[dict]:
    """The ``k`` best chunks for ``query``, best first. Methods other than ``plain`` give at most 20.

    Each hit has: rank, score (reranker logit, or BM25 in fast mode), chunk_id, doc_id, title, text,
    page_start, page_end, parent_id, private, link.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    rows, docs = _ranked(query, max(HEAD, k), mode, collection, public_only, method, client)
    keep = ("chunk_id", "doc_id", "title", "text", "page_start", "page_end", "parent_id", "private")
    return [{"rank": i, "score": float(r.get("rr_logit", r.get("_score", 0.0))), **{c: r[c] for c in keep},
             "link": docs.get(r["doc_id"]).link(r["page_start"])} for i, r in enumerate(rows[:k], 1)]


def ask(question: str, mode: str = "rerank", collection: str = "default", public_only: bool = False,
        max_chunks: int = 10, max_tokens: int = 2500, client: AgyClient | None = None,
        method: str = "plain") -> dict:
    """Answer ``question`` from the collection with citations (see ``rag.generate.pipeline.answer``).

    The selected chunks are sent to the Antigravity CLI, a cloud model. ``public_only`` keeps chunks
    of documents marked private out of the search and so out of the prompt.
    """
    client = client or default_client(collection)
    rows, docs = _ranked(question, HEAD, mode, collection, public_only, method, client)
    return answer(question, budget_cut(rows, max_chunks, max_tokens), client, docs, instructions=PROMPTS["v2"])
