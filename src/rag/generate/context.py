"""Context for generation: order passages by reranker score and cut them to a budget.

The context is cut to ``max_chunks`` units and a token budget (bge tokens, ``n_tokens``), taken in
rank order.

Document info (title, file path or URL) comes from ``data/parsed/<doc_id>.json`` for the title and
source, plus ``data/sources/<id>/meta.json`` content type for official sources.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from ..manifest import ROOT
from ..retrieve.search import fts_query

COLS = ["chunk_id", "doc_id", "text", "text_hash", "page_start", "page_end", "n_tokens", "private", "parent_id"]


def bm25_rows(table, question: str, k: int = 20, where: str | None = None) -> list[dict]:
    q = table.search(fts_query(question), query_type="fts").limit(k).select(COLS)
    if where:
        q = q.where(where, prefilter=True)
    return q.to_list()


def rerank_from_cache(rows: list[dict], logits: dict[str, float]) -> tuple[list[dict], str]:
    """Reorder rows by reranker score if every row has one; else keep their order."""
    if rows and all(r["text_hash"] in logits for r in rows):
        out = sorted(rows, key=lambda r: -logits[r["text_hash"]])  # stable: ties keep BM25 order
        for r in out:
            r["rr_logit"] = logits[r["text_hash"]]
        return out, "bm25-rr(cached)"
    return rows, f"bm25(no cache: {sum(r['text_hash'] in logits for r in rows)}/{len(rows)} cached)"


def budget_cut(rows: list[dict], max_chunks: int, max_tokens: int) -> list[dict]:
    out, used = [], 0
    for r in rows:
        n = int(r.get("n_tokens") or 0)
        if out and (len(out) >= max_chunks or used + n > max_tokens):
            break
        out.append(r)
        used += n
    return out


@dataclass
class DocInfo:
    doc_id: str
    title: str
    path: str | None  # local file (corpus PDF, or the downloaded copy of an official source)
    url: str | None  # public URL of an official source
    private: bool

    def link(self, page: int | None = None) -> str:
        """Clickable target: the local PDF at the page (browsers honour #page=N),
        else the public URL, else the bare doc id."""
        if self.path:
            uri = Path(self.path).as_uri() if Path(self.path).is_absolute() else quote(self.path)
            return f"{uri}#page={page}" if (page and self.path.lower().endswith(".pdf")) else uri
        return self.url or self.doc_id


class DocIndex:
    def __init__(self, root: Path = ROOT):
        self.root = root
        self._cache: dict[str, DocInfo] = {}

    def get(self, doc_id: str) -> DocInfo:
        if doc_id not in self._cache:
            p = self.root / "data" / "parsed" / f"{doc_id}.json"
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                src, meta = d.get("source") or "", d.get("meta") or {}
                url = src if src.startswith(("http://", "https://")) else None
                path = meta.get("local_file") or (None if url else src or None)
                info = DocInfo(doc_id, d.get("title") or doc_id, path, url, bool(d.get("private")))
            else:
                info = DocInfo(doc_id, doc_id, None, None, False)
            self._cache[doc_id] = info
        return self._cache[doc_id]
