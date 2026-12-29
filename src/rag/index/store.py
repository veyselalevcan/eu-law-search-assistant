"""LanceDB store: one table per chunk variant, vectors + all chunk metadata + a BM25 full-text
index on ``text`` in the same table.

Layout: ``<root>/<embedder>/<variant>.lance`` (LanceDB directory = <root>/<embedder>, table = variant).

Incremental indexing is keyed on doc_id + doc_hash. doc_hash is the sha256 over the doc's chunk
records with the text replaced by its text_hash (so it changes when any chunk text, boundary or
metadata such as ``private`` changes). A changed doc has all its rows replaced; a removed doc has
its rows deleted. Vectors come from the (embedder, text_hash) cache first, so a metadata-only
change rewrites rows without a single model call.
"""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa

from .cache import EmbeddingCache
from .embedders import Embedder

META_FIELDS = ["chunk_id", "doc_id", "page_start", "page_end", "section_path", "text_hash", "n_tokens",
               "private", "variant", "char_start", "char_end", "parent_id", "extra"]
FTS_OPTS = dict(base_tokenizer="simple", language="English", stem=True, remove_stop_words=True,
                ascii_folding=True, lower_case=True)  # LanceDB native BM25 (no tantivy)


def schema(dim: int) -> pa.Schema:
    return pa.schema([
        pa.field("chunk_id", pa.string()),
        pa.field("doc_id", pa.string()),
        pa.field("doc_hash", pa.string()),
        pa.field("page_start", pa.int32()),
        pa.field("page_end", pa.int32()),
        pa.field("section_path", pa.list_(pa.string())),
        pa.field("text", pa.string()),
        pa.field("text_hash", pa.string()),
        pa.field("n_tokens", pa.int32()),
        pa.field("private", pa.bool_()),
        pa.field("variant", pa.string()),
        pa.field("char_start", pa.int32()),
        pa.field("char_end", pa.int32()),
        pa.field("parent_id", pa.string()),
        pa.field("extra", pa.string()),  # JSON
        pa.field("vector", pa.list_(pa.float32(), dim)),
    ])


def doc_hash(chunks: list[dict]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(json.dumps({k: c.get(k) for k in META_FIELDS}, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def group_by_doc(chunks: list[dict]) -> "OrderedDict[str, list[dict]]":
    by: OrderedDict[str, list[dict]] = OrderedDict()
    for c in chunks:
        by.setdefault(c["doc_id"], []).append(c)
    return by


@dataclass
class IndexStats:
    embedder: str
    variant: str
    docs: int = 0
    chunks: int = 0
    docs_new: int = 0
    docs_changed: int = 0
    docs_removed: int = 0
    docs_unchanged: int = 0
    rows_written: int = 0
    rows_deleted: int = 0
    cache_hits: int = 0
    embed_calls: int = 0  # texts sent through the model in this run
    truncated: int = 0
    embed_s: float = 0.0
    total_s: float = 0.0
    fts_s: float = 0.0
    re_embedded_docs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class Store:
    def __init__(self, root: Path, embedder_name: str):
        self.dir = Path(root) / embedder_name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(self.dir))

    def tables(self) -> list[str]:
        r = self.db.list_tables()
        return list(getattr(r, "tables", r))

    def has(self, variant: str) -> bool:
        return variant in self.tables()

    def open(self, variant: str):
        return self.db.open_table(variant)

    def doc_hashes(self, variant: str) -> dict[str, str]:
        if not self.has(variant):
            return {}
        t = self.open(variant).to_arrow().select(["doc_id", "doc_hash"])
        return dict(zip(t.column("doc_id").to_pylist(), t.column("doc_hash").to_pylist()))

    def size_bytes(self, variant: str) -> int:
        p = self.dir / f"{variant}.lance"
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _rows(chunks: list[dict], dh: str, vecs: list[np.ndarray], dim: int) -> pa.Table:
    cols: dict[str, list] = {f.name: [] for f in schema(dim)}
    for c, v in zip(chunks, vecs):
        for k in ("chunk_id", "doc_id", "page_start", "page_end", "text", "text_hash", "n_tokens", "private",
                  "variant", "char_start", "char_end"):
            cols[k].append(c.get(k))
        cols["section_path"].append(list(c.get("section_path") or []))
        cols["parent_id"].append(c.get("parent_id"))
        cols["extra"].append(json.dumps(c.get("extra") or {}, ensure_ascii=False))
        cols["doc_hash"].append(dh)
        cols["vector"].append(np.asarray(v, dtype=np.float32))
    arrays = []
    for f in schema(dim):
        if f.name == "vector":
            flat = pa.array(np.concatenate(cols["vector"]) if cols["vector"] else np.zeros(0, np.float32))
            arrays.append(pa.FixedSizeListArray.from_arrays(flat, dim))
        else:
            arrays.append(pa.array(cols[f.name], type=f.type))
    return pa.Table.from_arrays(arrays, schema=schema(dim))


def _in_list(ids: list[str]) -> str:
    return ", ".join("'" + i.replace("'", "''") + "'" for i in ids)


def index_variant(chunks: list[dict], variant: str, embedder: Embedder, store: Store, cache: EmbeddingCache,
                  embed_step: int = 256, log=print, compact: bool = True) -> IndexStats:
    """Bring table ``variant`` in line with ``chunks``: embed only what the cache lacks, replace rows
    of new/changed docs, delete rows of removed docs, rebuild the FTS index if anything changed."""
    t0 = time.perf_counter()
    st = IndexStats(embedder.name, variant)
    calls0, trunc0 = embedder.calls, getattr(embedder, "truncated", 0)
    by = group_by_doc(chunks)
    st.docs, st.chunks = len(by), len(chunks)
    want = {d: doc_hash(cs) for d, cs in by.items()}
    have = store.doc_hashes(variant)
    todo = [d for d in by if have.get(d) != want[d]]
    removed = [d for d in have if d not in by]
    st.docs_new = sum(d not in have for d in todo)
    st.docs_changed = len(todo) - st.docs_new
    st.docs_removed = len(removed)
    st.docs_unchanged = len(by) - len(todo)

    # vectors: cache first, then embed the misses (progress saved to the cache as we go)
    need = [c for d in todo for c in by[d]]
    hashes = [c["text_hash"] for c in need]
    vec = cache.get(embedder.name, hashes)
    st.cache_hits = len(vec)
    miss: OrderedDict[str, str] = OrderedDict()
    for c in need:
        if c["text_hash"] not in vec:
            miss.setdefault(c["text_hash"], c["text"])
    miss_docs = {c["doc_id"] for c in need if c["text_hash"] in miss}
    st.re_embedded_docs = sorted(miss_docs)
    if miss:
        log(f"[{embedder.name}/{variant}] embedding {len(miss)} texts from {len(miss_docs)} docs "
            f"({st.cache_hits} cache hits)")
    items = list(miss.items())
    te = time.perf_counter()
    for k in range(0, len(items), embed_step):
        part = items[k : k + embed_step]
        E = embedder.embed_passages([t for _, t in part])
        cache.put(embedder.name, [h for h, _ in part], E)
        for (h, _), v in zip(part, E):
            vec[h] = v
        done = k + len(part)
        el = time.perf_counter() - te
        log(f"  {done}/{len(items)} embedded, {el:.0f}s, {done / max(el, 1e-9):.1f} chunks/s, "
            f"eta {(len(items) - done) * el / done:.0f}s")
    st.embed_s = round(time.perf_counter() - te, 1)

    # rows
    exists = store.has(variant)
    stale = [d for d in todo if d in have] + removed
    if exists and stale:
        tbl = store.open(variant)
        before = tbl.count_rows()
        for k in range(0, len(stale), 200):
            tbl.delete(f"doc_id IN ({_in_list(stale[k : k + 200])})")
        st.rows_deleted = before - tbl.count_rows()
    if todo:
        batches = [_rows(by[d], want[d], [vec[c["text_hash"]] for c in by[d]], embedder.dim) for d in todo]
        data = pa.concat_tables(batches)
        if exists:
            store.open(variant).add(data)
        else:
            store.db.create_table(variant, data=data, schema=schema(embedder.dim))
        st.rows_written = data.num_rows
    elif not exists:
        store.db.create_table(variant, schema=schema(embedder.dim))

    if todo or stale or not exists:
        tf = time.perf_counter()
        tbl = store.open(variant)
        with warnings.catch_warnings():  # create_index(config=FTS) misroutes the column in 0.42
            warnings.simplefilter("ignore")
            tbl.create_fts_index("text", use_tantivy=False, replace=True, **FTS_OPTS)
        if compact:
            with warnings.catch_warnings():  # single writer: dropping old versions is safe here
                warnings.simplefilter("ignore", UserWarning)
                tbl.optimize(cleanup_older_than=timedelta(seconds=0), delete_unverified=True)
        st.fts_s = round(time.perf_counter() - tf, 1)

    st.embed_calls = embedder.calls - calls0
    st.truncated = getattr(embedder, "truncated", 0) - trunc0
    st.total_s = round(time.perf_counter() - t0, 1)
    return st


# --- retrieval helpers (smoke tests only; rag.retrieve does the real retrieval) ---------------------
def dense_search(store: Store, variant: str, qvec: np.ndarray, k: int = 10, where: str | None = None) -> list[dict]:
    q = store.open(variant).search(np.asarray(qvec, dtype=np.float32), vector_column_name="vector")
    q = q.distance_type("cosine").limit(k).select(["chunk_id", "doc_id", "private", "page_start"])
    if where:
        q = q.where(where, prefilter=True)
    return q.to_list()


def bm25_search(store: Store, variant: str, query: str, k: int = 10, where: str | None = None) -> list[dict]:
    q = store.open(variant).search(query, query_type="fts").limit(k).select(["chunk_id", "doc_id", "private", "page_start"])
    if where:
        q = q.where(where, prefilter=True)
    return q.to_list()
