import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from rag.chunk.base import sha256
from rag.index import EmbeddingCache, Store, bm25_search, dense_search, index_variant
from rag.manifest import Manifest

ROOT = Path(__file__).resolve().parents[1]


class FakeEmbedder:
    """Deterministic bag-of-words vectors; counts model calls like the real embedder."""

    name, dim = "fake", 64

    def __init__(self):
        self.calls = 0
        self.truncated = 0

    def _vec(self, t: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in t.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        return v / max(np.linalg.norm(v), 1e-9)

    def embed_passages(self, texts):
        self.calls += len(texts)
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    embed_queries = embed_passages


def chunk(doc, i, text, private=False):
    return {"chunk_id": f"{doc}::B::{i:05d}", "doc_id": doc, "page_start": 1, "page_end": 1, "section_path": ["S"],
            "text": text, "text_hash": sha256(text), "n_tokens": len(text.split()), "private": private,
            "variant": "B", "char_start": 0, "char_end": len(text)}


@pytest.fixture
def corpus():
    return [chunk("law-a", 0, "Article 21 cybersecurity risk management measures for essential entities"),
            chunk("law-a", 1, "Member States shall ensure incident reporting within 24 hours"),
            chunk("paper-b", 0, "federated learning anomaly detection industrial control systems", private=True),
            chunk("paper-b", 1, "generative adversarial network augmentation for imbalanced data", private=True),
            chunk("web-c", 0, "prompt injection manipulates large language model behaviour")]


@pytest.fixture
def env(tmp_path):
    return Store(tmp_path / "index", "fake"), EmbeddingCache(tmp_path / "cache.sqlite"), FakeEmbedder()


def test_cache_hit_means_zero_model_calls(corpus, env):
    store, cache, emb = env
    s1 = index_variant(corpus, "B", emb, store, cache, log=lambda *_: None)
    assert s1.embed_calls == 5 and s1.docs_new == 3
    s2 = index_variant(corpus, "B", emb, store, cache, log=lambda *_: None)
    assert s2.embed_calls == 0 and s2.docs_unchanged == 3 and s2.rows_written == 0
    # a fresh table for another variant with the same texts is served from the cache
    s3 = index_variant(corpus, "B2", emb, store, cache, log=lambda *_: None)
    assert s3.embed_calls == 0 and s3.cache_hits == 5 and store.open("B2").count_rows() == 5


def test_identical_text_embedded_once(env):
    store, cache, emb = env
    dup = [chunk("d1", 0, "same text"), chunk("d2", 0, "same text"), chunk("d2", 1, "other")]
    s = index_variant(dup, "B", emb, store, cache, log=lambda *_: None)
    assert s.embed_calls == 2 and store.open("B").count_rows() == 3


def test_incremental_reembeds_only_changed_doc(corpus, env):
    store, cache, emb = env
    index_variant(corpus, "B", emb, store, cache, log=lambda *_: None)
    changed = [dict(c) for c in corpus]
    changed[1] = chunk("law-a", 1, "Member States shall ensure incident reporting within 72 hours")
    s = index_variant(changed, "B", emb, store, cache, log=lambda *_: None)
    assert s.embed_calls == 1 and s.re_embedded_docs == ["law-a"]
    assert s.docs_changed == 1 and s.docs_unchanged == 2 and s.rows_deleted == 2 and s.rows_written == 2
    rows = store.open("B").to_arrow().to_pylist()
    assert len(rows) == 5 and any("72 hours" in r["text"] for r in rows) and not any("24 hours" in r["text"] for r in rows)


def test_removed_doc_is_deleted(corpus, env):
    store, cache, emb = env
    index_variant(corpus, "B", emb, store, cache, log=lambda *_: None)
    s = index_variant([c for c in corpus if c["doc_id"] != "paper-b"], "B", emb, store, cache, log=lambda *_: None)
    assert s.docs_removed == 1 and s.rows_deleted == 2 and s.embed_calls == 0
    assert set(store.open("B").to_arrow().column("doc_id").to_pylist()) == {"law-a", "web-c"}


def test_fts_and_dense_return_expected_doc(corpus, env):
    store, cache, emb = env
    index_variant(corpus, "B", emb, store, cache, log=lambda *_: None)
    hits = bm25_search(store, "B", "incident reporting hours", k=3)
    assert hits and hits[0]["chunk_id"] == "law-a::B::00001"
    q = emb.embed_queries(["prompt injection language model"])[0]
    assert dense_search(store, "B", q, k=1)[0]["doc_id"] == "web-c"
    # private filter works on both retrievers
    assert all(not h["private"] for h in bm25_search(store, "B", "anomaly detection", k=5, where="private = false"))


def test_private_flag_carried_and_metadata_change_needs_no_embedding(corpus, env):
    store, cache, emb = env
    index_variant(corpus, "B", emb, store, cache, log=lambda *_: None)
    rows = {r["chunk_id"]: r for r in store.open("B").to_arrow().to_pylist()}
    assert rows["paper-b::B::00000"]["private"] is True and rows["law-a::B::00000"]["private"] is False
    assert rows["law-a::B::00000"]["section_path"] == ["S"] and rows["law-a::B::00000"]["page_start"] == 1
    flipped = [dict(c, private=False) if c["doc_id"] == "paper-b" else c for c in corpus]
    s = index_variant(flipped, "B", emb, store, cache, log=lambda *_: None)
    assert s.docs_changed == 1 and s.embed_calls == 0
    assert not any(store.open("B").to_arrow().column("private").to_pylist())


# --- private flag single source of truth ---------------------------------------------
def test_manifest_is_the_only_source_of_private(tmp_path):
    (tmp_path / "data" / "sources" / "eu-x").mkdir(parents=True)
    (tmp_path / "data" / "sources" / "eu-x" / "meta.json").write_text(json.dumps({"id": "eu-x"}))
    (tmp_path / "data" / "sources" / "own-src").mkdir(parents=True)
    (tmp_path / "data" / "sources" / "own-src" / "meta.json").write_text(json.dumps({"id": "own-src", "private": True}))
    (tmp_path / "corpus.yaml").write_text(yaml.safe_dump({"documents": [
        {"doc_id": "p-0001", "status": "active", "private": False},
        {"doc_id": "p-0002", "status": "active", "private": True}]}))
    m = Manifest.load(tmp_path)
    assert m.private("p-0001") is False and m.private("p-0002") is True
    assert m.private("src-eu-x") is False and m.private("src-own-src-page_1") is True
    assert m.private("src-eu-x-sub", {"source_id": "own-src"}) is True  # parsed meta names the source
    with pytest.raises(KeyError):
        m.private("p-9999")


def test_chunk_files_follow_manifest_not_parsed_json():
    files = [ROOT / "data" / "chunks" / f"{v}.jsonl" for v in ("A", "B", "C", "C_parents", "D")]
    files = [f for f in files if f.exists()]
    if not files:
        pytest.skip("chunk outputs not built")
    m = Manifest.load(ROOT)
    for f in files:
        seen = {}
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            seen.setdefault(r["doc_id"], r["private"])
        bad = [d for d, p in seen.items() if p != m.private(d)]
        assert not bad, f"{f.name}: private differs from manifest for {bad[:5]}"
