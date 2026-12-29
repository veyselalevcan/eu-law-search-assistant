import math

import pytest

from rag.index import EmbeddingCache, Store, index_variant
from rag.retrieve import (Catalog, DocMeta, Filter, Hit, bm25, dense, expand_parents, is_relevant, mrr_at, ndcg_at,
                          quote_cover, recall_at, rrf)
from rag.retrieve.metrics import bootstrap_ci, percentile
from test_index import FakeEmbedder, chunk


def h(cid, doc="d"):
    return Hit(cid, doc, "", "", 0.0)


# --- RRF -------------------------------------------------------------------------------------
def test_rrf_toy_example():
    a = [h("x"), h("y"), h("z")]
    b = [h("y"), h("w"), h("x")]
    out = rrf({"dense": a, "bm25": b}, k=60)
    s = {o.chunk_id: o.score for o in out}
    assert s["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert s["x"] == pytest.approx(1 / 61 + 1 / 63)
    assert s["w"] == pytest.approx(1 / 62)
    assert s["z"] == pytest.approx(1 / 63)
    assert [o.chunk_id for o in out] == ["y", "x", "w", "z"]
    assert out[0].ranks == {"dense": 2, "bm25": 1}


def test_rrf_tie_breaks_on_best_single_rank_then_id():
    out = rrf({"a": [h("p"), h("q")], "b": [h("q"), h("p")]}, k=60)
    assert [o.chunk_id for o in out] == ["p", "q"]  # equal scores, equal best rank -> id order
    out = rrf({"a": [h("m")], "b": [h("z"), h("n")]}, k=1)  # m: 1/2, z: 1/2, n: 1/3
    assert [o.chunk_id for o in out] == ["m", "z", "n"]


def test_parent_expansion_dedupes_and_keeps_best_rank():
    kids = [Hit("c1", "d", "", "", 0.9, "p1"), Hit("c2", "d", "", "", 0.8, "p2"), Hit("c3", "d", "", "", 0.7, "p1")]
    parents = {"p1": {"doc_id": "d", "text": "P1", "text_hash": "h1"}, "p2": {"doc_id": "d", "text": "P2", "text_hash": "h2"}}
    out = expand_parents(kids, parents)
    assert [o.chunk_id for o in out] == ["p1", "p2"] and out[0].text == "P1" and out[0].ranks["child"] == "c1"


# --- relevance rule --------------------------------------------------------------------------
QUOTE = "Member States shall ensure that essential entities notify the CSIRT without undue delay of any significant incident"


def test_relevance_exact_normalised_substring():
    text = "Article 23.\n  MEMBER STATES shall   ensure that essential entities notify the CSIRT without undue delay " \
           "of any significant incident.\nMore text."
    assert quote_cover(QUOTE, text) == 1.0
    assert is_relevant("eu-nis2", text, {"doc_id": "eu-nis2", "quote": QUOTE})
    assert not is_relevant("other-doc", text, {"doc_id": "eu-nis2", "quote": QUOTE})  # wrong doc never counts


def test_relevance_split_quote_60_percent_rule():
    toks = QUOTE.split()  # 17 tokens
    head = " ".join(toks[:12])  # 12/17 = 71% -> relevant
    tail = " ".join(toks[12:])  # 5/17 = 29% -> not relevant
    gold = {"doc_id": "d", "quote": QUOTE}
    assert quote_cover(QUOTE, "previous chunk text " + head) == pytest.approx(12 / 17)
    assert is_relevant("d", "previous chunk text " + head, gold)
    assert not is_relevant("d", tail + " next chunk text", gold)
    # about half on each side (9/17 and 8/17): neither chunk counts (documented limit)
    assert not is_relevant("d", " ".join(toks[:9]), gold)


def test_relevance_ignores_scattered_common_words():
    gold = {"doc_id": "d", "quote": "the risk of the system and the impact of the attack on the operator"}
    noise = "the cat and the dog of the house on the hill and the impact the risk of rain the system of the attack"
    assert quote_cover(gold["quote"], noise) < 0.6 and not is_relevant("d", noise, gold)


# --- metrics on hand-checked cases -----------------------------------------------------------
def test_metrics_hand_checked():
    # 2 gold quotes; rank 2 covers quote 0, rank 3 covers quote 0 again, rank 4 covers quote 1
    cov = [set(), {0}, {0}, {1}] + [set()] * 6
    assert recall_at(cov, 2, 2) == 0.5 and recall_at(cov, 2, 3) == 0.5 and recall_at(cov, 2, 5) == 1.0
    assert mrr_at(cov) == 0.5
    dcg = 1 / math.log2(3) + 1 / math.log2(5)  # rank 3 is a duplicate, gains nothing
    idcg = 1 + 1 / math.log2(3)
    assert ndcg_at(cov, 2) == pytest.approx(dcg / idcg)
    assert ndcg_at([{0, 1}] + [set()] * 9, 2) == pytest.approx(1 / idcg)  # one chunk covering both quotes
    assert ndcg_at([{0}], 1) == 1.0 and mrr_at([set()] * 10 + [{0}]) == 0.0  # rank 11 is outside @10
    with pytest.raises(ValueError):
        recall_at(cov, 0, 10)


def test_bootstrap_and_percentile():
    lo, hi = bootstrap_ci([1.0] * 50)
    assert lo == hi == 1.0
    lo, hi = bootstrap_ci([0.0, 1.0] * 50, n=500)
    assert 0.35 < lo < 0.5 < hi < 0.65
    assert percentile([1, 2, 3, 4], 50) == 2.5 and percentile([5], 95) == 5


# --- filters ---------------------------------------------------------------------------------
@pytest.fixture
def cat():
    docs = [DocMeta("src-eu-nis2", "src-eu-nis2", "law", "EU", "2022-12-14", False),
            DocMeta("src-pt-dl", "src-pt-dl", "law", "PT", "2025-12-04", False),
            DocMeta("src-mitre-T1", "src-mitre", "framework", "intl", "2026-11-18", False),
            DocMeta("src-mitre-T2", "src-mitre", "framework", "intl", "2026-11-18", False),
            DocMeta("paper-a", "paper", "paper", "none", "2025-03-01", True),
            DocMeta("paper-b", "paper", "paper", "none", "2026-01-01", False)]
    return Catalog({d.doc_id: d for d in docs})


def test_catalog_filters(cat):
    assert cat.allowed(Filter(source_type=frozenset({"law"}))) == {"src-eu-nis2", "src-pt-dl"}
    assert cat.allowed(Filter(jurisdiction=frozenset({"PT"}))) == {"src-pt-dl"}
    assert cat.allowed(Filter(date_from="2025-01-01", date_to="2025-12-31")) == {"src-pt-dl", "paper-a"}
    assert cat.allowed(Filter(source_type=frozenset({"paper"}), public_only=True)) == {"paper-b"}
    assert cat.where(None) is None and cat.where(Filter()) is None
    assert cat.where(Filter(public_only=True)) == "private = false"
    w = cat.where(Filter(source_type=frozenset({"framework"})))
    assert w == "(doc_id LIKE 'src-mitre-%')"  # whole multi-doc group -> one prefix
    assert cat.where(Filter(jurisdiction=frozenset({"XX"}))) == "false"


def test_filters_applied_in_lancedb(tmp_path, cat):
    corpus = [chunk("src-eu-nis2", 0, "incident notification within 24 hours to the CSIRT"),
              chunk("src-pt-dl", 0, "notificação de incidente significativo incident within 24 hours"),
              chunk("src-mitre-T1", 0, "adversaries may modify parameters incident"),
              chunk("src-mitre-T2", 0, "denial of service incident flood"),
              chunk("paper-a", 0, "incident detection with federated learning", private=True),
              chunk("paper-b", 0, "incident response in ports and maritime systems")]
    store, emb = Store(tmp_path / "ix", "fake"), FakeEmbedder()
    index_variant(corpus, "B", emb, store, EmbeddingCache(tmp_path / "c.sqlite"), log=lambda *_: None)
    t = store.open("B")
    q = emb.embed_queries(["incident"])[0]
    # private filter: no private chunk ever comes back, from either retriever
    w = cat.where(Filter(public_only=True))
    for hits in (bm25(t, "incident", 10, w), dense(t, q, 10, w)):
        assert hits and all(not x.private for x in hits) and "paper-a" not in {x.doc_id for x in hits}
    # source-type filter + private filter combined
    w = cat.where(Filter(source_type=frozenset({"paper"}), public_only=True))
    assert {x.doc_id for x in bm25(t, "incident", 10, w)} == {"paper-b"}
    assert {x.doc_id for x in dense(t, q, 10, w)} == {"paper-b"}
    # law filter: only the two laws, ranks still well formed
    w = cat.where(Filter(source_type=frozenset({"law"})))
    got = dense(t, q, 10, w)
    assert {x.doc_id for x in got} == {"src-eu-nis2", "src-pt-dl"} and [x.ranks["dense"] for x in got] == [1, 2]
    # jurisdiction filter through the FTS path, and the punctuation in the query is harmless
    w = cat.where(Filter(jurisdiction=frozenset({"PT"})))
    assert {x.doc_id for x in bm25(t, "incident (within) 24 hours?", 10, w)} == {"src-pt-dl"}
