import json

import numpy as np
import pytest

from rag.index.store import FTS_OPTS
from rag.retrieve.language import expand, language, load_synonyms
from rag.retrieve.methods import Searcher, fuse
from rag.retrieve.rewrite import parse_reply, prompt_text, rewrite_question
from rag.retrieve.search import Hit

PASSAGES = [
    ("src-eu-x::C::1", "src-eu-x", "The controller shall notify the personal data breach to the supervisory authority."),
    ("src-eu-x::C::2", "src-eu-x", "Manufacturers shall handle vulnerabilities during the support period."),
    ("src-pt-dl-125-2025::C::1", "src-pt-dl-125-2025", "As entidades essenciais notificam os incidentes significativos."),
]


class FakeEmbedder:
    def _vec(self, text):
        v = np.array([len(text), text.count("a"), text.count("e"), 1.0], dtype=np.float32)
        return v / np.linalg.norm(v)

    def embed_passages(self, texts):
        return np.stack([self._vec(t) for t in texts])

    embed_queries = embed_passages


@pytest.fixture()
def searcher(tmp_path):
    import lancedb

    rows = [{"chunk_id": c, "doc_id": d, "text": t, "text_hash": c, "page_start": 1, "page_end": 1,
             "n_tokens": 20, "private": False, "parent_id": ""} for c, d, t in PASSAGES]
    table = lancedb.connect(str(tmp_path / "db")).create_table("t", data=rows)
    table.create_fts_index("text", use_tantivy=False, **FTS_OPTS)
    s = Searcher(table, tmp_path / "data")
    s.__dict__["_embedder"] = FakeEmbedder()
    return s


def test_language_and_synonyms():
    syn = load_synonyms()
    assert language("What must a manufacturer do for a product?") == "en"
    assert language("Quais são as obrigações de uma entidade?") == "pt"
    assert "personal data" in expand("Who can see my data?", syn)
    assert expand("zzz", syn) == "zzz"


def test_parse_reply_accepts_one_plain_line_only():
    assert parse_reply('"personal data breach; supervisory authority"') == "personal data breach; supervisory authority"
    for bad in ("", "a\nb", "- item", "{}", "**bold**", "x" * 401):
        assert parse_reply(bad) is None


def test_prompt_holds_the_question():
    assert prompt_text("Is this it?").endswith("Question: Is this it?")


@pytest.mark.parametrize("stdout, reply, want", [
    ("", "incident notification", "incident notification"),
    ("", "two\nlines", "the question"),
    (json.dumps({"step_update": {"step_type": "tool_call"}}), "incident notification", "the question"),
])
def test_rewrite_falls_back_to_the_question(tmp_path, stdout, reply, want):
    class Client:
        cache_dir = tmp_path

        def run(self, prompt):
            (tmp_path / "k.json").write_text(json.dumps({"stdout": stdout}), encoding="utf-8")
            return type("R", (), {"key": "k", "text": reply})()

    assert rewrite_question("the question", Client()) == want


def test_fuse_uses_both_texts():
    def hit(i):
        return Hit(i, "d", i, i, 0.0)

    out = fuse({"keyword": [hit("a"), hit("b")]}, {"keyword": [hit("b"), hit("c")]})
    assert out[0].chunk_id == "b" and {h.chunk_id for h in out} == {"a", "b", "c"}


def test_every_method_returns_passages(searcher):
    question = "What must the controller do after a personal data breach?"
    for method in ("plain", "free", "rewrite", "rewrite-free"):
        rows = searcher.candidates(method, question, "notify the supervisory authority")
        assert rows[0]["chunk_id"] == "src-eu-x::C::1", method
    with pytest.raises(ValueError):
        searcher.candidates("other", question)


def test_free_method_adds_portuguese_list(searcher):
    question = "Que entidades notificam um incidente?"
    lists = searcher.lists("free", question, "pt")
    assert [h.doc_id for h in lists["portuguese"]] == ["src-pt-dl-125-2025"]
    assert searcher.candidates("free", question)[0]["doc_id"] == "src-pt-dl-125-2025"
