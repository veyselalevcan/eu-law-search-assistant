import json

import pytest

import rag.api as api
import rag.cli as cli
from rag.build import doc_id_for

PAGE = "<html><head><title>{t}</title></head><body><article><h1>{t}</h1><p>{p}</p></article></body></html>"
PUMP = "The pump controller must be restarted every ninety days by the plant operator. " * 4
VALVE = "The relief valve opens at twelve bar and is inspected once per year by the safety team. " * 4


@pytest.fixture
def docs(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ROOT", tmp_path / "home")
    d = tmp_path / "docs"
    d.mkdir()
    (d / "pump.html").write_text(PAGE.format(t="Pump manual", p=PUMP), encoding="utf-8")
    (d / "valve.html").write_text(PAGE.format(t="Valve manual", p=VALVE), encoding="utf-8")
    return d


class FakeReranker:
    name = "bge-reranker-base"
    calls = 0

    def score(self, query, passages):
        FakeReranker.calls += 1
        return [1.0 if "valve" in p.lower() else -1.0 for p in passages]


def index(docs, *extra):
    return cli.main(["index", "--docs", str(docs), "-c", "plant", *extra])


def test_index_search_and_incremental_update(docs, capsys):
    assert index(docs) == 0
    hits = api.retrieve("pump controller restart", k=3, mode="fast", collection="plant")
    assert hits[0]["title"] == "Pump manual" and hits[0]["rank"] == 1 and hits[0]["private"] is True
    assert hits[0]["link"].endswith("pump.html")
    capsys.readouterr()
    (docs / "valve.html").unlink()
    assert index(docs) == 0
    assert "1 removed, 1 unchanged" in capsys.readouterr().out
    assert api.retrieve("relief valve", mode="fast", collection="plant") == []


def test_rerank_scores_new_questions_and_caches_them(docs, monkeypatch):
    index(docs)
    monkeypatch.setattr(api, "_reranker", lambda: FakeReranker())
    FakeReranker.calls = 0
    for _ in range(2):
        hits = api.retrieve("which team or operator, pump or valve", collection="plant")
        assert [h["title"] for h in hits] == ["Valve manual", "Pump manual"]
    assert FakeReranker.calls == 1


def test_public_only_keeps_private_text_out_of_the_prompt(docs):
    class Client:
        prompt = ""

        def run(self, prompt):
            Client.prompt = prompt
            return type("R", (), {"text": "x", "seconds": 0, "cached": False, "key": "k", "meta": {}})()

    index(docs)
    api.ask("pump controller", mode="fast", collection="plant", client=Client())
    assert "ninety days" in Client.prompt
    api.ask("pump controller", mode="fast", collection="plant", public_only=True, client=Client())
    assert "ninety days" not in Client.prompt
    index(docs, "--public")  # the flag change alone must update the index
    assert api.retrieve("pump", mode="fast", collection="plant", public_only=True)


def test_eval_command(docs, tmp_path, capsys):
    index(docs)
    from pathlib import Path

    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({"question": "When is the pump controller restarted?", "sources": [
        {"doc_id": doc_id_for(Path("pump.html")), "quote": "restarted every ninety days"}]}) + "\n"
        + json.dumps({"question": "unanswerable", "sources": []}), encoding="utf-8")
    assert cli.main(["eval", "--fast", "-c", "plant", "--questions", str(q)]) == 0
    assert "1 questions: recall@10 1.000" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["search", "--fast", "-c", "missing", "x"], ["search", "--fast", "-c", "../up", "x"],
                                  ["index", "-c", "plant"]])
def test_errors_are_one_line(docs, capsys, argv):
    assert cli.main(argv) == 1
    assert capsys.readouterr().err.startswith("rag: ")
