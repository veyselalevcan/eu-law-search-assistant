import json
import subprocess

import pytest

from rag.generate import (AgyClient, AgyError, QuotaError, build_prompt, check_answer, cited_labels, is_refusal,
                          label_sources, parse_output, split_sentences, to_markdown)
from rag.generate.citations import apply_judge, build_judge_prompt, lexical_support
from rag.generate.context import DocInfo, budget_cut, rerank_from_cache

ROWS = [
    {"chunk_id": "doc-a::C::00001", "doc_id": "doc-a", "title": "Paper A", "page_start": 4, "page_end": 4,
     "text": "The XAI Safety Gate blocks autonomous execution when the explanation confidence is below 0.7."},
    {"chunk_id": "doc-b::C::00009", "doc_id": "doc-b", "title": "NIS2 Directive", "page_start": 12, "page_end": 13,
     "text": "Essential entities face fines of a maximum of at least EUR 10 000 000 or 2 % of turnover."},
]


def sources():
    return label_sources(ROWS)


# --- prompt -----------------------------------------------------------------------------------
def test_prompt_labels_sources_and_keeps_rules():
    p = build_prompt("When does the gate block execution?", sources())
    assert "[S1] (document: Paper A, page 4)" in p
    assert "[S2] (document: NIS2 Directive, pages 12-13)" in p
    assert "not found in the documents" in p
    assert "QUESTION: When does the gate block execution?" in p
    assert p.index("SOURCES:") > p.index("QUESTION:")
    assert "doc-a::C::00001" not in p  # chunk ids are mapped to labels, not shown


def test_prompt_without_sources():
    assert "(no sources)" in build_prompt("q?", [])


# --- citation parsing ---------------------------------------------------------------------
def test_cited_labels_variants():
    assert cited_labels("A [S1] and B [S2][s3] and [S4, S5] and [S6; 7].") == ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
    assert cited_labels("Reference [12] is not a source label.") == []


def test_split_sentences_keeps_trailing_citation_and_abbreviations():
    a = "The gate blocks execution, e.g. below 0.7 confidence. [S1] Fines reach EUR 10 000 000 [S2]. See Art. 34 [S2]."
    out = split_sentences(a)
    assert len(out) == 3
    assert out[0].endswith("[S1].")
    assert "e.g." in out[0]
    assert out[2].startswith("See Art. 34")


def test_refusal_detection():
    assert is_refusal("not found in the documents")
    assert is_refusal("Not found in the documents.")
    assert not is_refusal("The answer is not found in the documents for X, but Y [S1].")


# --- checker ------------------------------------------------------------------------------
def test_check_valid_supported_sentence():
    c = check_answer("The XAI Safety Gate blocks autonomous execution when explanation confidence is below 0.7 [S1].",
                     sources())
    s = c.sentences[0]
    assert s.chunk_ids == ["doc-a::C::00001"] and not s.invalid
    assert s.lex_ok and s.lex_cov >= 0.9 and s.missing_numbers == []


def test_check_flags_invalid_uncited_and_wrong_number():
    ans = ("The gate blocks execution below 0.9 confidence [S1]. Fines reach EUR 10 000 000 [S9]. "
           "This is an uncited claim about turbines.")
    c = check_answer(ans, sources())
    s0, s1, s2 = c.sentences
    assert s0.missing_numbers == ["0.9"] and s0.lex_ok is False
    assert s1.invalid == ["S9"] and s1.lex_ok is False
    assert s2.labels == [] and s2.claim
    summ = c.summary()
    assert summ["uncited_claims"] == 1 and summ["invalid_citations"] == 1 and summ["lex_ok"] == 0


def test_gap_sentence_needs_no_citation():
    c = check_answer("Fines reach at least EUR 10 000 000 [S2]. The documents do not state the fine for SMEs.", sources())
    assert c.sentences[1].gap
    assert c.summary()["uncited_claims"] == 0


def test_refusal_check_has_no_claims():
    c = check_answer("not found in the documents", sources())
    assert c.refused and c.summary()["n_claims"] == 0


def test_lexical_support_numbers_with_separators():
    cov, miss = lexical_support("Fines of EUR 10,000,000 [S2].", "fines of EUR 10,000,000 or 2 %")
    assert miss == [] and cov == 1.0


def test_document_title_counts_for_lexical_support():
    c = check_answer("The NIS2 Directive sets fines of at least EUR 10 000 000 [S2].", sources())
    assert c.sentences[0].missing_numbers == [] and c.sentences[0].lex_ok


# --- judge ---------------------------------------------------------------------------------
def test_judge_prompt_and_apply():
    c = check_answer("The gate blocks execution below 0.7 [S1]. The documents do not state more. Fines exist [S2].",
                     sources())
    prompt, idx = build_judge_prompt(c, sources())
    assert idx == [0, 2]
    assert "CLAIM 1:" in prompt and "CLAIM 2:" in prompt and "CLAIM 3" not in prompt
    assert "(document: " in prompt  # judge sees the same source headers as the answer step
    n = apply_judge(c, idx, {"verdicts": [{"claim": 1, "label": "supported"}, {"claim": 2, "label": "Partial", "reason": "no page"},
                                          {"claim": 7, "label": "supported"}]})
    assert n == 2
    assert c.sentences[0].judge == "supported" and c.sentences[2].judge == "partial"
    assert c.sentences[1].judge is None and c.sentences[2].judge_reason == "no page"


# --- agy client ------------------------------------------------------------------------------
class FakeRun:
    def __init__(self, stdout="", returncode=0, stderr=""):
        self.stdout, self.returncode, self.stderr = stdout, returncode, stderr
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, self.returncode, self.stdout, self.stderr)


def envelope(response, **extra):
    return json.dumps({"conversation_id": "x", "status": "SUCCESS", "response": response, "num_turns": 1,
                       "usage": {"input_tokens": 10}, **extra})


def test_agy_cache_hit_makes_no_second_call(tmp_path):
    run = FakeRun(envelope("Answer [S1]."))
    c = AgyClient(tmp_path / "cache", tmp_path / "cwd", runner=run)
    r1 = c.run("prompt")
    r2 = c.run("prompt")
    assert r1.text == "Answer [S1]." and not r1.cached
    assert r2.cached and r2.text == r1.text
    assert len(run.calls) == 1 and c.calls == 1
    c.run("other prompt")
    assert len(run.calls) == 2  # different key


def test_agy_command_is_locked_down(tmp_path):
    run = FakeRun(envelope("ok"))
    c = AgyClient(tmp_path / "cache", tmp_path / "cwd", model="m1", runner=run)
    c.run("hello", schema={"type": "object"})
    cmd, kw = run.calls[0]
    assert "--dangerously-skip-permissions" not in cmd
    assert "--sandbox" in cmd and cmd[cmd.index("--model") + 1] == "m1"
    assert kw["cwd"] == str(tmp_path / "cwd")
    assert "--json-schema" in cmd
    # prompt goes over stdin, never on the command line
    assert "hello" not in " ".join(cmd) and cmd[-1] == "-p="
    assert json.loads(kw["input"]) == {"event": "user", "message": {"content": "hello"}}


def test_parse_stream_json_result_event():
    from rag.generate.agy import parse_output
    out = "\n".join([json.dumps({"event": "init", "init": {"cwd": "x"}}),
                     json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "Hi [S1].",
                                                              "usage": {"input_tokens": 3}}})])
    text, _, meta = parse_output(out)
    assert text == "Hi [S1]." and meta["status"] == "SUCCESS"


def test_agy_refuses_non_empty_cwd(tmp_path):
    (tmp_path / "cwd").mkdir()
    (tmp_path / "cwd" / "secret.txt").write_text("x")
    c = AgyClient(tmp_path / "cache", tmp_path / "cwd", runner=FakeRun(envelope("ok")))
    with pytest.raises(AgyError):
        c.run("p")


def test_agy_quota_error_is_raised_and_not_cached(tmp_path):
    run = FakeRun("", returncode=1, stderr="Error: RESOURCE_EXHAUSTED: quota exceeded")
    c = AgyClient(tmp_path / "cache", tmp_path / "cwd", runner=run)
    with pytest.raises(QuotaError):
        c.run("p")
    assert not list((tmp_path / "cache").iterdir())


def test_agy_call_budget(tmp_path):
    c = AgyClient(tmp_path / "cache", tmp_path / "cwd", runner=FakeRun(envelope("ok")), max_calls=1)
    c.run("a")
    with pytest.raises(AgyError):
        c.run("b")


def test_parse_output_structured_and_wrapped():
    out = json.dumps({"status": "SUCCESS", "response": "x", "structured_output": {"answer": "{\"answer\": \"Paris\"}"}})
    text, data, meta = parse_output(out)
    assert data == {"answer": "Paris"} and meta["status"] == "SUCCESS"
    text, data, _ = parse_output(envelope('Here: ```json\n{"verdicts": []}\n```'))
    assert data == {"verdicts": []}


# --- context and rendering ---------------------------------------------------------------------
def test_rerank_from_cache_all_or_nothing():
    rows = [{"text_hash": "a"}, {"text_hash": "b"}, {"text_hash": "c"}]
    out, mode = rerank_from_cache([dict(r) for r in rows], {"a": 1.0, "b": 3.0, "c": 2.0})
    assert [r["text_hash"] for r in out] == ["b", "c", "a"] and mode.startswith("bm25-rr")
    out, mode = rerank_from_cache([dict(r) for r in rows], {"a": 1.0, "b": 3.0})
    assert [r["text_hash"] for r in out] == ["a", "b", "c"] and "2/3" in mode


def test_budget_cut():
    rows = [{"n_tokens": 100}, {"n_tokens": 200}, {"n_tokens": 300}]
    assert len(budget_cut(rows, 10, 300)) == 2
    assert len(budget_cut(rows, 1, 10_000)) == 1
    assert len(budget_cut([{"n_tokens": 5000}], 10, 300)) == 1  # always at least one


def test_docinfo_links(tmp_path):
    pdf = tmp_path / "My Paper.pdf"
    d = DocInfo("x", "My Paper", str(pdf), None, True)
    assert d.link(4).endswith("My%20Paper.pdf#page=4") and d.link(4).startswith("file:///")
    w = DocInfo("y", "T0836", None, "https://attack.mitre.org/techniques/T0836/", False)
    assert w.link(None) == "https://attack.mitre.org/techniques/T0836/"


def test_markdown_footnotes():
    srcs = sources()
    cites = [{"n": 1, "label": "S2", "chunk_id": "doc-b::C::00009", "title": "NIS2 Directive", "page_start": 12,
              "page_end": 13, "link": "https://example.org/x.pdf#page=12", "private": False}]
    md = to_markdown("Max fine?", "Fines reach EUR 10 000 000 [S2].", cites, check_answer("Fines [S2].", srcs))
    assert "> [!question] Max fine?" in md
    assert "Fines reach EUR 10 000 000 [^1]." in md
    assert "[^1]: [NIS2 Directive, pp. 12-13](https://example.org/x.pdf#page=12) `doc-b::C::00009`" in md
    assert "not found in the documents" in to_markdown("q", "Not found in the documents.", [])
