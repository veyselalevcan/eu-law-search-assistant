from pathlib import Path

import pymupdf
import pytest

from rag.ingest import ParsedDocument, parse_html, parse_pdf
from rag.ingest.structure import find_control_ids, normalise_ws, repeated_lines


def _make_pdf(path: Path, pages: list[list[tuple[str, float]]]) -> Path:
    """Each page is a list of (text, font_size) lines; every page gets a running header and footer."""
    doc = pymupdf.open()
    for i, lines in enumerate(pages, start=1):
        page = doc.new_page()
        page.insert_text((72, 40), "Official Journal of the European Union L 333/80", fontsize=8)
        y = 90
        for text, size in lines:
            page.insert_text((72, y), text, fontsize=size)
            y += size * 2.2
        page.insert_text((72, 800), f"Page {i}", fontsize=8)
    doc.save(path)
    return path


@pytest.fixture
def law_pdf(tmp_path):
    body = [("Member States shall ensure that essential entities take appropriate", 10)] * 3
    pages = [
        [("Article 20", 10), ("Governance", 10)] + body,
        [("Article 21", 10), ("Cybersecurity risk-management measures", 10), ("1. Member States shall ensure measures; see PR.AA-01 and AC-2.", 10)] + body,
        [("ANNEX I", 10), ("Sectors of high criticality", 10)] + body,
        body + [("The operator uses technique T0855 and LLM01.", 10)],
        body,
    ]
    return _make_pdf(tmp_path / "law.pdf", pages)


def test_pdf_keeps_pages_and_removes_running_header(law_pdf):
    doc = parse_pdf(law_pdf, "law-1", kind="law")
    assert doc.page_count == 5
    assert {b.page for b in doc.blocks} == {1, 2, 3, 4, 5}
    assert not any("Official Journal" in b.text for b in doc.blocks)
    assert not any(b.text.startswith("Page ") for b in doc.blocks)


def test_pdf_tracks_article_and_annex(law_pdf):
    doc = parse_pdf(law_pdf, "law-1", kind="law")
    art21 = [b for b in doc.blocks if "risk-management" in b.text or "PR.AA-01" in b.text]
    assert art21 and all(b.article == "21" for b in art21)
    annex = [b for b in doc.blocks if b.page == 3 and not b.is_heading]
    assert annex and all(b.annex == "I" and b.article is None for b in annex)


def test_pdf_detects_control_ids(law_pdf):
    doc = parse_pdf(law_pdf, "law-1", kind="law")
    ids = {i for b in doc.blocks for i in b.control_ids}
    assert {"PR.AA-01", "AC-2", "T0855", "LLM01"} <= ids


def test_pdf_heading_by_font_size(tmp_path):
    pages = [[("3.2 Federated Training", 16), ("Clients train locally and share gradients only.", 10)]] * 2
    doc = parse_pdf(_make_pdf(tmp_path / "paper.pdf", pages), "p-1")
    heads = [b for b in doc.blocks if b.is_heading]
    assert heads and heads[0].text == "3.2 Federated Training"
    body = [b for b in doc.blocks if "Clients train" in b.text]
    assert body[0].heading_path == ["3.2 Federated Training"]


def test_heading_levels_and_years(tmp_path):
    pages = [[("II. RELATED WORK", 10), ("A. Detection On SWaT", 10), ("Related text body that is a paragraph.", 10),
              ("III. PROPOSED METHODOLOGY", 10), ("Intro text that is long enough to be a paragraph.", 10),
              ("A. Proposed Framework", 10), ("Body under the subsection heading here.", 10),
              ("2020 IEEE International Conference on Something", 10)]]
    doc = parse_pdf(_make_pdf(tmp_path / "ieee.pdf", pages), "p-2")
    body = [b for b in doc.blocks if "Body under" in b.text][0]
    assert body.heading_path == ["III. PROPOSED METHODOLOGY", "A. Proposed Framework"]
    rel = [b for b in doc.blocks if "Related text" in b.text][0]
    assert rel.heading_path == ["II. RELATED WORK", "A. Detection On SWaT"]
    assert not any(b.is_heading and b.text.startswith("2020") for b in doc.blocks)


def test_roundtrip_json(law_pdf, tmp_path):
    doc = parse_pdf(law_pdf, "law-1", kind="law")
    loaded = ParsedDocument.load(doc.save(tmp_path / "out"))
    assert loaded.blocks == doc.blocks and loaded.title == doc.title


def test_legal_patterns_en_and_pt():
    from rag.ingest.structure import ANNEX_RE, ARTICLE_RE
    assert ARTICLE_RE.match("Article 21").group(1) == "21"
    assert ARTICLE_RE.match("Artigo 21.º").group(1) == "21"
    assert ARTICLE_RE.match("Artigo 3.o").group(1) == "3"
    assert ARTICLE_RE.match("Article 21 of Directive (EU) 2022/2555 requires") is None
    assert ANNEX_RE.match("ANNEX II").group(1) == "II"
    assert ANNEX_RE.match("ANEXO I").group(1) == "I"
    assert ANNEX_RE.match("ANNEX") and ANNEX_RE.match("ANNEX").group(1) is None
    assert ANNEX_RE.match("ANNEXES to the proposal") is None


def test_normalise_joins_hyphenation_only_for_lowercase():
    assert normalise_ws("feder-\nated  learning") == "federated learning"
    assert normalise_ws("IT-\nOT") == "IT-\nOT"


def test_repeated_lines_needs_enough_pages():
    pages = [["Header", "a"], ["Header", "b"]]
    assert repeated_lines(pages) == set()
    assert "Header" in repeated_lines(pages * 3)


def test_control_id_patterns_avoid_false_positives():
    assert find_control_ids("We used AC-2(1) and RS.MA-01") == ["RS.MA-01", "AC-2(1)"]
    assert find_control_ids("COVID-19 and IEEE-754") == []


def test_html_headings_and_structure():
    html = """<html><head><title>LLM01:2025 Prompt Injection</title></head><body>
    <article><h1>LLM01:2025 Prompt Injection</h1>
    <h2>Description</h2><p>A prompt injection vulnerability occurs when user prompts alter the behavior of the model in unintended ways.</p>
    <h2>Prevention and Mitigation Strategies</h2><p>Constrain model behavior and validate expected output formats with deterministic code.</p>
    </article></body></html>"""
    doc = parse_html(html, "owasp-llm01", url="https://genai.owasp.org/llmrisk/llm01-prompt-injection/")
    assert doc.page_count is None and doc.source.startswith("https://")
    heads = [b.text for b in doc.blocks if b.is_heading]
    assert "Description" in heads
    body = [b for b in doc.blocks if "deterministic code" in b.text][0]
    assert body.heading_path[-1] == "Prevention and Mitigation Strategies"
    assert "LLM01:2025" in {i for b in doc.blocks for i in b.control_ids}
