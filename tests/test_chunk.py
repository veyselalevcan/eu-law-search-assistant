import numpy as np
import pytest

from rag.chunk import DocView, chunk_fixed, chunk_parent_child, chunk_recursive, colocation, norm, quote_coverage
from rag.chunk.base import MAX_TOKENS, sentence_spans, sha256
from rag.ingest.model import Block, ParsedDocument

REQUIRED = {"chunk_id", "doc_id", "page_start", "page_end", "section_path", "text", "text_hash", "n_tokens", "private"}

SENT = "Member States shall ensure that essential entities take appropriate measures. "


def _doc(private=True) -> ParsedDocument:
    blocks = [
        Block("Article 20", page=1, heading_path=["Article 20"], is_heading=True, article="20"),
        Block("Governance", page=1, heading_path=["Article 20"], article="20"),
        Block(SENT * 4, page=1, heading_path=["Article 20"], article="20"),
        Block("Article 21", page=2, heading_path=["Article 21"], is_heading=True, article="21"),
        # one long article: ~1500 tokens over pages 2-4, must be split but never mixed with 20/22
        *[Block(SENT * 25, page=p, heading_path=["Article 21"], article="21") for p in (2, 2, 3, 3, 4, 4)],
        Block("Article 22", page=5, heading_path=["Article 22"], is_heading=True, article="22"),
        Block("Short closing article. " * 3, page=5, heading_path=["Article 22"], article="22"),
    ]
    return ParsedDocument("law-x", "x.pdf", "Law X", "law", private, 5, blocks)


@pytest.fixture(scope="module")
def view():
    return DocView(_doc())


def _keys(view, c):
    """Section keys of the non-heading blocks a chunk touches."""
    return {view.section_key(i) for i in view.blocks_touching(c.char_start, c.char_end) if not view.blocks[i].is_heading}


def test_metadata_kept_on_every_chunk(view):
    children, parents = chunk_parent_child(view)
    for c in chunk_fixed(view) + chunk_recursive(view) + children + parents:
        d = c.to_dict()
        assert REQUIRED <= d.keys()
        assert d["private"] is True and d["doc_id"] == "law-x"
        assert d["text"] == view.text[c.char_start : c.char_end]
        assert d["text_hash"] == sha256(d["text"])
        assert 1 <= d["page_start"] <= d["page_end"] <= 5
    assert all(not c.private for c in chunk_recursive(DocView(_doc(private=False))))


def test_fixed_boundaries_and_overlap(view):
    chunks = chunk_fixed(view, size=100, overlap=20)
    assert all(c.n_tokens <= 100 for c in chunks)
    assert all(c.n_tokens == 100 for c in chunks[:-1])
    for a, b in zip(chunks, chunks[1:]):
        assert b.char_start < a.char_end  # windows overlap
        assert view.tokens_in(b.char_start, a.char_end) == 20
    # union of windows covers the whole token stream
    assert chunks[0].char_start == view.tok_start[0] and chunks[-1].char_end == view.tok_end[-1]


def test_recursive_never_crosses_sections_and_keeps_articles_whole(view):
    chunks = chunk_recursive(view)
    assert all(c.n_tokens <= MAX_TOKENS for c in chunks)
    assert all(len(_keys(view, c)) == 1 for c in chunks)
    art20 = [c for c in chunks if c.section_path == ["Article 20"]]
    art21 = [c for c in chunks if c.section_path == ["Article 21"]]
    assert len(art20) == 1 and art20[0].text.startswith("Article 20")  # fits -> whole, with heading
    assert len(art21) >= 3  # too long -> split, but only inside Article 21
    # pieces of Article 21 tile it without gaps or overlaps
    assert all(a.char_end < b.char_start for a, b in zip(art21, art21[1:]))


def test_parent_child_links(view):
    children, parents = chunk_parent_child(view, child_tokens=256, parent_lo=512, parent_hi=1024)
    by_id = {p.chunk_id: p for p in parents}
    assert all(p.n_tokens <= 1024 for p in parents)
    assert all(c.n_tokens <= 256 for c in children)
    for c in children:
        p = by_id[c.parent_id]
        assert p.char_start <= c.char_start and c.char_end <= p.char_end
        assert len(_keys(view, c)) == 1
    # every parent has at least one child, and the long article yields 512-1024 parents
    assert {c.parent_id for c in children} == set(by_id)
    big = [p for p in parents if p.section_path == ["Article 21"]]
    assert len(big) >= 2 and all(512 <= p.n_tokens <= 1024 for p in big)
    assert not any(len(_keys(view, p)) > 1 and {"20", "21"} <= {k[1] for k in _keys(view, p)} for p in parents)


def test_sentence_split_keeps_abbreviations():
    text = "See Fig. 3 and e.g. Art. 5 of the Act. The next sentence starts here. Final one."
    parts = [text[s:e] for s, e in sentence_spans(text)]
    assert parts == ["See Fig. 3 and e.g. Art. 5 of the Act.", "The next sentence starts here.", "Final one."]



def test_quote_coverage_and_colocation():
    chunks = {"d": [norm("alpha beta gamma"), norm("gamma delta\nepsilon")]}
    quotes = [{"qid": "q1", "doc_id": "d", "quote": "delta  epsilon"},
              {"qid": "q1", "doc_id": "d", "quote": "gamma"},
              {"qid": "q2", "doc_id": "d", "quote": "beta gamma delta"}]
    cov = quote_coverage(quotes, chunks, {"d": norm("alpha beta gamma delta epsilon")})
    assert (cov["findable"], cov["inside"]) == (3, 2)
    assert colocation(quotes, chunks) == {"multi_quote_groups": 1, "colocated": 1}
