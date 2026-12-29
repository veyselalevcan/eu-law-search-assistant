"""Shared pieces for all chunking variants.

A document is flattened to one string, ``doc.text`` (blocks joined by a blank line). Every
chunk is a contiguous character span of that string, so chunk text is an exact slice of the
parsed source and page / section metadata can be looked up from the blocks it touches.
"""

from __future__ import annotations

import bisect
import hashlib
import re
from dataclasses import asdict, dataclass, field

from rag.ingest.model import ParsedDocument

from .tokenizer import MODEL_MAX, SPECIAL, token_offsets

MAX_TOKENS = MODEL_MAX - SPECIAL  # 510 content tokens = 512 with [CLS]/[SEP]
SEP = "\n\n"


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page_start: int | None
    page_end: int | None
    section_path: list[str]
    text: str
    text_hash: str
    n_tokens: int
    private: bool
    variant: str
    char_start: int
    char_end: int
    parent_id: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["parent_id"] is None:
            d.pop("parent_id")
        if not d["extra"]:
            d.pop("extra")
        return d


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class Span:
    """A piece of the document text: [start, end) characters, inside one block."""

    start: int
    end: int
    block: int
    n_tokens: int


class DocView:
    """Flattened text, block offsets and the doc-wide token offsets of one parsed document."""

    def __init__(self, doc: ParsedDocument, private: bool | None = None):
        self.doc = doc
        self.private = doc.private if private is None else private
        self.blocks = doc.blocks
        self.block_start: list[int] = []
        parts, pos = [], 0
        for b in doc.blocks:
            self.block_start.append(pos)
            parts.append(b.text)
            pos += len(b.text) + len(SEP)
        self.text = SEP.join(parts)
        self.block_end = [s + len(b.text) for s, b in zip(self.block_start, doc.blocks)]
        offs = token_offsets([b.text for b in doc.blocks]) if doc.blocks else []
        self.tok_start: list[int] = []
        self.tok_end: list[int] = []
        for base, bo in zip(self.block_start, offs):
            for s, e in bo:
                self.tok_start.append(base + s)
                self.tok_end.append(base + e)

    # --- tokens -------------------------------------------------------------------------
    def tokens_in(self, start: int, end: int) -> int:
        lo = bisect.bisect_left(self.tok_start, start)
        hi = bisect.bisect_right(self.tok_end, end)
        return max(0, hi - lo)

    # --- blocks -------------------------------------------------------------------------
    def block_span(self, i: int) -> Span:
        s, e = self.block_start[i], self.block_end[i]
        return Span(s, e, i, self.tokens_in(s, e))

    def blocks_touching(self, start: int, end: int) -> range:
        lo = bisect.bisect_right(self.block_start, start) - 1
        hi = bisect.bisect_left(self.block_start, end)
        return range(max(lo, 0), max(hi, lo + 1))

    def section_key(self, i: int) -> tuple:
        b = self.blocks[i]
        return (tuple(b.heading_path), b.article, b.annex)

    # --- chunk construction ---------------------------------------------------------------
    def make_chunk(self, variant: str, idx: int, start: int, end: int, section_path=None, **kw) -> Chunk:
        text = self.text[start:end]
        blocks = self.blocks_touching(start, end)
        pages = [self.blocks[i].page for i in blocks if self.blocks[i].page is not None]
        if section_path is None:
            section_path = list(self.blocks[blocks[0]].heading_path)
        return Chunk(
            chunk_id=f"{self.doc.doc_id}::{variant}::{idx:05d}",
            doc_id=self.doc.doc_id,
            page_start=min(pages) if pages else None,
            page_end=max(pages) if pages else None,
            section_path=section_path,
            text=text,
            text_hash=sha256(text),
            n_tokens=self.tokens_in(start, end),
            private=self.private,
            variant=variant,
            char_start=start,
            char_end=end,
            **kw,
        )


# --- sentences ------------------------------------------------------------------------------
_ABBREV = {
    "e.g", "i.e", "et al", "al", "fig", "figs", "eq", "eqs", "no", "nos", "art", "arts", "vol",
    "pp", "p", "cf", "vs", "etc", "sec", "ch", "dr", "mr", "mrs", "ms", "prof", "inc", "ltd",
    "co", "corp", "approx", "ref", "refs", "para", "tab", "st", "jr", "u.s", "e.u", "oj",
}
_SENT_END = re.compile(r"[.!?][\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-Z0-9•])")
_LAST_WORD = re.compile(r"([A-Za-z][A-Za-z.]*)$")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split one block into sentences (character offsets). Conservative about abbreviations."""
    spans, start = [], 0
    for m in _SENT_END.finditer(text):
        w = _LAST_WORD.search(text[start : m.start()])
        lw = w.group(1).lower().rstrip(".") if w else ""
        if text[m.start()] == "." and (lw in _ABBREV or len(lw) == 1):
            continue
        seg_end = m.start() + len(m.group(0).rstrip())
        if seg_end > start:
            spans.append((start, seg_end))
        start = m.end()
    end = len(text.rstrip())
    if start < end:
        spans.append((start, end))
    return spans


def sentence_units(view: DocView, block: int) -> list[Span]:
    base = view.block_start[block]
    return [Span(base + s, base + e, block, view.tokens_in(base + s, base + e))
            for s, e in sentence_spans(view.blocks[block].text)]


def hard_split(view: DocView, span: Span, max_tokens: int) -> list[Span]:
    """Cut a span into token windows of at most ``max_tokens``, preferring word starts."""
    lo = bisect.bisect_left(view.tok_start, span.start)
    hi = bisect.bisect_right(view.tok_end, span.end)
    out, i = [], lo
    while i < hi:
        j = min(i + max_tokens, hi)
        if j < hi:  # back off to a token that starts a new word
            k = j
            while k > i + max_tokens // 2 and not view.text[view.tok_start[k] - 1 : view.tok_start[k]].isspace():
                k -= 1
            if k > i + max_tokens // 2:
                j = k
        s = span.start if i == lo else view.tok_start[i]
        e = span.end if j == hi else view.tok_end[j - 1]
        out.append(Span(s, e, span.block, j - i))
        i = j
    return out


def split_units(view: DocView, blocks: list[int], max_tokens: int) -> list[Span]:
    """Recursive splitting: whole block, else sentences, else token windows."""
    units: list[Span] = []
    for b in blocks:
        sp = view.block_span(b)
        if sp.n_tokens <= max_tokens:
            units.append(sp)
            continue
        for s in sentence_units(view, b):
            units.extend([s] if s.n_tokens <= max_tokens else hard_split(view, s, max_tokens))
    return units


def pack(units: list[Span], max_tokens: int) -> list[list[Span]]:
    """Greedy packing of consecutive units into groups of at most ``max_tokens``."""
    groups: list[list[Span]] = []
    cur: list[Span] = []
    n = 0
    for u in units:
        if cur and n + u.n_tokens > max_tokens:
            groups.append(cur)
            cur, n = [], 0
        cur.append(u)
        n += u.n_tokens
    if cur:
        groups.append(cur)
    return groups


def sections(view: DocView) -> list[list[int]]:
    """Runs of consecutive blocks with the same (heading path, article, annex).

    A run made only of headings (e.g. "2. Related Work" directly followed by "2.1 ...") is
    attached to the following run, so a heading is never a chunk on its own.
    """
    runs: list[list[int]] = []
    for i in range(len(view.blocks)):
        if runs and view.section_key(runs[-1][-1]) == view.section_key(i):
            runs[-1].append(i)
        else:
            runs.append([i])
    merged: list[list[int]] = []
    carry: list[int] = []
    for r in runs:
        if all(view.blocks[i].is_heading for i in r):
            carry.extend(r)
            continue
        merged.append(carry + r)
        carry = []
    if carry:
        if merged:
            merged[-1].extend(carry)
        else:
            merged.append(carry)
    return merged


def section_path_of(view: DocView, sec: list[int]) -> list[str]:
    """Path of the section body (last block), which is the deepest heading in the run."""
    return list(view.blocks[sec[-1]].heading_path)
