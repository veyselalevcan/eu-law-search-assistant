"""PDF parser based on PyMuPDF.

Keeps page numbers, detects headings from font size and numbering, removes
running headers/footers, and joins hyphenated line breaks.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pymupdf

from .model import Block, ParsedDocument
from .structure import NUMBERED_HEADING_RE, annotate, is_repeated, normalise_ws, repeated_lines


MARGIN_SHARE = 0.1  # running headers/footers must sit in the top or bottom 10% of the page


def _margin_lines(page: pymupdf.Page) -> list[str]:
    """Lines located in the top or bottom margin band: candidates for running headers/footers."""
    h = page.rect.height
    out = []
    for blk in page.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            y0, y1 = line["bbox"][1], line["bbox"][3]
            if y1 <= h * MARGIN_SHARE or y0 >= h * (1 - MARGIN_SHARE):
                text = "".join(s["text"] for s in line["spans"]).strip()
                if text:
                    out.append(text)
    return out


def _page_lines(page: pymupdf.Page) -> list[tuple[int, str, float, bool]]:
    """Return (block_no, line_text, max_font_size, all_bold) for each text line."""
    out = []
    data = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
    for bno, blk in enumerate(data["blocks"]):
        if blk.get("type") != 0:
            continue
        for line in blk["lines"]:
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in line["spans"]).strip()
            size = max(s["size"] for s in spans)
            # bold (16) or italic (2): both are used for section headings in IEEE-style papers
            bold = all(s["flags"] & 18 for s in spans)
            out.append((bno, text, size, bold))
    return out


def _body_size(all_lines: list[list[tuple[int, str, float, bool]]]) -> float:
    sizes: Counter[float] = Counter()
    for lines in all_lines:
        for _, text, size, _ in lines:
            sizes[round(size, 1)] += len(text)
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _looks_like_heading(text: str, size: float, bold: bool, body: float, alone: bool) -> bool:
    if len(text) > 120 or len(text) < 2 or text.endswith((".", ",", ";", ":")):
        return False
    if size >= body * 1.15:
        return True
    numbered = NUMBERED_HEADING_RE.match(text) is not None
    # Same-size numbered headings: accept when styled, or when the line is a block on its own.
    return numbered and (bold or alone)


def parse_pdf(path: Path, doc_id: str, kind: str = "paper", private: bool = False, title: str | None = None) -> ParsedDocument:
    doc = pymupdf.open(path)
    all_lines = [_page_lines(p) for p in doc]
    body = _body_size(all_lines)
    margins = [_margin_lines(p) for p in doc]
    repeated = repeated_lines(margins)
    margin_sets = [set(m) for m in margins]

    blocks: list[Block] = []
    for pno, lines in enumerate(all_lines, start=1):
        current: list[str] = []
        current_bno = None

        def flush():
            if current:
                text = normalise_ws("\n".join(current))
                if text:
                    blocks.append(Block(text=text, page=pno))
                current.clear()

        lines_per_block = Counter(bno for bno, _, _, _ in lines)
        prev_heading_size = None
        for bno, text, size, bold in lines:
            in_margin = text in margin_sets[pno - 1]
            if in_margin and (is_repeated(text, repeated) or text.isdigit()):
                continue
            if _looks_like_heading(text, size, bold, body, lines_per_block[bno] == 1):
                flush()
                starts_new = NUMBERED_HEADING_RE.match(text) is not None
                if prev_heading_size == size and not starts_new and blocks and blocks[-1].is_heading and blocks[-1].page == pno:
                    # wrapped heading line (e.g. a long title over three lines): merge
                    blocks[-1].text = normalise_ws(blocks[-1].text + " " + text)
                else:
                    blocks.append(Block(text=normalise_ws(text), page=pno, is_heading=True))
                prev_heading_size = size
                current_bno = None
                continue
            prev_heading_size = None
            if current_bno is not None and bno != current_bno:
                flush()
            current.append(text)
            current_bno = bno
        flush()

    meta_title = (doc.metadata or {}).get("title") or ""
    if not title:
        title = meta_title.strip() or next((b.text for b in blocks[:5] if b.is_heading), path.stem)
    page_count = doc.page_count
    doc.close()
    return ParsedDocument(
        doc_id=doc_id,
        source=str(path),
        title=title,
        kind=kind,
        private=private,
        page_count=page_count,
        blocks=annotate(blocks),
        meta={"body_font_size": body, "repeated_lines_removed": len(repeated)},
    )
