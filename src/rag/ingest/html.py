"""HTML parser based on trafilatura. The URL is the citation target."""

from __future__ import annotations

import trafilatura

from .model import Block, ParsedDocument
from .structure import annotate, normalise_ws


def parse_html(html: str, doc_id: str, url: str, kind: str = "web", private: bool = False, title: str | None = None) -> ParsedDocument:
    # Markdown output keeps headings as "#" lines, which we turn into heading blocks.
    md = trafilatura.extract(html, url=url, output_format="markdown", include_tables=True, include_links=False, favor_recall=True) or ""
    meta = trafilatura.extract_metadata(html, default_url=url)
    if not title:
        title = (meta.title if meta and meta.title else url)

    blocks: list[Block] = []
    for para in md.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if para.startswith("#"):
            text = para.lstrip("#").strip()
            blocks.append(Block(text=normalise_ws(text), is_heading=True))
        else:
            blocks.append(Block(text=normalise_ws(para)))
    if not any(b.is_heading for b in blocks):
        # pages whose extracted body has no headings still get the page title as context
        blocks.insert(0, Block(text=normalise_ws(title), is_heading=True))
    return ParsedDocument(
        doc_id=doc_id,
        source=url,
        title=title,
        kind=kind,
        private=private,
        page_count=None,
        blocks=annotate(blocks),
        meta={"date": meta.date if meta else None},
    )
