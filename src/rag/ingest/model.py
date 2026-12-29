"""Data model for parsed documents.

A parsed document is a list of blocks. Each block is a paragraph-sized piece of
text with its location (page) and structure (heading path, legal article,
annex, control ids), so later chunking and citations can point back to the
exact place in the source.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Block:
    text: str
    page: int | None = None  # 1-based page number, None for web pages
    heading_path: list[str] = field(default_factory=list)
    is_heading: bool = False
    article: str | None = None  # e.g. "21" for "Article 21"
    annex: str | None = None  # e.g. "I" for "ANNEX I"
    control_ids: list[str] = field(default_factory=list)  # NIST / MITRE ids


@dataclass
class ParsedDocument:
    doc_id: str
    source: str  # local path or URL
    title: str
    kind: str  # paper, law, standard, framework, web, ...
    private: bool
    page_count: int | None
    blocks: list[Block]
    meta: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1)

    def save(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.doc_id}.json"
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "ParsedDocument":
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["blocks"] = [Block(**b) for b in raw["blocks"]]
        return cls(**raw)
