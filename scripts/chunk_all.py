"""Cut every in-scope parsed document into passages: data/chunks/C.jsonl and C_parents.jsonl.

In scope: data/parsed/*.json whose doc_id is a downloaded public source (src-*) or is `active` in
your own corpus.yaml. `private` comes only from the manifests (see rag.manifest).

Passages are parent-child: small children (at most 256 tokens) are searched, their parent section
is kept alongside.

Usage: uv run python scripts/chunk_all.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rag.chunk import DocView, chunk_parent_child
from rag.ingest.model import ParsedDocument
from rag.manifest import Manifest

ROOT = Path(__file__).resolve().parents[1]
PARSED = ROOT / "data" / "parsed"
OUT = ROOT / "data" / "chunks"


def write(name: str, chunks: list[dict]) -> None:
    with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    man = Manifest.load(ROOT)
    kids, parents, docs = [], [], 0
    for path in sorted(PARSED.glob("*.json")):
        if path.name.startswith("_") or not man.active(path.stem):
            continue
        doc = ParsedDocument.load(path)
        k, p = chunk_parent_child(DocView(doc, private=man.private(doc.doc_id, doc.meta)))
        kids += [c.to_dict() for c in k]
        parents += [c.to_dict() for c in p]
        docs += 1
    write("C", kids)
    write("C_parents", parents)
    print(f"{docs} documents, {len(kids)} passages, {len(parents)} parent sections")


if __name__ == "__main__":
    sys.exit(main())
