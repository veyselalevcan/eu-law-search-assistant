"""Single source of truth for per-document flags that later stages must not re-derive.

The ``private`` flag comes from the manifests only:

* your own corpus documents, if you keep a ``corpus.yaml`` (optional): each entry has ``doc_id``,
  ``status`` and ``private``;
* official sources (doc_id ``src-*``): ``data/sources/<source_id>/meta.json`` key ``private``
  (absent = public).

The ``private`` value stored in data/parsed/*.json is a snapshot taken at ingest time and is
ignored from chunking onwards, so a change in corpus.yaml takes effect without re-parsing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Manifest:
    corpus: dict[str, dict]  # doc_id -> corpus.yaml entry
    sources: dict[str, dict]  # source_id -> meta.json

    @classmethod
    def load(cls, root: Path = ROOT) -> "Manifest":
        path = root / "corpus.yaml"
        corpus = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
        docs = {d["doc_id"]: d for d in corpus.get("documents", [])}
        sources = {}
        for p in sorted((root / "data" / "sources").glob("*/meta.json")):
            m = json.loads(p.read_text(encoding="utf-8"))
            sources[m.get("id") or p.parent.name] = m
        return cls(docs, sources)

    def source_id(self, doc_id: str, meta: dict | None = None) -> str:
        """Official-source id of a ``src-*`` doc: from parsed meta, else the longest matching prefix."""
        if meta and meta.get("source_id"):
            return meta["source_id"]
        rest = doc_id[4:]
        hits = [s for s in self.sources if rest == s or rest.startswith(s + "-") or rest.startswith(s + "_")]
        if not hits:
            raise KeyError(f"no source manifest for {doc_id}")
        return max(hits, key=len)

    def private(self, doc_id: str, meta: dict | None = None) -> bool:
        if doc_id.startswith("src-"):
            return bool(self.sources[self.source_id(doc_id, meta)].get("private", False))
        if doc_id not in self.corpus:
            raise KeyError(f"{doc_id} is not in corpus.yaml")
        return bool(self.corpus[doc_id].get("private", False))

    def active(self, doc_id: str) -> bool:
        return doc_id.startswith("src-") or self.corpus.get(doc_id, {}).get("status") == "active"
