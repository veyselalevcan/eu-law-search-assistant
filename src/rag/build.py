"""Build the keyword index of a collection (parse -> chunk -> index). Incremental: unchanged files
are not parsed again and unchanged documents are not rewritten.

The default search is keyword search plus a reranker, so no embeddings are computed here. The
``free`` methods compute theirs on first use (see ``rag.retrieve.methods``).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from .api import VARIANT, home
from .chunk import DocView, chunk_parent_child
from .index import EmbeddingCache, IndexStats, Store, index_variant
from .ingest import ParsedDocument, parse_html, parse_pdf
from .manifest import ROOT

SUFFIXES = (".pdf", ".html", ".htm")


class NoEmbedder:
    """Fills the vector column with a single zero: the keyword index does not use it."""

    name, dim = "keyword", 1

    def __init__(self):
        self.calls = 0

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.zeros((len(texts), 1), dtype=np.float32)

    embed_queries = embed_passages


def write_index(chunks: list[dict], base: Path, log=print) -> IndexStats:
    index = base / "data" / "index"
    emb = NoEmbedder()
    cache = EmbeddingCache(index / "keyword_cache.sqlite")
    try:
        return index_variant(chunks, VARIANT, emb, Store(index, emb.name), cache, embed_step=4096, log=lambda m: None)
    finally:
        cache.close()


def doc_id_for(rel: Path) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", rel.stem.lower()).strip("-")[:40] or "doc"
    return f"{slug}-{hashlib.sha256(rel.as_posix().encode('utf-8')).hexdigest()[:8]}"


def _parse(path: Path, doc_id: str, parsed: Path, private: bool) -> ParsedDocument:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    old = parsed / f"{doc_id}.json"
    if old.exists():
        doc = ParsedDocument.load(old)
        if doc.meta.get("source_sha256") == digest and doc.private == private and doc.source == str(path):
            return doc
    if path.suffix.lower() == ".pdf":
        doc = parse_pdf(path, doc_id, private=private)
    else:
        doc = parse_html(path.read_text(encoding="utf-8", errors="replace"), doc_id, url=path.as_uri(), private=private)
    doc.source = str(path)
    doc.meta["source_sha256"] = digest
    doc.save(parsed)
    return doc


def index_folder(folder: Path, collection: str, private: bool = True, log=print) -> IndexStats:
    """Index every PDF and HTML file under ``folder`` as ``collection``."""
    if collection == "default":
        raise ValueError("choose a collection name other than 'default' for a folder of documents")
    folder, base = Path(folder).resolve(), home(collection)
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder")
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)
    if not files:
        raise ValueError(f"no PDF or HTML files in {folder}")
    chunks: list[dict] = []
    for p in files:
        rel = p.relative_to(folder)
        try:
            doc = _parse(p, doc_id_for(rel), base / "data" / "parsed", private)
            kids = [c.to_dict() for c in chunk_parent_child(DocView(doc))[0]]
        except Exception as e:  # one unreadable file must not stop the rest
            log(f"skipped {rel}: {e!r}"[:300])
            continue
        if not kids:
            log(f"skipped {rel}: no text (a scanned PDF needs OCR first)")
        chunks += kids
    if not chunks:
        raise ValueError(f"no readable text in {folder}")
    return write_index(chunks, base, log)


def index_corpus(log=print) -> IndexStats:
    """Index the downloaded public sources (and ``corpus.yaml``, if you keep one)."""
    if not list((ROOT / "data" / "sources").glob("*/meta.json")):
        raise ValueError("no downloaded sources: run `python scripts/fetch_sources.py` first, "
                         "or index a folder with `rag index --docs FOLDER --collection NAME`")
    for script, *args in (["ingest_all.py"], ["chunk_all.py"]):
        log(f"running {script}")
        subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], check=True)
    with (ROOT / "data" / "chunks" / f"{VARIANT}.jsonl").open(encoding="utf-8") as f:
        return write_index([json.loads(line) for line in f], ROOT, log)
