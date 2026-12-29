"""Parse every downloaded public source (and your own corpus.yaml documents) into data/parsed/<doc_id>.json.

Usage: uv run python scripts/ingest_all.py [--only pdf|sources]
Re-running skips documents whose source hash has not changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import yaml

from rag.ingest import parse_html, parse_pdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "parsed"
SOURCES = ROOT / "data" / "sources"
REPORT = OUT / "_ingest_report.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def already_done(doc_id: str, digest: str) -> bool:
    p = OUT / f"{doc_id}.json"
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("meta", {}).get("source_sha256") == digest
    except Exception:
        return False


def summarise(doc) -> dict:
    return {
        "doc_id": doc.doc_id,
        "title": doc.title[:120],
        "kind": doc.kind,
        "private": doc.private,
        "pages": doc.page_count,
        "blocks": len(doc.blocks),
        "headings": sum(b.is_heading for b in doc.blocks),
        "chars": sum(len(b.text) for b in doc.blocks),
        "articles": len({b.article for b in doc.blocks if b.article}),
        "control_ids": len({i for b in doc.blocks for i in b.control_ids}),
    }


def ingest_corpus(report: dict) -> None:
    if not (ROOT / "corpus.yaml").exists():  # your own documents are optional
        return
    corpus = yaml.safe_load((ROOT / "corpus.yaml").read_text(encoding="utf-8"))
    for d in corpus["documents"]:
        if d.get("status") != "active":
            continue
        if not d.get("has_text_layer", True):
            report["skipped"].append({"doc_id": d["doc_id"], "reason": "no text layer"})
            continue
        path = Path(d["path"])
        try:
            digest = d.get("sha256") or sha256(path)
            if already_done(d["doc_id"], digest):
                report["unchanged"] += 1
                continue
            doc = parse_pdf(path, d["doc_id"], kind=d.get("type", "paper"), private=bool(d.get("private")), title=d.get("title"))
            doc.meta.update({"source_sha256": digest, "folder_group": d.get("folder_group")})
            doc.save(OUT)
            report["parsed"].append(summarise(doc))
        except Exception as e:  # keep going; log the failure
            report["failed"].append({"doc_id": d["doc_id"], "error": repr(e)[:300]})


ATLAS_URL = {"tactic": "tactics", "technique": "techniques", "mitigation": "mitigations", "case-study": "studies"}


def _save(doc, digest: str, extra: dict, report: dict) -> None:
    doc.meta.update({"source_sha256": digest, **extra})
    doc.save(OUT)
    report["parsed"].append(summarise(doc))


def _ingest_file(sid: str, meta: dict, src: Path, url: str, report: dict, title: str | None = None) -> None:
    doc_id = f"src-{sid}" if src.name == meta.get("file") else f"src-{sid}-{src.stem}"
    digest = sha256(src)
    if already_done(doc_id, digest):
        report["unchanged"] += 1
        return
    kind = meta.get("kind", "web")
    try:
        if src.suffix.lower() == ".pdf":
            doc = parse_pdf(src, doc_id, kind=kind, private=False, title=title or meta.get("title"))
            doc.source = url
        else:
            # the configured title names the source's main document; crawled subpages keep their own
            main_title = meta.get("title") if src.name == meta.get("file") else None
            doc = parse_html(src.read_text(encoding="utf-8", errors="replace"), doc_id, url=url, kind=kind,
                             title=title or main_title)
        _save(doc, digest, {"fetched_at": meta.get("fetched_at"), "local_file": str(src), "source_id": sid,
                            "publisher": meta.get("publisher"), "jurisdiction": meta.get("jurisdiction")}, report)
    except Exception as e:
        report["failed"].append({"doc_id": doc_id, "error": repr(e)[:300]})


def _ingest_atlas(sid: str, meta: dict, path: Path, report: dict) -> None:
    """One document per ATLAS tactic / technique / mitigation / case study, each with its own URL."""
    from rag.ingest import Block, ParsedDocument
    from rag.ingest.structure import annotate

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    digest = sha256(path)
    for section in ("tactics", "techniques", "mitigations", "case-studies"):
        for obj in data.get(section, {}).values():
            oid, otype = obj["id"], obj.get("object-type", section.rstrip("s"))
            doc_id = f"src-{sid}-{oid}"
            if already_done(doc_id, digest):
                report["unchanged"] += 1
                continue
            heading = f"{oid} {obj['name']}"
            blocks = [Block(text=heading, is_heading=True)]
            blocks += [Block(text=p.strip()) for p in str(obj.get("description", "")).split("\n\n") if p.strip()]
            for step in obj.get("procedure", []) or []:
                desc = step.get("description") if isinstance(step, dict) else str(step)
                if desc:
                    tech = step.get("technique", "") if isinstance(step, dict) else ""
                    blocks.append(Block(text=f"Procedure step ({tech}): {desc}".strip()))
            url = f"https://atlas.mitre.org/{ATLAS_URL.get(otype, section)}/{oid}"
            doc = ParsedDocument(doc_id=doc_id, source=url, title=heading, kind="framework", private=False,
                                 page_count=None, blocks=annotate(blocks),
                                 meta={"atlas_type": otype, "atlas_version": data.get("collection", {}).get("version")})
            _save(doc, digest, {"source_id": sid, "publisher": "MITRE", "local_file": str(path)}, report)


def ingest_sources(report: dict) -> None:
    if not SOURCES.exists():
        return
    for meta_path in sorted(SOURCES.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sid, folder = meta.get("id", meta_path.parent.name), meta_path.parent
        if meta.get("status") not in (None, "ok", "moved") and not isinstance(meta.get("pages"), list):
            continue
        if sid == "mitre-atlas":
            data_file = next(folder.glob("ATLAS-*.yaml"), None)
            if data_file:
                _ingest_atlas(sid, meta, data_file, report)
            continue
        if isinstance(meta.get("pages"), list):  # crawled web source: one document per page
            for page in meta["pages"]:
                if not page.get("file"):
                    continue
                src = folder / page["file"]
                if src.exists():
                    _ingest_file(sid, meta, src, page.get("final_url") or page["url"], report)
            continue
        if meta.get("file") and (folder / meta["file"]).exists():
            _ingest_file(sid, meta, folder / meta["file"], meta.get("final_url") or meta["url"], report)
        else:
            # manual download: any PDF dropped into the folder
            for src in sorted(folder.glob("*.pdf")):
                meta = {**meta, "file": src.name}
                _ingest_file(sid, meta, src, meta.get("url", str(src)), report)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["pdf", "sources"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "parsed": [], "failed": [], "skipped": [], "unchanged": 0}
    t0 = time.time()
    if args.only in (None, "pdf"):
        ingest_corpus(report)
    if args.only in (None, "sources"):
        ingest_sources(report)
    report["seconds"] = round(time.time() - t0, 1)
    REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"parsed={len(report['parsed'])} unchanged={report['unchanged']} failed={len(report['failed'])} "
          f"skipped={len(report['skipped'])} in {report['seconds']}s")
    for f in report["failed"]:
        print("FAILED", f["doc_id"], f["error"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
