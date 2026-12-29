"""Document-level metadata for retrieval filters: source type, jurisdiction, date, private.

The LanceDB tables carry ``doc_id`` and ``private`` but not type / jurisdiction / date. Rather than
rewriting the index tables, a filter is resolved here into the set of allowed doc_ids and
compiled into a LanceDB SQL ``where`` clause (``doc_id IN (...)`` / ``doc_id LIKE 'prefix%'``),
which every retriever passes to LanceDB with ``prefilter=True``.

Fields
------
* ``source_type``: ``paper`` (every PDF listed in your own corpus.yaml),
  ``law`` (meta kind ``law``), ``framework`` (meta kind ``framework``, ``standard`` or ``web``:
  NIST, ENISA, MITRE, OWASP).
* ``jurisdiction``: meta ``jurisdiction`` for official sources (EU, US, PT, intl); ``none`` for
  corpus PDFs.
* ``date`` (ISO ``YYYY-MM-DD``): for official sources, the adoption / publication date of the
  indexed version (``SOURCE_DATES`` below, from the document's own title page; MITRE ATLAS from its
  release date; ATT&CK for ICS, a living web KB, from the fetch date). For corpus PDFs, the file's
  last-modified date from corpus.yaml, which is a proxy, not a publication date.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..manifest import ROOT, Manifest

SOURCE_DATES = {
    "eu-ai-act": "2024-06-13",  # Regulation (EU) 2024/1689
    "eu-cer": "2022-12-14",  # Directive (EU) 2022/2557
    "eu-cra": "2024-10-23",  # Regulation (EU) 2024/2847
    "eu-cybersecurity-act": "2019-04-17",  # Regulation (EU) 2019/881
    "eu-gdpr": "2016-04-27",  # Regulation (EU) 2016/679
    "eu-machinery-reg": "2023-06-14",  # Regulation (EU) 2023/1230
    "eu-nis2": "2022-12-14",  # Directive (EU) 2022/2555
    "eu-nis2-ir-2024-2690": "2024-10-17",  # Implementing Regulation (EU) 2024/2690
    "enisa-nis2-tig": "2025-06-01",  # v1.0, June 2025 (month precision)
    "nist-ai-100-2e2025": "2025-03-24",
    "nist-ai-600-1": "2024-07-26",
    "nist-ai-rmf": "2023-01-26",
    "nist-csf-2": "2024-02-26",
    "nist-sp800-53r5": "2020-09-23",
    "nist-sp800-82r3": "2023-09-28",
    "owasp-llm-top10-2025": "2024-11-18",
    "pt-dl-125-2025": "2025-12-04",  # Decreto-Lei n.o 125/2025, de 4 de dezembro
    "pt-reg-756-2026": "2026-06-17",  # signature date in the text (16/17 June 2026)
}
TYPE_OF_KIND = {"law": "law", "framework": "framework", "standard": "framework", "web": "framework"}


@dataclass(frozen=True)
class DocMeta:
    doc_id: str
    group: str  # corpus folder group or source id; used to compress where clauses
    source_type: str
    jurisdiction: str
    date: str
    private: bool


@dataclass(frozen=True)
class Filter:
    """All fields optional; a set field means "one of"."""

    source_type: frozenset[str] | None = None
    jurisdiction: frozenset[str] | None = None
    date_from: str | None = None  # inclusive ISO date
    date_to: str | None = None  # inclusive ISO date
    public_only: bool = False
    doc_ids: frozenset[str] | None = None  # explicit doc restriction (e.g. the 68-doc subset)

    def empty(self) -> bool:
        return (self.source_type is None and self.jurisdiction is None and self.date_from is None
                and self.date_to is None and self.doc_ids is None)


def _sql_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


class Catalog:
    def __init__(self, docs: dict[str, DocMeta]):
        self.docs = docs
        self.groups: dict[str, list[str]] = {}
        for d in docs.values():
            self.groups.setdefault(d.group, []).append(d.doc_id)

    @classmethod
    def load(cls, doc_ids: list[str], root: Path = ROOT, manifest: Manifest | None = None) -> "Catalog":
        """``doc_ids``: every doc present in the index (e.g. the doc_ids of B.jsonl)."""
        m = manifest or Manifest.load(root)
        out = {}
        for d in doc_ids:
            if d.startswith("src-"):
                sid = m.source_id(d)
                meta = m.sources[sid]
                date = SOURCE_DATES.get(sid) or meta.get("release_date") or (meta.get("fetched_at") or "")[:10]
                out[d] = DocMeta(d, "src-" + sid, TYPE_OF_KIND.get(meta.get("kind"), "framework"),
                                 meta.get("jurisdiction") or "none", date, m.private(d))
            else:
                c = m.corpus[d]
                out[d] = DocMeta(d, c.get("folder_group") or "corpus", "paper", "none",
                                 str(c.get("modified") or "")[:10], m.private(d))
        return cls(out)

    def allowed(self, f: Filter) -> set[str]:
        keep = set()
        for d in self.docs.values():
            if f.doc_ids is not None and d.doc_id not in f.doc_ids:
                continue
            if f.source_type is not None and d.source_type not in f.source_type:
                continue
            if f.jurisdiction is not None and d.jurisdiction not in f.jurisdiction:
                continue
            if f.date_from is not None and not (d.date and d.date >= f.date_from):
                continue
            if f.date_to is not None and not (d.date and d.date <= f.date_to):
                continue
            if f.public_only and d.private:
                continue
            keep.add(d.doc_id)
        return keep

    def where(self, f: Filter | None) -> str | None:
        """Compile a filter to a LanceDB SQL predicate (None = no restriction)."""
        if f is None:
            return None
        parts = []
        if not f.empty():
            keep = self.allowed(Filter(f.source_type, f.jurisdiction, f.date_from, f.date_to, False, f.doc_ids))
            if not keep:
                return "false"
            ors, singles = [], []
            for g, ids in self.groups.items():
                inside = [i for i in ids if i in keep]
                if not inside:
                    continue
                # a whole multi-doc group whose ids share a unique prefix -> one LIKE
                prefix = g + "-"
                if (len(inside) == len(ids) > 1 and all(i.startswith(prefix) for i in ids)
                        and not any(o.startswith(prefix) for o in self.docs if o not in ids)):
                    ors.append(f"doc_id LIKE {_sql_str(prefix + '%')}")
                else:
                    singles += inside
            if singles:
                ors.append(f"doc_id IN ({', '.join(_sql_str(i) for i in sorted(singles))})")
            parts.append("(" + " OR ".join(ors) + ")")
        if f.public_only:
            parts.append("private = false")
        return " AND ".join(parts) if parts else None
