"""Pre-retrieval sanity metric: does each eval quote sit fully inside one chunk?"""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")


def norm(text: str) -> str:
    """NFKC, fold quotes/dashes, drop soft hyphens, collapse whitespace, lowercase."""
    t = unicodedata.normalize("NFKC", text).replace("­", "")
    t = t.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                                   "\u2013": "-", "\u2014": "-", "\u2010": "-", "\u2011": "-"}))
    return _WS.sub(" ", t).strip().lower()


def quote_coverage(quotes: list[dict], chunks_by_doc: dict[str, list[str]],
                   doc_text: dict[str, str]) -> dict:
    """quotes: [{doc_id, quote}]; chunks_by_doc: doc_id -> normalised chunk texts.

    Returns counts for: quote findable in the document at all (ceiling), quote inside a
    single chunk, and the subset of findable quotes covered.
    """
    findable = inside = 0
    missing_docs = 0
    per: list[dict] = []
    for q in quotes:
        nq = norm(q["quote"])
        dt = doc_text.get(q["doc_id"])
        if dt is None:
            missing_docs += 1
            per.append({**q, "findable": False, "inside": False})
            continue
        f = nq in dt
        i = f and any(nq in c for c in chunks_by_doc.get(q["doc_id"], []))
        findable += f
        inside += i
        per.append({**q, "findable": f, "inside": i})
    return {"quotes": len(quotes), "findable": findable, "inside": inside,
            "missing_docs": missing_docs, "per_quote": per}


def colocation(quotes: list[dict], chunks_by_doc: dict[str, list[str]]) -> dict:
    """For questions citing the same doc more than once: are all those quotes in one chunk?"""
    groups: dict[tuple, list[str]] = {}
    for q in quotes:
        groups.setdefault((q["qid"], q["doc_id"]), []).append(norm(q["quote"]))
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    hit = sum(any(all(x in c for x in v) for c in chunks_by_doc.get(k[1], [])) for k, v in multi.items())
    return {"multi_quote_groups": len(multi), "colocated": hit}
