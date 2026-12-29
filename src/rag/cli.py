"""Command line: ``rag index``, ``rag search``, ``rag ask``, ``rag eval``."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

from .manifest import ROOT
from .retrieve.methods import METHODS


def _index(a) -> int:
    from .build import index_corpus, index_folder

    if a.docs is None and a.collection != "default":
        raise ValueError("give the folder to index with --docs")
    st = index_folder(a.docs, a.collection, private=not a.public) if a.docs else index_corpus()
    print(f"{st.docs} documents, {st.chunks} chunks ({st.docs_new} new, {st.docs_changed} changed, "
          f"{st.docs_removed} removed, {st.docs_unchanged} unchanged) in {st.total_s:.1f} s")
    return 0


def _opts(a) -> dict:
    return {"mode": "fast" if a.fast else "rerank", "collection": a.collection, "public_only": a.public_only,
            "method": a.method}


def _search(a) -> int:
    from .api import retrieve

    hits = retrieve(a.question, a.k, **_opts(a))
    if a.json:
        print(json.dumps(hits, ensure_ascii=False, indent=1))
        return 0
    for h in hits:
        page = f", p. {h['page_start']}" if h["page_start"] else ""
        print(f"{h['rank']}. [{h['score']:.2f}] {h['title']}{page}\n   {' '.join(h['text'].split())[:200]}")
    if not hits:
        print("No matching text.")
    return 0


def _ask(a) -> int:
    from .api import ask

    out = ask(a.question, **_opts(a))
    print(json.dumps(out, ensure_ascii=False, indent=1) if a.json else out["markdown"])
    return 0


def evaluate(questions: list[dict], k: int, **opts) -> dict:
    """Retrieval scores over the questions that have gold sources ({doc_id, quote})."""
    from .api import retrieve
    from .retrieve import covered, mrr_at, ndcg_at, recall_at

    qs = [q for q in questions if q.get("sources")]
    if not qs:
        raise ValueError("no question has gold sources")
    rec, mrr, ndcg = [], [], []
    for q in qs:
        hits = retrieve(q["question"], k, **opts)
        cov = [set(covered(h["doc_id"], h["text"], q["sources"])) for h in hits]
        rec.append(recall_at(cov, len(q["sources"]), k))
        mrr.append(mrr_at(cov, k))
        ndcg.append(ndcg_at(cov, len(q["sources"]), k))
    n = len(qs)
    return {"questions": n, "k": k, "recall": sum(rec) / n, "mrr": sum(mrr) / n, "ndcg": sum(ndcg) / n}


def _eval(a) -> int:
    path = a.questions
    if not path.exists():
        raise ValueError(f"no question file at {path}")
    qs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    t0 = time.perf_counter()
    r = evaluate(qs, a.k, **_opts(a))
    print(f"{r['questions']} questions: recall@{a.k} {r['recall']:.3f}, MRR@{a.k} {r['mrr']:.3f}, "
          f"nDCG@{a.k} {r['ndcg']:.3f} ({time.perf_counter() - t0:.1f} s)")
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rag", description="Ask questions about your own documents and get cited answers.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    coll = argparse.ArgumentParser(add_help=False)
    coll.add_argument("-c", "--collection", default="default", help="index to use (default: the public corpus of sources.yaml)")
    search = argparse.ArgumentParser(add_help=False, parents=[coll])
    search.add_argument("--fast", action="store_true", help="keyword search only, no reranker")
    search.add_argument("--method", choices=METHODS, default="plain",
                        help="how the 20 candidates are picked; the rewrite methods send the question "
                             "to a cloud model (default: plain)")
    search.add_argument("--public-only", action="store_true", help="leave out documents marked private")

    p = sub.add_parser("index", parents=[coll], help="build or update an index")
    p.add_argument("--docs", type=Path, help="folder of PDF and HTML files")
    p.add_argument("--public", action="store_true", help="mark the documents in --docs as public (default: private)")
    p.set_defaults(run=_index)
    p = sub.add_parser("search", parents=[search], help="show the best matching passages (local only)")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=_search)
    p = sub.add_parser("ask", parents=[search], help="answer a question with citations (sends passages to a cloud model)")
    p.add_argument("question")
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=_ask)
    p = sub.add_parser("eval", parents=[search], help="measure retrieval on a question file")
    p.add_argument("--questions", type=Path, required=True,
                   help="JSON lines: {\"question\": ..., \"sources\": [{\"doc_id\": ..., \"quote\": ...}]}")
    p.add_argument("-k", type=int, default=10)
    p.set_defaults(run=_eval)
    return ap


def main(argv: list[str] | None = None) -> int:
    for v in ("LANCE_LOG", "LANCEDB_LOG"):  # read when lancedb is imported; hides its per-query notices
        os.environ.setdefault(v, "error")
    warnings.filterwarnings("ignore", message="SOCKS support")
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    a = parser().parse_args(argv)
    from .api import NoIndexError
    from .generate.agy import AgyError

    try:
        return a.run(a)
    except (ValueError, NoIndexError, AgyError, FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"rag: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
