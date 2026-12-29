"""Run the search methods on your own questions and count which ones find the right passage.

Question file: one JSON object per line,
    {"question": "...", "sources": [{"doc_id": "src-eu-cra", "quote": "exact words of the law"}],
     "match": "any", "clause": "name shared by questions about the same clause"}
``match`` ("any" or "all" of the sources) and ``clause`` are optional.

A method finds a question if the quote is inside one of the passages that would go to the answer
model: 20 candidates, reranked on the original question, at most 10 passages and 2500 tokens.

Usage: uv run python study/run_study.py QUESTIONS.jsonl --out results.csv [--methods plain free rewrite]
The rewrite methods send each question to a cloud model through the Antigravity CLI.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from rag.api import PUBLIC_ONLY, default_client, home, open_table
from rag.generate.context import budget_cut, rerank_from_cache
from rag.retrieve.methods import METHODS, NEEDS_REWRITE, Searcher
from rag.retrieve.rerank import OnnxReranker, ScoreCache
from rag.retrieve.rewrite import rewrite_question

from stats import compare

MAX_PASSAGES, MAX_TOKENS = 10, 2500


def found(rows: list[dict], sources: list[dict], match: str) -> bool:
    hits = [any(r["doc_id"] == s["doc_id"] and " ".join(s["quote"].split()) in " ".join(r["text"].split())
                for r in rows) for s in sources]
    return all(hits) if match == "all" else any(hits)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=["plain", "free"])
    ap.add_argument("-c", "--collection", default="default")
    a = ap.parse_args()

    base = home(a.collection)
    searcher = Searcher(open_table(a.collection), base / "data", PUBLIC_ONLY)
    client = default_client(a.collection)
    (base / "data" / "cache").mkdir(parents=True, exist_ok=True)
    cache = ScoreCache(base / "data" / "cache" / "rerank.sqlite")
    model = OnnxReranker(threads=2, batch=4)
    lines = [line for line in a.questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = []
    for n, line in enumerate(lines, 1):
        item = json.loads(line)
        q = item["question"]
        rewrite = rewrite_question(q, client) if set(a.methods) & set(NEEDS_REWRITE) else None
        row = {"id": f"q-{n:03d}", "clause": item.get("clause") or f"q-{n:03d}"}
        for method in a.methods:
            rows = searcher.candidates(method, q, rewrite)
            name = method.replace("-", "_")
            row[f"in_candidates_{name}"] = int(found(rows, item["sources"], item.get("match", "any")))
            logits = cache.rerank(model, q, [(r["text_hash"], r["text"]) for r in rows], "study", row["id"])
            ranked = rerank_from_cache(rows, {r["text_hash"]: v for r, v in zip(rows, logits)})[0]
            context = budget_cut(ranked, MAX_PASSAGES, MAX_TOKENS)
            row[f"found_{name}"] = int(found(context, item["sources"], item.get("match", "any")))
        out.append(row)
        print(f"{n}/{len(lines)}", file=sys.stderr)

    with a.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    names = [m.replace("-", "_") for m in a.methods]
    for name in names:
        print(f"{name}: missed {sum(not r[f'found_{name}'] for r in out)} of {len(out)}")
    for other in names[1:]:
        c = compare(out, other, names[0])
        print(f"{other} against {names[0]}: {c['gains']} gains, {c['losses']} losses, McNemar p={c['mcnemar_p']:.2g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
