"""Recompute every published count and p value from the files in study/results.

Usage: uv run python study/recompute.py          print the numbers
       uv run python study/recompute.py --check  also compare them with the published ones
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from stats import compare, interval, mcnemar_two_sided

RESULTS = Path(__file__).resolve().parent / "results"
SETS = {"GDPR questions": "gdpr-questions.csv", "new law questions": "new-law-questions.csv"}
METHODS = {"plain": "plain keyword search", "free": "best free search", "rewrite": "rewrite",
           "rewrite_free": "rewrite with free search"}
PAIRS = [("rewrite", "free"), ("rewrite", "plain"), ("rewrite_free", "free"), ("rewrite_free", "plain"),
         ("free", "plain")]
# Published, per set: per method (missed, of those not among the candidates); per comparison
# (gains, losses, difference, interval, clauses better / worse / equal); the two p values of
# the rewrite against the best free search.
PUBLISHED = {
    "GDPR questions": {
        "methods": {"plain": (58, 58), "free": (50, 49), "rewrite": (15, 4), "rewrite_free": (18, 1)},
        "pairs": [(35, 0, 46.7, (37.3, 46.7), (22, 0, 22)), (43, 0, 57.3, (47.9, 57.3), (26, 0, 18)),
                  (33, 1, 42.7, (31.5, 45.2), (22, 0, 22)), (41, 1, 53.3, (41.9, 55.9), (26, 0, 18)),
                  (10, 2, 10.7, (0.5, 15.3), (8, 2, 34))],
        "p": ("2.9e-11", "1e-05"),
        # per first search: (missed, calls, saved, wrongly left alone)
        "triggered": {"plain": (18, 64, 11, 3), "free": (35, 19, 56, 20)},
    },
    "new law questions": {
        "methods": {"plain": (62, 60), "free": (55, 50), "rewrite": (23, 12), "rewrite_free": (27, 9)},
        "pairs": [(33, 1, 32.7, (24.1, 34.6), (33, 1, 63)), (39, 0, 39.8, (32.6, 39.8), (39, 0, 58)),
                  (28, 0, 28.6, (21.5, 28.6), (28, 0, 69)), (36, 1, 35.7, (27.0, 37.7), (36, 1, 60)),
                  (9, 2, 7.1, (-0.4, 10.7), (9, 2, 86))],
        "p": ("2e-09", "1e-05"),
    },
}
TRIGGERS = (("plain", "rewrite_asked_after_plain"), ("free", "rewrite_asked_after_free"))


def load(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def missed(rows: list[dict], method: str) -> int:
    return sum(not int(r[f"found_{method}"]) for r in rows)


def breakdown(rows: list[dict]) -> None:
    groups = {f"law: {law}": [r for r in rows if r["law"] == law] for law in dict.fromkeys(r["law"] for r in rows)}
    groups |= {
        "Portuguese": [r for r in rows if r["language"] == "pt"],
        "English": [r for r in rows if r["language"] == "en"],
        "written by a person": [r for r in rows if r["written_by"] == "person"],
        "written by a model": [r for r in rows if r["written_by"] == "model"],
        "label unsure": [r for r in rows if r["label_unsure"] == "1"],
    }
    print("\n  group (questions): missed by plain / free / rewrite / rewrite with free; rewrite against free")
    for name, part in groups.items():
        if part:
            c = compare(part, "rewrite", "free")
            counts = " / ".join(str(missed(part, m)) for m in METHODS)
            print(f"    {name} ({len(part)}): {counts}; {c['gains']} gains, {c['losses']} losses")


def trial(rows: list[dict], first: str, column: str) -> tuple[list[dict], tuple[int, int, int, int]]:
    """Outcomes when the rewrite is asked only if ``column`` says so, and the four published counts."""
    out = [{"clause": r["clause"], "found_triggered": r["found_rewrite"] if r[column] == "1" else r[f"found_{first}"],
            "found_rewrite": r["found_rewrite"], "found_first": r[f"found_{first}"]} for r in rows]
    calls = sum(r[column] == "1" for r in rows)
    wrong = sum(r[column] == "0" and r["found_rewrite"] == "1" and r[f"found_{first}"] == "0" for r in rows)
    return out, (missed(out, "triggered"), calls, len(rows) - calls, wrong)


def triggered(rows: list[dict]) -> None:
    print("\n  rewrite asked only when the first search looks weak")
    for first, column in TRIGGERS:
        out, (miss, calls, saved, wrong) = trial(rows, first, column)
        print(f"    after {METHODS[first]}: missed {miss}, rewrite calls {calls}, saved {saved}, "
              f"wrongly left alone {wrong}")
        for other, label in (("rewrite", "always rewriting"), ("first", "never rewriting")):
            c = compare(out, "triggered", other)
            print(f"      against {label}: {c['gains']} gains, {c['losses']} losses, "
                  f"two-sided McNemar p={mcnemar_two_sided(c['gains'], c['losses']):.2g}")


def report(title: str, rows: list[dict]) -> None:
    n = len(rows)
    print(f"\n{title}: {n} questions, {len({r['clause'] for r in rows})} clauses, "
          f"{sum(r['label_unsure'] == '1' for r in rows)} unsure labels, "
          f"{sum(r['written_by'] == 'model' for r in rows)} written by a model, "
          f"{sum(r['label_checked_by'] == 'person' for r in rows)} labels read by a person")
    print("  method: missed (share, exact 95% interval); not among the 20 candidates / lost after reranking")
    for m, label in METHODS.items():
        k = missed(rows, m)
        low, high = interval(k, n)
        absent = sum(r[f"in_candidates_{m}"] == "0" for r in rows)
        print(f"    {label}: {k} ({100 * k / n:.1f}%, {low} to {high}); {absent} / {k - absent}")
    for a, b in PAIRS:
        c = compare(rows, a, b)
        low, high = c["difference_interval"]
        print(f"  {METHODS[a]} against {METHODS[b]}: {c['gains']} gains, {c['losses']} losses, "
              f"difference {c['difference']} points ({low} to {high}), clauses better/worse/equal "
              f"{'/'.join(map(str, c['clauses']))}, McNemar p={c['mcnemar_p']:.2g}, sign flip p={c['sign_flip_p']:.2g}")


def check() -> int:
    bad = 0
    for title, want in PUBLISHED.items():
        rows = load(SETS[title])
        wrong = []
        for m, counts in want["methods"].items():
            got = (missed(rows, m), sum(r[f"in_candidates_{m}"] == "0" for r in rows))
            if got != counts:
                wrong.append(f"{m}: {got}")
        for (a, b), pair in zip(PAIRS, want["pairs"]):
            c = compare(rows, a, b)
            got = (c["gains"], c["losses"], c["difference"], c["difference_interval"], c["clauses"])
            if got != pair:
                wrong.append(f"{a} against {b}: {got}")
        c = compare(rows, "rewrite", "free")
        got = (f"{c['mcnemar_p']:.2g}", f"{c['sign_flip_p']:.2g}")
        if got != want["p"]:
            wrong.append(f"p values: {got}")
        for first, column in TRIGGERS:
            if "triggered" in want and trial(rows, first, column)[1] != want["triggered"][first]:
                wrong.append(f"triggered after {first}: {trial(rows, first, column)[1]}")
        bad += bool(wrong)
        print(f"check {title}: {'matches' if not wrong else 'DIFFERS ' + '; '.join(wrong)}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for title, name in SETS.items():
        rows = load(name)
        report(title, rows)
        if "rewrite_asked_after_plain" in rows[0]:
            triggered(rows)
        else:
            breakdown(rows)
    return check() if a.check else 0


if __name__ == "__main__":
    sys.exit(main())
