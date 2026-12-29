"""Language of a question (English or Portuguese) and the hand-made synonym list."""

from __future__ import annotations

import json
import re
from pathlib import Path

SYNONYMS = Path(__file__).resolve().parent / "synonyms.json"

# Function words that belong to one of the two languages only (so "do", "no", "a", "as" are left out).
PT_WORDS = frozenset("de da dos das que para uma um em por com qual quais quanto quantos quantas quando "
                     "é são ao aos pela pelo na nas nos se ou os e o não ser tem têm como sobre".split())
EN_WORDS = frozenset("the of to is are how what which when who does did in for by under and or we our "
                     "an must can long many much if with on be".split())


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def language(question: str) -> str:
    w = words(question)
    return "pt" if sum(x in PT_WORDS for x in w) > sum(x in EN_WORDS for x in w) else "en"


def load_synonyms(path: Path = SYNONYMS) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def expand(question: str, synonyms: dict, lang: str | None = None) -> str:
    """The question plus the defined terms whose everyday triggers it contains (whole words)."""
    text = " " + " ".join(words(question)) + " "
    added = []
    for entry in synonyms[lang or language(question)]:
        if entry["add"] not in added and any(f" {' '.join(words(t))} " in text for t in entry["when"]):
            added.append(entry["add"])
    return " ".join([question, *added])
