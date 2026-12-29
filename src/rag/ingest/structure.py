"""Text cleaning and structure detection shared by the PDF and HTML parsers."""

from __future__ import annotations

import re
from collections import Counter

from .model import Block

# Legal structure (EUR-Lex style)
# EN "Article 21", PT "Artigo 21.º"
ARTICLE_RE = re.compile(r"^(?:Article|Artigo)\s+(\d+[a-z]?)(?:\.\s?[º°o])?\s*(?:-[A-Z])?\s*$")
# "ANNEX I", "ANEXO II", or a bare "ANNEX" when a document has a single annex
ANNEX_RE = re.compile(r"^(?:ANNEX|ANEXO)(?:\s+([IVXLC]+|\d+))?\s*$")

# Control / technique identifiers
CONTROL_PATTERNS = [
    re.compile(r"\b(?:GV|ID|PR|DE|RS|RC)\.[A-Z]{2}(?:-\d{2})?\b"),  # NIST CSF 2.0
    re.compile(r"(?<![.\w])(?:AC|AT|AU|CA|CM|CP|IA|IR|MA|MP|PE|PL|PM|PS|PT|RA|SA|SC|SI|SR)-\d{1,2}(?:\(\d{1,2}\))?(?=[\s,.;:)]|$)"),  # SP 800-53
    re.compile(r"\bT0\d{3}\b"),  # MITRE ATT&CK for ICS
    re.compile(r"\bAML\.T\d{4}(?:\.\d{3})?\b"),  # MITRE ATLAS
    re.compile(r"\bLLM(?:0[1-9]|10)(?::2025)?\b"),  # OWASP LLM Top 10
]

# "3.2 Title", "IV. TITLE", "B. Title"; plain numbers limited to two digits so years ("2020 IEEE ...") do not match
NUMBERED_HEADING_RE = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVX]+\.|[A-Z]\.)\s+[A-Z][^.!?]{1,100}$")
HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")
DIGITS_RE = re.compile(r"\d+")


def find_control_ids(text: str) -> list[str]:
    found: list[str] = []
    for pat in CONTROL_PATTERNS:
        for m in pat.findall(text):
            if m not in found:
                found.append(m)
    return found


def normalise_ws(text: str) -> str:
    text = text.replace("­", "")  # soft hyphen
    text = HYPHEN_BREAK_RE.sub(lambda m: m.group(1) + m.group(2) if m.group(2).islower() else m.group(0), text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def repeated_lines(pages: list[list[str]], min_share: float = 0.5, min_pages: int = 4) -> set[str]:
    """Lines (digits masked) that appear on many pages: running headers and footers."""
    if len(pages) < min_pages:
        return set()
    counts: Counter[str] = Counter()
    for lines in pages:
        keys = {DIGITS_RE.sub("#", ln.strip()) for ln in lines if ln.strip()}
        counts.update(keys)
    limit = max(min_pages, int(len(pages) * min_share))
    return {k for k, c in counts.items() if c >= limit and len(k) < 150}


def is_repeated(line: str, repeated: set[str]) -> bool:
    return DIGITS_RE.sub("#", line.strip()) in repeated


def annotate(blocks: list[Block]) -> list[Block]:
    """Fill heading_path, article, annex and control ids by walking blocks in order."""
    heading_path: list[str] = []
    article: str | None = None
    annex: str | None = None
    for b in blocks:
        first = b.text.split("\n", 1)[0].strip()
        if m := ARTICLE_RE.match(first):
            article, annex = m.group(1), None
            b.is_heading = True
        elif m := ANNEX_RE.match(first):
            annex, article = m.group(1) or "single", None
            b.is_heading = True
        if b.is_heading:
            level = heading_level(first)
            heading_path = heading_path[: level - 1] + [first[:120]]
            b.heading_path = list(heading_path)
        else:
            b.heading_path = list(heading_path)
        b.article = article
        b.annex = annex
        b.control_ids = find_control_ids(b.text)
    return blocks


def heading_level(line: str) -> int:
    if ARTICLE_RE.match(line) or ANNEX_RE.match(line):
        return 1
    m = re.match(r"^(\d+(?:\.\d+)*)", line)
    if m:
        return min(m.group(1).rstrip(".").count(".") + 1, 4)
    if re.match(r"^[IVX]+\.\s", line):
        return 1
    if re.match(r"^[A-Z]\.\s", line):
        return 2
    return 1
