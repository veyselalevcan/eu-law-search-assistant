"""Answer output: a JSON-ready dict and a markdown rendering.

Markdown: the answer as a callout, ``[S#]`` markers turned into markdown footnotes ``[^n]`` (only
cited sources are numbered, in order of first use), and one footnote per cited chunk with document
title, page and a clickable link (local PDF opened at the page, or the public URL).
"""

from __future__ import annotations

import re

from .citations import CITE_RE, AnswerCheck, cited_labels, is_refusal
from .context import DocIndex
from .prompt import NOT_FOUND, Source


def citation_list(answer: str, sources: list[Source], docs: DocIndex) -> list[dict]:
    """Cited sources in order of first use, with document name, page and link."""
    by_label = {s.label: s for s in sources}
    order: list[str] = []
    for lab in cited_labels(answer):
        if lab in by_label and lab not in order:
            order.append(lab)
    out = []
    for n, lab in enumerate(order, 1):
        s = by_label[lab]
        d = docs.get(s.doc_id)
        out.append({"n": n, "label": lab, "chunk_id": s.chunk_id, "doc_id": s.doc_id, "title": d.title,
                    "page_start": s.page_start, "page_end": s.page_end, "link": d.link(s.page_start),
                    "url": d.url, "private": s.private})
    return out


def _page(c: dict) -> str:
    ps, pe = c.get("page_start"), c.get("page_end")
    if not ps:
        return ""
    return f", pp. {ps}-{pe}" if pe and pe != ps else f", p. {ps}"


def to_markdown(question: str, answer: str, citations: list[dict], check: AnswerCheck | None = None) -> str:
    num = {c["label"]: c["n"] for c in citations}

    def repl(m: re.Match) -> str:
        labs = cited_labels(m.group(0))
        return "".join(f"[^{num[l]}]" if l in num else f"[{l}?]" for l in labs)

    body = NOT_FOUND if is_refusal(answer) else CITE_RE.sub(repl, answer.strip())
    lines = [f"> [!question] {question.strip()}", ">", *[f"> {l}" if l else ">" for l in body.splitlines()], ""]
    for c in citations:
        title = c["title"].replace("[", "(").replace("]", ")")
        priv = " (private)" if c.get("private") else ""
        lines.append(f"[^{c['n']}]: [{title}{_page(c)}]({c['link'].replace(' ', '%20')}){priv} `{c['chunk_id']}`")
    if check is not None and not check.refused:
        s = check.summary()
        flags = []
        if s["uncited_claims"]:
            flags.append(f"{s['uncited_claims']} uncited sentence(s)")
        if s["invalid_citations"]:
            flags.append(f"{s['invalid_citations']} invalid citation(s)")
        weak = s["lex_checked"] - s["lex_ok"]
        if weak:
            flags.append(f"{weak} sentence(s) with weak lexical support")
        if flags:
            lines += ["", "> [!warning] Citation check: " + "; ".join(flags)]
    return "\n".join(lines).rstrip() + "\n"
