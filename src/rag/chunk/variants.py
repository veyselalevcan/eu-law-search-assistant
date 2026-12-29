"""Chunking variants A (fixed), B (structure-aware recursive) and C (parent/child).

"""

from __future__ import annotations

from .base import (MAX_TOKENS, Chunk, DocView, Span, hard_split, pack, section_path_of, sections,
                   sentence_spans, split_units)


def chunk_fixed(view: DocView, size: int = MAX_TOKENS, overlap: int = 64) -> list[Chunk]:
    """A: sliding window of ``size`` tokens with ``overlap`` tokens shared between neighbours.

    Ignores structure on purpose; text is sliced at token offsets, so it may start mid-word.
    """
    n = len(view.tok_start)
    if n == 0:
        return []
    step = size - overlap
    out, i = [], 0
    while True:
        j = min(i + size, n)
        out.append(view.make_chunk("A", len(out), view.tok_start[i], view.tok_end[j - 1]))
        if j == n:
            break
        i += step
    return out


def chunk_recursive(view: DocView, max_tokens: int = MAX_TOKENS) -> list[Chunk]:
    """B: one chunk per section if it fits (legal articles stay whole), else blocks, then sentences.

    Groups never cross a section boundary (heading path + article + annex).
    """
    out: list[Chunk] = []
    for sec in sections(view):
        path = section_path_of(view, sec)
        for group in pack(split_units(view, sec, max_tokens), max_tokens):
            out.append(view.make_chunk("B", len(out), group[0].start, group[-1].end, section_path=path))
    return out


def _parent_groups(view: DocView, lo: int, hi: int) -> list[list[list[int]]]:
    """Group sections into parents of ~lo..hi tokens.

    Small neighbouring sections are merged only when they share the top-level heading
    (same chapter / same article), so a parent never mixes two legal articles.
    """
    secs = sections(view)
    tok = [sum(view.block_span(b).n_tokens for b in s) for s in secs]
    top = [tuple(view.blocks[s[-1]].heading_path[:1]) + (view.blocks[s[-1]].article,) for s in secs]
    groups: list[list[list[int]]] = []
    cur: list[list[int]] = []
    n = 0
    for s, t, k in zip(secs, tok, top):
        if cur and (n >= lo or n + t > hi or k != cur_key):
            groups.append(cur)
            cur, n = [], 0
        if not cur:
            cur_key = k
        cur.append(s)
        n += t
    if cur:
        groups.append(cur)
    return groups


def chunk_parent_child(view: DocView, child_tokens: int = 256, parent_lo: int = 512,
                       parent_hi: int = 1024) -> tuple[list[Chunk], list[Chunk]]:
    """C: parents of 512-1024 tokens (section-based); children of <=256 tokens point to them.

    A section larger than ``parent_hi`` is split into several parents of balanced size.
    Children are split inside each section, so they do not cross section boundaries either.
    """
    parents: list[Chunk] = []
    children: list[Chunk] = []
    for group in _parent_groups(view, parent_lo, parent_hi):
        # parent spans: whole group if it fits, else split the (single, large) sections
        units: list[Span] = []
        for sec in group:
            units.extend(split_units(view, sec, parent_hi))
        total = sum(u.n_tokens for u in units)
        if total <= parent_hi:
            parent_spans = [units]
        else:
            k = -(-total // parent_hi)  # number of parents, balanced target size
            target = min(parent_hi, -(-total // k))
            parent_spans = _pack_target(units, target, parent_hi)
        for pspan in parent_spans:
            p_path = list(view.blocks[pspan[-1].block].heading_path)
            parent = view.make_chunk("Cp", len(parents), pspan[0].start, pspan[-1].end, section_path=p_path)
            parents.append(parent)
            # children: split by section inside this parent span
            by_sec: list[list[Span]] = []
            for u in pspan:
                if by_sec and view.section_key(by_sec[-1][-1].block) == view.section_key(u.block):
                    by_sec[-1].append(u)
                else:
                    by_sec.append([u])
            for su in by_sec:
                small: list[Span] = []
                for u in su:
                    if u.n_tokens <= child_tokens:
                        small.append(u)
                    else:
                        small.extend(_resplit(view, u, child_tokens))
                path = list(view.blocks[su[-1].block].heading_path)
                for g in pack(small, child_tokens):
                    children.append(view.make_chunk("C", len(children), g[0].start, g[-1].end,
                                                    section_path=path, parent_id=parent.chunk_id))
    return children, parents


def _pack_target(units: list[Span], target: int, hard_max: int) -> list[list[Span]]:
    groups, cur, n = [], [], 0
    for u in units:
        if cur and (n >= target or n + u.n_tokens > hard_max):
            groups.append(cur)
            cur, n = [], 0
        cur.append(u)
        n += u.n_tokens
    if cur:
        groups.append(cur)
    return groups


def _resplit(view: DocView, span: Span, max_tokens: int) -> list[Span]:
    """Split one unit (a block or part of one) into sentences, then token windows."""
    rel = view.text[span.start : span.end]
    out: list[Span] = []
    for s, e in sentence_spans(rel):
        sp = Span(span.start + s, span.start + e, span.block, view.tokens_in(span.start + s, span.start + e))
        out.extend([sp] if sp.n_tokens <= max_tokens else hard_split(view, sp, max_tokens))
    return out
