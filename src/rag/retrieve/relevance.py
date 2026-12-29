"""Relevance of a retrieved text to a gold quote.

Rule:
  A retrieved chunk is relevant to a gold source ``{doc_id, quote}`` if it comes from that doc_id
  and either
  (a) the normalised quote is a substring of the normalised chunk text, or
  (b) at least ``MIN_COVER`` (60%) of the quote's word tokens appear in the chunk *in order*, counted
      as the matching blocks of ``difflib.SequenceMatcher`` between the quote's and the chunk's
      token lists, keeping only blocks of >= ``MIN_RUN`` (3) consecutive tokens.
  (b) lets a quote that was split across two adjacent chunks count for the chunk that holds most of
  it. The in-order, >=3-token-run requirement stops scattered common words ("the", "of") from adding
  up to 60%. A quote split exactly in half counts in neither chunk.

Normalisation is ``rag.chunk.coverage.norm`` (NFKC, quote/dash folding, soft hyphens dropped,
whitespace collapsed, lowercased); tokens are ``\\w+`` runs of the normalised text.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache

from ..chunk.coverage import norm

MIN_COVER = 0.6
MIN_RUN = 3
_TOK = re.compile(r"\w+")


@lru_cache(maxsize=200_000)
def _norm(text: str) -> str:
    return norm(text)


@lru_cache(maxsize=200_000)
def tokens(text: str) -> tuple[str, ...]:
    return tuple(_TOK.findall(_norm(text)))


def quote_cover(quote: str, text: str) -> float:
    """Fraction of the quote's tokens found in ``text`` (1.0 for a normalised substring)."""
    nq, nt = _norm(quote), _norm(text)
    if nq and nq in nt:
        return 1.0
    qt, tt = tokens(quote), tokens(text)
    if not qt or not tt:
        return 0.0
    run = min(MIN_RUN, len(qt))
    sm = SequenceMatcher(None, qt, tt, autojunk=False)
    got = sum(b.size for b in sm.get_matching_blocks() if b.size >= run)
    return got / len(qt)


def is_relevant(doc_id: str, text: str, gold: dict, min_cover: float = MIN_COVER) -> bool:
    return doc_id == gold["doc_id"] and quote_cover(gold["quote"], text) >= min_cover


def covered(doc_id: str, text: str, golds: list[dict]) -> list[int]:
    """Indices of the gold sources this retrieved text is relevant to."""
    return [i for i, g in enumerate(golds) if is_relevant(doc_id, text, g)]
