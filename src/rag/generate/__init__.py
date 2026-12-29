"""Grounded generation with per-sentence citations via the Antigravity CLI (agy)."""

from .agy import AgyClient, AgyError, AgyResult, QuotaError, cache_key, parse_output
from .citations import AnswerCheck, SentenceCheck, check_answer, cited_labels, is_refusal, split_sentences
from .context import DocIndex, DocInfo
from .pipeline import answer
from .prompt import INSTRUCTIONS, NOT_FOUND, PROMPT_VERSION, Source, build_prompt, label_sources
from .render import citation_list, to_markdown

__all__ = ["AgyClient", "AgyError", "AgyResult", "QuotaError", "cache_key", "parse_output", "AnswerCheck",
           "SentenceCheck", "check_answer", "cited_labels", "is_refusal", "split_sentences", "DocIndex", "DocInfo",
           "answer", "INSTRUCTIONS", "NOT_FOUND", "PROMPT_VERSION", "Source", "build_prompt",
           "label_sources", "citation_list", "to_markdown"]
