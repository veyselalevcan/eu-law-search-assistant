"""The bge-small-en-v1.5 WordPiece tokenizer, shared by every chunking variant and the embedding step.

Token counts exclude [CLS]/[SEP]. The chunk cap is 510 content tokens so that a chunk plus
the two special tokens fits the model's 512-token window exactly.
"""

from __future__ import annotations

from functools import lru_cache

from tokenizers import Tokenizer

MODEL_ID = "BAAI/bge-small-en-v1.5"
MODEL_MAX = 512
SPECIAL = 2  # [CLS] + [SEP]


def model_file(name: str) -> str:
    from huggingface_hub import hf_hub_download

    try:  # cache first, so tests and reruns work offline
        return hf_hub_download(MODEL_ID, name, local_files_only=True)
    except Exception:
        return hf_hub_download(MODEL_ID, name)


@lru_cache(maxsize=1)
def get_tokenizer() -> Tokenizer:
    tok = Tokenizer.from_file(model_file("tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return tok


def token_offsets(texts: list[str]) -> list[list[tuple[int, int]]]:
    """Character offsets of every content token, one list per input text."""
    encs = get_tokenizer().encode_batch(texts, add_special_tokens=False)
    return [list(e.offsets) for e in encs]


def count_tokens(texts: list[str]) -> list[int]:
    encs = get_tokenizer().encode_batch(texts, add_special_tokens=False)
    return [len(e.ids) for e in encs]
