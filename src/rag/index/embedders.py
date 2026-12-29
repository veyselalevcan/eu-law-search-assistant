"""Text embedders for indexing and querying. CPU only, ONNX Runtime, no torch.

Every embedder returns L2-normalised float32 vectors, so cosine similarity = dot product.
Passages and queries are embedded separately because the models expect different prefixes.
``calls`` counts the texts actually sent through the model; the indexer uses it to prove that a
re-run on an unchanged corpus embeds nothing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int
    calls: int

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_queries(self, texts: list[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class Spec:
    name: str
    repo: str
    model_file: str
    tokenizer_file: str
    pooling: str  # "cls" (bge) or "mean" (e5)
    query_prefix: str
    passage_prefix: str
    dim: int = 384
    max_len: int = 512  # including special tokens


SPECS: dict[str, Spec] = {
    "bge-small": Spec("bge-small", "BAAI/bge-small-en-v1.5", "onnx/model.onnx", "tokenizer.json", "cls",
                      "Represent this sentence for searching relevant passages: ", ""),
    "e5-small-v2": Spec("e5-small-v2", "intfloat/e5-small-v2", "model.onnx", "tokenizer.json", "mean",
                        "query: ", "passage: "),
    "me5-small": Spec("me5-small", "intfloat/multilingual-e5-small", "onnx/model.onnx", "tokenizer.json", "mean",
                      "query: ", "passage: "),
}


def hf_file(repo: str, name: str) -> str:
    from huggingface_hub import hf_hub_download

    try:  # cache first, so tests and reruns work offline
        return hf_hub_download(repo, name, local_files_only=True)
    except Exception:
        return hf_hub_download(repo, name)


class OnnxEmbedder:
    """Transformer encoder exported to ONNX. The session is created on first use, so a fully
    cached indexing run never loads the model."""

    def __init__(self, spec: Spec | str, threads: int | None = None, batch: int = 16):
        self.spec = SPECS[spec] if isinstance(spec, str) else spec
        self.name, self.dim = self.spec.name, self.spec.dim
        self.threads, self.batch = threads, batch
        self.calls = 0  # texts embedded
        self.truncated = 0  # texts longer than max_len
        self.seconds = 0.0
        self._sess = None
        self._tok = None

    # --- lazy model -----------------------------------------------------------------------
    def _load(self) -> None:
        if self._sess is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        if self.threads:
            opts.intra_op_num_threads = self.threads
        self._sess = ort.InferenceSession(hf_file(self.spec.repo, self.spec.model_file), opts,
                                          providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._sess.get_inputs()}
        tok = Tokenizer.from_file(hf_file(self.spec.repo, self.spec.tokenizer_file))
        tok.no_padding()
        tok.enable_truncation(max_length=self.spec.max_len)
        self._tok = tok
        self._pad = tok.token_to_id("[PAD]") or tok.token_to_id("<pad>") or 0

    # --- public ---------------------------------------------------------------------------
    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._embed([self.spec.passage_prefix + t for t in texts])

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed([self.spec.query_prefix + t for t in texts])

    def _embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        if not texts:
            return out
        self._load()
        t0 = time.perf_counter()
        encs = self._tok.encode_batch(texts, add_special_tokens=True)
        self.truncated += sum(bool(e.overflowing) for e in encs)
        ids = [e.ids for e in encs]
        order = np.argsort([len(x) for x in ids], kind="stable")  # length-sorted: little padding
        for k in range(0, len(order), self.batch):
            idx = order[k : k + self.batch]
            L = max(len(ids[i]) for i in idx)
            inp = np.zeros((len(idx), L), dtype=np.int64)
            inp.fill(self._pad)
            mask = np.zeros((len(idx), L), dtype=np.int64)
            for r, i in enumerate(idx):
                inp[r, : len(ids[i])] = ids[i]
                mask[r, : len(ids[i])] = 1
            feed = {"input_ids": inp, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.zeros_like(inp)
            hidden = self._sess.run(None, feed)[0]
            if self.spec.pooling == "cls":
                v = hidden[:, 0, :]
            else:
                m = mask[:, :, None].astype(np.float32)
                v = (hidden * m).sum(axis=1) / m.sum(axis=1).clip(min=1e-9)
            out[idx] = v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-12)
        self.calls += len(texts)
        self.seconds += time.perf_counter() - t0
        return out


def get_embedder(name: str, threads: int | None = None, batch: int = 16) -> OnnxEmbedder:
    return OnnxEmbedder(name, threads=threads, batch=batch)
