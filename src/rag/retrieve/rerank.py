"""Cross-encoder reranker (BAAI/bge-reranker-base, official ONNX export, CPU) and the score caches.

The model reads ``[CLS] query [SEP][SEP] passage [SEP]`` (XLM-RoBERTa), truncated to 512 tokens by
cutting the passage only, and returns one logit; higher = more relevant. ``sigmoid(logit)`` is
reported as a 0-1 score for abstention analysis.

Caches (SQLite, written after every query so an interrupted run resumes):
* ``rr``: (model, sha256(query), text_hash) -> logit.
* ``qemb``: (embedder, sha256(query)) -> query vector + the seconds the live embedding took, so the
  latency of a cached run still includes a measured query-embedding cost.
* ``rr_time``: (chunk variant, qid) -> seconds for a fully live rerank of n pairs.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path

import numpy as np

RERANK_REPO = "BAAI/bge-reranker-base"
RERANK_FILE = "onnx/model.onnx"


def qhash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class OnnxReranker:
    name = "bge-reranker-base"

    def __init__(self, threads: int | None = 2, batch: int = 4, max_len: int = 512):
        self.threads, self.batch, self.max_len = threads, batch, max_len
        self._sess = None
        self.pairs = 0
        self.truncated = 0

    def _load(self) -> None:
        if self._sess is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        from ..index.embedders import hf_file

        opts = ort.SessionOptions()
        if self.threads:
            opts.intra_op_num_threads = self.threads
        self._sess = ort.InferenceSession(hf_file(RERANK_REPO, RERANK_FILE), opts, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._sess.get_inputs()}
        tok = Tokenizer.from_file(hf_file(RERANK_REPO, "tokenizer.json"))
        tok.no_padding()
        tok.enable_truncation(max_length=self.max_len, strategy="only_second")
        self._tok = tok
        self._pad = tok.token_to_id("<pad>")
        if self._pad is None:
            self._pad = 1

    def load(self) -> "OnnxReranker":
        self._load()
        return self

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        self._load()
        encs = self._tok.encode_batch([(query, p) for p in passages])
        self.truncated += sum(bool(e.overflowing) for e in encs)
        ids = [e.ids for e in encs]
        out = np.zeros(len(ids), dtype=np.float32)
        order = np.argsort([len(x) for x in ids], kind="stable")
        for k in range(0, len(order), self.batch):
            idx = order[k : k + self.batch]
            L = max(len(ids[i]) for i in idx)
            inp = np.full((len(idx), L), self._pad, dtype=np.int64)
            mask = np.zeros((len(idx), L), dtype=np.int64)
            for r, i in enumerate(idx):
                inp[r, : len(ids[i])] = ids[i]
                mask[r, : len(ids[i])] = 1
            feed = {"input_ids": inp, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.zeros_like(inp)
            logits = self._sess.run(None, feed)[0]
            out[idx] = logits.reshape(len(idx), -1)[:, 0]
        self.pairs += len(passages)
        return out


class ScoreCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(
            "CREATE TABLE IF NOT EXISTS rr (model TEXT, qh TEXT, th TEXT, score REAL, PRIMARY KEY (model, qh, th)) WITHOUT ROWID;"
            "CREATE TABLE IF NOT EXISTS qemb (embedder TEXT, qh TEXT, vec BLOB, seconds REAL, PRIMARY KEY (embedder, qh)) WITHOUT ROWID;"
            "CREATE TABLE IF NOT EXISTS rr_time (variant TEXT, qid TEXT, n INTEGER, seconds REAL, PRIMARY KEY (variant, qid)) WITHOUT ROWID;")

    # query embeddings ---------------------------------------------------------------------
    def query_vec(self, embedder, text: str) -> tuple[np.ndarray, float]:
        h = qhash(text)
        row = self.db.execute("SELECT vec, seconds FROM qemb WHERE embedder=? AND qh=?", (embedder.name, h)).fetchone()
        if row:
            return np.frombuffer(row[0], dtype=np.float32), row[1]
        t0 = time.perf_counter()
        v = embedder.embed_queries([text])[0]
        s = time.perf_counter() - t0
        self.db.execute("INSERT OR REPLACE INTO qemb VALUES (?,?,?,?)", (embedder.name, h, v.astype(np.float32).tobytes(), s))
        self.db.commit()
        return v, s

    # reranker scores ----------------------------------------------------------------------
    def rerank(self, model: OnnxReranker, query: str, items: list[tuple[str, str]], variant: str, qid: str) -> list[float]:
        """items: (text_hash, text). Returns logits; scores misses live and records the timing when
        every pair was a miss."""
        h = qhash(query)
        uniq = list(dict.fromkeys(th for th, _ in items))
        have = {}
        for k in range(0, len(uniq), 900):
            part = uniq[k : k + 900]
            q = f"SELECT th, score FROM rr WHERE model=? AND qh=? AND th IN ({','.join('?' * len(part))})"
            have.update(dict(self.db.execute(q, [model.name, h, *part])))
        miss = {}
        for th, t in items:
            if th not in have:
                miss.setdefault(th, t)
        if miss:
            t0 = time.perf_counter()
            s = model.score(query, list(miss.values()))
            dt = time.perf_counter() - t0
            self.db.executemany("INSERT OR REPLACE INTO rr VALUES (?,?,?,?)",
                                [(model.name, h, th, float(x)) for th, x in zip(miss, s)])
            if len(miss) == len(uniq):
                self.db.execute("INSERT OR REPLACE INTO rr_time VALUES (?,?,?,?)", (variant, qid, len(miss), dt))
            self.db.commit()
            have.update(zip(miss, map(float, s)))
        return [have[th] for th, _ in items]

    def rerank_times(self) -> list[tuple[str, str, int, float]]:
        return self.db.execute("SELECT variant, qid, n, seconds FROM rr_time").fetchall()

    def close(self) -> None:
        self.db.close()
