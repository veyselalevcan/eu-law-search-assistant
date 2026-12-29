"""Persistent embedding cache keyed by (embedder, text_hash).

text_hash is the sha256 of the chunk text (set at chunk time). The embedder's passage prefix is
fixed per embedder name, so the pair identifies the vector exactly. Identical text that appears
in several variants or documents is embedded once.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np


class EmbeddingCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (embedder TEXT, text_hash TEXT, dim INTEGER, vec BLOB, "
                        "PRIMARY KEY (embedder, text_hash)) WITHOUT ROWID")
        self.hits = 0
        self.misses = 0

    def get(self, embedder: str, hashes: list[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        uniq = list(dict.fromkeys(hashes))
        for k in range(0, len(uniq), 900):
            part = uniq[k : k + 900]
            q = f"SELECT text_hash, vec FROM emb WHERE embedder = ? AND text_hash IN ({','.join('?' * len(part))})"
            for h, blob in self.db.execute(q, [embedder, *part]):
                found[h] = np.frombuffer(blob, dtype=np.float32)
        self.hits += len(found)
        self.misses += len(uniq) - len(found)
        return found

    def put(self, embedder: str, hashes: list[str], vecs: np.ndarray) -> None:
        rows = [(embedder, h, int(v.shape[0]), np.asarray(v, dtype=np.float32).tobytes()) for h, v in zip(hashes, vecs)]
        self.db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?, ?, ?)", rows)
        self.db.commit()

    def count(self, embedder: str | None = None) -> int:
        if embedder is None:
            return self.db.execute("SELECT COUNT(*) FROM emb").fetchone()[0]
        return self.db.execute("SELECT COUNT(*) FROM emb WHERE embedder = ?", [embedder]).fetchone()[0]

    def close(self) -> None:
        self.db.close()
