"""SQLite-backed cache for deterministic sentence encoder outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING, Sequence

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .sentence import SentenceEncoder


class CachedSentenceEncoder:
    """Cache individual normalized vectors while preserving batch call order.

    The cache identity includes the encoder metadata, and each text is keyed by
    its exact UTF-8 bytes. Missing inputs are passed to the wrapped encoder in
    their original order before vectors are committed to SQLite.
    """

    def __init__(self, encoder: SentenceEncoder, cache_root: Path | str) -> None:
        self.encoder = encoder
        metadata = encoder.metadata()
        identity = {
            "schema": 1,
            "encoder": metadata,
            "encoding": "utf-8",
            "dtype": "float32",
        }
        identity_text = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        self.identity_sha256 = hashlib.sha256(identity_text.encode("utf-8")).hexdigest()
        self.cache_root = Path(cache_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.path = self.cache_root / f"labse-{self.identity_sha256[:20]}.sqlite3"
        self.connection = sqlite3.connect(self.path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS cache_identity (identity_sha256 TEXT PRIMARY KEY, "
            "identity_json TEXT NOT NULL)"
        )
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, dimension INTEGER NOT NULL, "
            "vector BLOB NOT NULL)"
        )
        existing = self.connection.execute(
            "SELECT identity_json FROM cache_identity WHERE identity_sha256 = ?",
            (self.identity_sha256,),
        ).fetchone()
        if existing is None:
            self.connection.execute(
                "INSERT INTO cache_identity(identity_sha256, identity_json) VALUES (?, ?)",
                (self.identity_sha256, identity_text),
            )
            self.connection.commit()
        elif existing[0] != identity_text:
            raise ValueError("embedding cache identity does not match its encoder")
        self._metadata = identity
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("cached encoder inputs must be strings")

        keys = [self._key(text) for text in texts]
        values: dict[str, NDArray[np.float32]] = {}
        unique_keys = list(dict.fromkeys(keys))
        for start in range(0, len(unique_keys), 500):
            chunk = unique_keys[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.connection.execute(
                f"SELECT key, dimension, vector FROM vectors WHERE key IN ({placeholders})", chunk
            )
            for key, dimension, raw in rows:
                vector = np.frombuffer(raw, dtype="<f4")
                if vector.size != dimension or not np.isfinite(vector).all():
                    raise ValueError(f"invalid cached sentence vector for key {key}")
                values[key] = vector.astype(np.float32, copy=True)

        persisted_keys = set(values)
        missing_keys = [key for key in unique_keys if key not in values]
        if missing_keys:
            text_by_key = dict(zip(keys, texts))
            missing_vectors = np.asarray(
                self.encoder.encode([text_by_key[key] for key in missing_keys]), dtype=np.float32
            )
            if (missing_vectors.ndim != 2 or missing_vectors.shape[0] != len(missing_keys)
                    or missing_vectors.shape[1] == 0 or not np.isfinite(missing_vectors).all()):
                raise ValueError("encoder returned an invalid matrix for cache insert")
            with self.connection:
                self.connection.executemany(
                    "INSERT OR IGNORE INTO vectors(key, dimension, vector) VALUES (?, ?, ?)",
                    [
                        (key, missing_vectors.shape[1], np.ascontiguousarray(vector, dtype="<f4").tobytes())
                        for key, vector in zip(missing_keys, missing_vectors)
                    ],
                )
            for key, vector in zip(missing_keys, missing_vectors):
                values[key] = np.asarray(vector, dtype=np.float32)

        self._hits += sum(key in persisted_keys for key in keys)
        self._misses += len(missing_keys)
        dimensions = {vector.size for vector in values.values()}
        if len(dimensions) != 1:
            raise ValueError("cached encoder produced inconsistent vector dimensions")
        return np.stack([values[key] for key in keys]).astype(np.float32, copy=False)

    def metadata(self) -> dict[str, str | int | float]:
        return self.encoder.metadata()

    def report(self) -> dict[str, object]:
        vector_count = self.connection.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
        return {
            "path": str(self.path),
            "identity_sha256": self.identity_sha256,
            "vectors": vector_count,
            "entry_count": vector_count,
            "hits_this_process": self._hits,
            "misses_this_process": self._misses,
            "identity": self._metadata,
        }

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "CachedSentenceEncoder":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
