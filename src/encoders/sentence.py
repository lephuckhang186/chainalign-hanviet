"""Span construction and sentence encoder adapters."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Protocol, Sequence

import numpy as np
from numpy.typing import NDArray

from aligners.chainalign.config import AlignmentConfig
from aligners.chainalign.models import Sentence


class SentenceEncoder(Protocol):
    def encode(self, texts: Sequence[str]) -> NDArray[np.floating]: ...

    def metadata(self) -> dict[str, str | int | float]: ...


class LabseEncoder:
    """Lazily load the configured LaBSE checkpoint through Sentence Transformers."""

    def __init__(self, config: AlignmentConfig) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "LaBSE requires the optional dependencies. Install with uv sync --extra labse."
            ) from error

        self.config = config.embedding
        # LaBSE is public; ignore stale saved Hub credentials that can block
        # downloading a missing tokenizer file after model weights are cached.
        token = False if self.config.model_id == "sentence-transformers/LaBSE" else None
        self.model = SentenceTransformer(
            self.config.model_id,
            revision=self.config.revision,
            device=self.config.device,
            token=token,
        )
        self.model.max_seq_length = self.config.max_sequence_length
        self.model.tokenizer.truncation_side = self.config.truncation

    def encode(self, texts: Sequence[str]) -> NDArray[np.floating]:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return self.model.encode(
            list(texts),
            batch_size=self.config.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
            precision="float32",
        )

    def metadata(self) -> dict[str, str | int | float]:
        libraries: dict[str, str | int | float] = {}
        for package in ("sentence-transformers", "torch", "transformers"):
            try:
                libraries[package] = version(package)
            except PackageNotFoundError:
                continue
        return {
            "model_id": self.config.model_id,
            "revision": self.config.revision,
            "device": self.config.device,
            "batch_size": self.config.batch_size,
            "max_sequence_length": self.config.max_sequence_length,
            "truncation": self.config.truncation,
            **libraries,
        }


def build_span_embeddings(
    sentences: Sequence[Sentence],
    max_sentences: int,
    encoder: SentenceEncoder,
) -> dict[int, NDArray[np.float64]]:
    """Encode every contiguous span length required by the configured resolutions."""
    embeddings: dict[int, NDArray[np.float64]] = {}
    dimensions: int | None = None
    for length in range(1, max_sentences):
        count = len(sentences) - length + 1
        if count <= 0:
            continue
        texts = [
            " ".join(sentence.text for sentence in sentences[start : start + length])
            for start in range(count)
        ]
        vectors = np.asarray(encoder.encode(texts), dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[0] != count or vectors.shape[1] == 0:
            raise ValueError(f"encoder returned an invalid matrix for span length {length}")
        if not np.isfinite(vectors).all():
            raise ValueError(f"encoder returned non-finite vectors for span length {length}")
        if dimensions is None:
            dimensions = vectors.shape[1]
        elif vectors.shape[1] != dimensions:
            raise ValueError("encoder returned vectors with inconsistent dimensions")
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms == 0):
            raise ValueError(f"encoder returned a zero vector for span length {length}")
        embeddings[length] = vectors / norms[:, None]
    return embeddings
