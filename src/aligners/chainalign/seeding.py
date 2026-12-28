"""Candidate generation and edge weighting for the ChainAlign Seed phase."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .config import SeedConfig
from .models import Edge, Resolution, Sentence, Span


def supported_resolutions(
    max_total_sentences: int,
    configured: tuple[tuple[int, int], ...] | None = None,
) -> tuple[Resolution, ...]:
    if configured is not None:
        return tuple(Resolution(source, target) for source, target in configured)
    return tuple(
        Resolution(source, total - source)
        for total in range(2, max_total_sentences + 1)
        for source in range(1, total)
    )


def generate_seed_edges(
    source_sentences: Sequence[Sentence],
    target_sentences: Sequence[Sentence],
    source_embeddings: dict[int, NDArray[np.floating]],
    target_embeddings: dict[int, NDArray[np.floating]],
    config: SeedConfig,
) -> list[Edge]:
    """Build filtered candidate edges for each supported span-length pair."""
    if not source_sentences or not target_sentences:
        return []
    source_characters = sum(len(sentence.text) for sentence in source_sentences)
    target_characters = sum(len(sentence.text) for sentence in target_sentences)
    if source_characters == 0 or target_characters == 0:
        raise ValueError("source and target must each contain non-empty text")
    corpus_ratio = source_characters / target_characters
    edges: list[Edge] = []

    for resolution in supported_resolutions(config.max_total_sentences, config.resolutions):
        source_vectors = source_embeddings.get(resolution.source_length)
        target_vectors = target_embeddings.get(resolution.target_length)
        if source_vectors is None or target_vectors is None:
            continue
        source_count = len(source_sentences) - resolution.source_length + 1
        target_count = len(target_sentences) - resolution.target_length + 1
        if source_count <= 0 or target_count <= 0:
            continue
        if len(source_vectors) != source_count or len(target_vectors) != target_count:
            raise ValueError("embedding counts must match the sentence spans for each resolution")
        cosine = _cosine_matrix(source_vectors, target_vectors)
        for source_start in range(source_count):
            candidate_targets = np.arange(target_count)
            if config.band_enabled:
                in_band = (
                    np.abs(source_start / source_count - candidate_targets / target_count)
                    < config.band_fraction
                )
                candidate_targets = candidate_targets[in_band]
            row_cosines = cosine[source_start, candidate_targets]
            if config.threshold_enabled:
                above_threshold = row_cosines >= config.cosine_threshold
                candidate_targets = candidate_targets[above_threshold]
                row_cosines = row_cosines[above_threshold]
            ranked = sorted(
                zip(candidate_targets.tolist(), row_cosines.tolist()),
                key=lambda item: (-item[1], item[0]),
            )
            if config.top_k_enabled:
                ranked = ranked[: config.top_k]

            for target_start, score in ranked:
                if score < 0 and not float(config.cosine_exponent).is_integer():
                    raise ValueError(
                        "negative cosine cannot be scored with a non-integer cosine exponent"
                    )
                source_length = sum(
                    len(sentence.text)
                    for sentence in source_sentences[
                        source_start : source_start + resolution.source_length
                    ]
                )
                target_length = sum(
                    len(sentence.text)
                    for sentence in target_sentences[
                        target_start : target_start + resolution.target_length
                    ]
                )
                length_factor = 1.0
                if config.use_length_prior:
                    scaled_target = target_length * corpus_ratio
                    ratio = min(source_length, scaled_target) / max(source_length, scaled_target)
                    length_factor = math.log2(1.0 + ratio) ** config.length_exponent
                weight = score**config.cosine_exponent * length_factor
                edges.append(
                    Edge(
                        source=Span(source_start, source_start + resolution.source_length),
                        target=Span(target_start, target_start + resolution.target_length),
                        cosine=float(score),
                        weight=float(weight),
                    )
                )
    return sorted(edges, key=lambda edge: edge.stable_key)


def _cosine_matrix(
    source_vectors: NDArray[np.floating],
    target_vectors: NDArray[np.floating],
) -> NDArray[np.float64]:
    source = np.asarray(source_vectors, dtype=np.float64)
    target = np.asarray(target_vectors, dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
        raise ValueError("source and target embedding matrices must have equal vector dimensions")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("embedding matrices must contain only finite values")
    source_norms = np.linalg.norm(source, axis=1)
    target_norms = np.linalg.norm(target, axis=1)
    if np.any(source_norms == 0) or np.any(target_norms == 0):
        raise ValueError("embedding matrices cannot contain zero vectors")
    similarity = (source / source_norms[:, None]) @ (target / target_norms[:, None]).T
    return np.clip(similarity, -1.0, 1.0)
