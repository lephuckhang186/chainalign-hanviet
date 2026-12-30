"""Candidate generation and edge weighting for the ChainAlign Seed phase."""

from __future__ import annotations

import math
from itertools import accumulate
from typing import Iterator, Sequence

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
    source_chars = tuple(accumulate((len(sentence.text) for sentence in source_sentences), initial=0))
    target_chars = tuple(accumulate((len(sentence.text) for sentence in target_sentences), initial=0))
    source_characters = source_chars[-1]
    target_characters = target_chars[-1]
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
        rows = _candidate_cosines(source_vectors, target_vectors, config)
        for source_start, candidate_targets, row_cosines in rows:
            source_end = source_start + resolution.source_length
            source_length = source_chars[source_end] - source_chars[source_start]
            if config.threshold_enabled:
                above_threshold = row_cosines >= config.cosine_threshold
                candidate_targets = candidate_targets[above_threshold]
                row_cosines = row_cosines[above_threshold]
            if config.top_k_enabled and len(row_cosines) > config.top_k:
                cutoff = np.partition(row_cosines, -config.top_k)[-config.top_k]
                higher = np.flatnonzero(row_cosines > cutoff)
                # Candidates are in ascending target order, including ties at cutoff.
                tied = np.flatnonzero(row_cosines == cutoff)[:config.top_k - len(higher)]
                selected = np.concatenate((higher, tied))
                candidate_targets = candidate_targets[selected]
                row_cosines = row_cosines[selected]
            ranked = sorted(
                zip(candidate_targets.tolist(), row_cosines.tolist()),
                key=lambda item: (-item[1], item[0]),
            )

            for target_start, score in ranked:
                if score < 0 and not float(config.cosine_exponent).is_integer():
                    raise ValueError(
                        "negative cosine cannot be scored with a non-integer cosine exponent"
                    )
                target_end = target_start + resolution.target_length
                length_factor = 1.0
                if config.use_length_prior:
                    target_length = target_chars[target_end] - target_chars[target_start]
                    scaled_target = target_length * corpus_ratio
                    ratio = min(source_length, scaled_target) / max(source_length, scaled_target)
                    length_factor = math.log2(1.0 + ratio) ** config.length_exponent
                weight = score**config.cosine_exponent * length_factor
                edges.append(
                    Edge(
                        source=Span(source_start, source_end),
                        target=Span(target_start, target_end),
                        cosine=float(score),
                        weight=float(weight),
                    )
                )
    return sorted(edges, key=lambda edge: edge.stable_key)


def _candidate_cosines(
    source_vectors: NDArray[np.floating],
    target_vectors: NDArray[np.floating],
    config: SeedConfig,
) -> Iterator[tuple[int, NDArray[np.intp], NDArray[np.float64]]]:
    source_count, target_count = len(source_vectors), len(target_vectors)
    targets = np.arange(target_count)
    if not config.band_enabled:
        for source_start, row in enumerate(_cosine_matrix(source_vectors, target_vectors)):
            yield source_start, targets, row
        return

    source_unit, target_unit = _unit_embeddings(source_vectors, target_vectors)
    target_positions = targets / target_count
    block_size = 32
    for first in range(0, source_count, block_size):
        last = min(first + block_size, source_count)
        targets_by_row = [
            targets[np.abs(start / source_count - target_positions) < config.band_fraction]
            for start in range(first, last)
        ]
        nonempty = [row for row in targets_by_row if row.size]
        if not nonempty:
            continue
        left = min(int(row[0]) for row in nonempty)
        right = max(int(row[-1]) for row in nonempty) + 1
        block = source_unit[first:last] @ target_unit[left:right].T
        np.clip(block, -1.0, 1.0, out=block)
        for offset, row in enumerate(targets_by_row):
            if row.size:
                yield first + offset, row, block[offset, row - left]


def _cosine_matrix(
    source_vectors: NDArray[np.floating],
    target_vectors: NDArray[np.floating],
) -> NDArray[np.float64]:
    source, target = _unit_embeddings(source_vectors, target_vectors)
    similarity = source @ target.T
    return np.clip(similarity, -1.0, 1.0, out=similarity)


def _unit_embeddings(
    source_vectors: NDArray[np.floating],
    target_vectors: NDArray[np.floating],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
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
    return source / source_norms[:, None], target / target_norms[:, None]
