"""Local multi-resolution dynamic time warping for unanchored gaps."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .models import AlignmentPair, Chain, Edge, Gap, Sentence, Span
from .seeding import supported_resolutions


def extend_gap(
    gap: Gap,
    source_embeddings: dict[int, NDArray[np.floating]],
    target_embeddings: dict[int, NDArray[np.floating]],
    max_total_sentences: int,
    skip_cost: float,
    chain_id: int = 0,
) -> list[AlignmentPair]:
    """Return match transitions from the best local DTW path through a two-sided gap."""
    if gap.source is None or gap.target is None:
        return []
    source_count = gap.source.length
    target_count = gap.target.length

    match_scores: dict[tuple[int, int], NDArray[np.float64]] = {}
    resolutions = supported_resolutions(max_total_sentences)
    for resolution in resolutions:
        source_vectors = source_embeddings.get(resolution.source_length)
        target_vectors = target_embeddings.get(resolution.target_length)
        if source_vectors is None or target_vectors is None:
            continue
        source_last = gap.source.end - resolution.source_length + 1
        target_last = gap.target.end - resolution.target_length + 1
        if source_last <= gap.source.start or target_last <= gap.target.start:
            continue
        source_local = np.asarray(
            source_vectors[gap.source.start : source_last],
            dtype=np.float64,
        )
        target_local = np.asarray(
            target_vectors[gap.target.start : target_last],
            dtype=np.float64,
        )
        cosine = _cosine_matrix(source_local, target_local)
        row_means = cosine.mean(axis=1, keepdims=True)
        column_means = cosine.mean(axis=0, keepdims=True)
        match_scores[(resolution.source_length, resolution.target_length)] = (
            cosine - 0.5 * (row_means + column_means)
        )

    best_scores = np.full((source_count + 1, target_count + 1), -np.inf)
    previous: dict[tuple[int, int], tuple[int, int, str]] = {}
    best_scores[0, 0] = 0.0

    for source_used in range(source_count + 1):
        for target_used in range(target_count + 1):
            if source_used == 0 and target_used == 0:
                continue
            best = -np.inf
            best_transition: tuple[int, int, str] | None = None
            for resolution in resolutions:
                source_length = resolution.source_length
                target_length = resolution.target_length
                if source_used < source_length or target_used < target_length:
                    continue
                scores = match_scores.get((source_length, target_length))
                if scores is None:
                    continue
                start_source = source_used - source_length
                start_target = target_used - target_length
                candidate = (
                    best_scores[start_source, start_target]
                    + scores[start_source, start_target]
                )
                if candidate > best:
                    best = float(candidate)
                    best_transition = (source_length, target_length, "match")

            if source_used > 0:
                candidate = best_scores[source_used - 1, target_used] + skip_cost
                if candidate > best:
                    best = float(candidate)
                    best_transition = (1, 0, "skip_source")
            if target_used > 0:
                candidate = best_scores[source_used, target_used - 1] + skip_cost
                if candidate > best:
                    best = float(candidate)
                    best_transition = (0, 1, "skip_target")

            best_scores[source_used, target_used] = best
            if best_transition is not None:
                previous[source_used, target_used] = best_transition

    pairs: list[AlignmentPair] = []
    source_used = source_count
    target_used = target_count
    while source_used or target_used:
        source_length, target_length, transition = previous[(source_used, target_used)]
        previous_source = source_used - source_length
        previous_target = target_used - target_length
        if transition == "match":
            pairs.append(
                AlignmentPair(
                    source=Span(
                        gap.source.start + previous_source,
                        gap.source.start + source_used,
                    ),
                    target=Span(
                        gap.target.start + previous_target,
                        gap.target.start + target_used,
                    ),
                    origin="extend",
                    chain_id=chain_id,
                )
            )
        source_used = previous_source
        target_used = previous_target
    pairs.reverse()
    return pairs


def extend_chain(
    anchors: Sequence[Edge],
    source_sentences: Sequence[Sentence],
    target_sentences: Sequence[Sentence],
    source_embeddings: dict[int, NDArray[np.floating]],
    target_embeddings: dict[int, NDArray[np.floating]],
    max_total_sentences: int,
    skip_cost: float,
    chain_id: int = 0,
) -> list[AlignmentPair]:
    """Keep anchors and extend leading, internal, and trailing gaps with two-sided evidence."""
    if not anchors:
        return []
    pairs = [
        AlignmentPair(edge.source, edge.target, "anchor", chain_id)
        for edge in anchors
    ]
    gaps = _two_sided_gaps(anchors, len(source_sentences), len(target_sentences))
    for gap in gaps:
        pairs.extend(
            extend_gap(
                gap,
                source_embeddings,
                target_embeddings,
                max_total_sentences,
                skip_cost,
                chain_id,
            )
        )
    return sorted(pairs, key=lambda pair: (pair.source.start, pair.target.start))


def _two_sided_gaps(
    anchors: Sequence[Edge],
    source_count: int,
    target_count: int,
) -> list[Gap]:
    ordered = sorted(anchors, key=lambda edge: edge.stable_key)
    gaps: list[Gap] = []
    leading = Gap(Span(0, ordered[0].source.start), Span(0, ordered[0].target.start)) if (
        ordered[0].source.start > 0 and ordered[0].target.start > 0
    ) else None
    if leading:
        gaps.append(leading)

    for previous, current in zip(ordered, ordered[1:]):
        if previous.source.end < current.source.start and previous.target.end < current.target.start:
            gaps.append(
                Gap(
                    Span(previous.source.end, current.source.start),
                    Span(previous.target.end, current.target.start),
                )
            )

    trailing = Gap(
        Span(ordered[-1].source.end, source_count),
        Span(ordered[-1].target.end, target_count),
    ) if (
        ordered[-1].source.end < source_count
        and ordered[-1].target.end < target_count
    ) else None
    if trailing:
        gaps.append(trailing)
    return gaps


def _cosine_matrix(
    source_vectors: NDArray[np.floating],
    target_vectors: NDArray[np.floating],
) -> NDArray[np.float64]:
    if source_vectors.shape[0] == 0 or target_vectors.shape[0] == 0:
        return np.empty((source_vectors.shape[0], target_vectors.shape[0]), dtype=np.float64)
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
    cosine = (source / source_norms[:, None]) @ (target / target_norms[:, None]).T
    return np.clip(cosine, -1.0, 1.0)
