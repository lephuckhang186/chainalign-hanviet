"""Gap-bounded dynamic programming for extracting crossing monotonic chains."""

from __future__ import annotations

from typing import Sequence

from numpy.typing import NDArray

from .config import AlignmentConfig
from .extension import extend_gap
from .models import AlignmentPair, Chain, Edge, Gap, Sentence, Span


def extract_multiple_chains(
    edges: Sequence[Edge],
    max_gap: int,
    predecessor_limit: int,
    min_anchors: int,
) -> tuple[Chain, ...]:
    """Backtrack disjoint chains, limiting each edge to gap-compatible predecessors."""
    if not edges:
        return ()
    ordered = sorted(enumerate(edges), key=lambda item: (item[1].stable_key, item[0]))
    max_source_span = max(edge.source.length for edge in edges)
    scores = [float("-inf")] * len(ordered)
    parents: list[int | None] = [None] * len(ordered)

    for current_index, (_, current) in enumerate(ordered):
        best_predecessor_score = 0.0
        best_predecessor_index: int | None = None
        remaining_predecessors = predecessor_limit
        earliest_source_start = current.source.start - max_gap - max_source_span
        for predecessor_index in range(current_index - 1, -1, -1):
            _, predecessor = ordered[predecessor_index]
            if predecessor.source.start < earliest_source_start:
                break
            source_gap = current.source.start - predecessor.source.end
            target_gap = current.target.start - predecessor.target.end
            if not 0 <= source_gap <= max_gap or not 0 <= target_gap <= max_gap:
                continue
            if remaining_predecessors <= 0:
                break
            remaining_predecessors -= 1
            candidate_score = scores[predecessor_index]
            if candidate_score > best_predecessor_score or (
                candidate_score == best_predecessor_score
                and best_predecessor_index is not None
                and predecessor_index < best_predecessor_index
            ):
                best_predecessor_score = candidate_score
                best_predecessor_index = predecessor_index
        scores[current_index] = ordered[current_index][1].weight + best_predecessor_score
        parents[current_index] = best_predecessor_index

    endpoints = sorted(
        range(len(ordered)),
        key=lambda index: (-scores[index], ordered[index][1].stable_key, ordered[index][0]),
    )
    used_source: set[int] = set()
    used_target: set[int] = set()
    visited_endpoints: set[int] = set()
    chains: list[Chain] = []

    for endpoint in endpoints:
        if endpoint in visited_endpoints:
            continue
        visited_endpoints.add(endpoint)
        reversed_chain: list[Edge] = []
        current_index: int | None = endpoint
        while current_index is not None:
            _, edge = ordered[current_index]
            source_positions = set(range(edge.source.start, edge.source.end))
            target_positions = set(range(edge.target.start, edge.target.end))
            if used_source & source_positions or used_target & target_positions:
                break
            reversed_chain.append(edge)
            current_index = parents[current_index]
        chain_edges = tuple(reversed(reversed_chain))
        if len(chain_edges) < min_anchors:
            continue
        for edge in chain_edges:
            used_source.update(range(edge.source.start, edge.source.end))
            used_target.update(range(edge.target.start, edge.target.end))
        chains.append(Chain(chain_edges, sum(edge.weight for edge in chain_edges)))
    return tuple(chains)


def align_multiple_chains(
    edges: Sequence[Edge],
    source_sentences: Sequence[Sentence],
    target_sentences: Sequence[Sentence],
    source_embeddings: dict[int, NDArray[np.floating]],
    target_embeddings: dict[int, NDArray[np.floating]],
    config: AlignmentConfig,
) -> tuple[list[AlignmentPair], tuple[Chain, ...]]:
    """Extract chains, protect all anchors, then accept conflict-free internal extensions."""
    chains = extract_multiple_chains(
        edges,
        config.chain.max_gap,
        config.chain.predecessor_limit,
        config.chain.min_anchors,
    )
    pairs: list[AlignmentPair] = []
    reserved_source = {
        position
        for chain in chains
        for edge in chain.anchors
        for position in range(edge.source.start, edge.source.end)
    }
    reserved_target = {
        position
        for chain in chains
        for edge in chain.anchors
        for position in range(edge.target.start, edge.target.end)
    }
    used_source = set(reserved_source)
    used_target = set(reserved_target)

    for chain_id, chain in enumerate(chains):
        pairs.extend(
            AlignmentPair(edge.source, edge.target, "anchor", chain_id)
            for edge in chain.anchors
        )
        ordered = sorted(chain.anchors, key=lambda edge: edge.stable_key)
        for previous, current in zip(ordered, ordered[1:]):
            if previous.source.end >= current.source.start or previous.target.end >= current.target.start:
                continue
            gap = Gap(
                Span(previous.source.end, current.source.start),
                Span(previous.target.end, current.target.start),
            )
            candidates = extend_gap(
                gap,
                source_embeddings,
                target_embeddings,
                config.seed.max_total_sentences,
                config.extend.skip_cost,
                chain_id,
            )
            for pair in candidates:
                source_positions = set(range(pair.source.start, pair.source.end))
                target_positions = set(range(pair.target.start, pair.target.end))
                if used_source & source_positions or used_target & target_positions:
                    continue
                if reserved_source & source_positions or reserved_target & target_positions:
                    continue
                pairs.append(pair)
                used_source.update(source_positions)
                used_target.update(target_positions)

    return sorted(pairs, key=lambda pair: (pair.source.start, pair.target.start)), chains
