"""Sparse maximum-weight co-linear chaining using a Fenwick tree."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import heapq
from typing import Sequence

from .models import Chain, Edge


@dataclass
class ChainOperationCounts:
    heap_pushes: int = 0
    heap_pops: int = 0
    fenwick_update_visits: int = 0
    fenwick_query_visits: int = 0


class _FenwickMaximum:
    def __init__(self, size: int, counts: ChainOperationCounts | None = None) -> None:
        self.counts = counts
        self.values: list[tuple[float, int | None]] = [(0.0, None)] * (size + 1)

    def update(self, index: int, value: float, edge_index: int) -> None:
        while index < len(self.values):
            if self.counts is not None:
                self.counts.fenwick_update_visits += 1
            if _better(value, edge_index, *self.values[index]):
                self.values[index] = (value, edge_index)
            index += index & -index

    def prefix_max(self, end: int) -> tuple[float, int | None]:
        best = (0.0, None)
        while end > 0:
            if self.counts is not None:
                self.counts.fenwick_query_visits += 1
            candidate = self.values[end]
            if _better(*candidate, *best):
                best = candidate
            end -= end & -end
        return best


def maximum_weight_chain(
    edges: Sequence[Edge], *, counts: ChainOperationCounts | None = None
) -> Chain:
    """Select the best non-overlapping, source/target-monotonic edge chain."""
    if not edges:
        return Chain((), 0.0)

    ordered = sorted(enumerate(edges), key=lambda item: (item[1].stable_key, item[0]))
    target_ends = sorted({edge.target.end for _, edge in ordered})
    target_rank = {end: rank + 1 for rank, end in enumerate(target_ends)}
    tree = _FenwickMaximum(len(target_ends), counts)
    pending: list[tuple[int, int]] = []
    scores = [float("-inf")] * len(edges)
    parents: list[int | None] = [None] * len(edges)
    best_endpoint = ordered[0][0]

    for edge_index, edge in ordered:
        while pending and pending[0][0] <= edge.source.start:
            _, predecessor_index = heapq.heappop(pending)
            if counts is not None:
                counts.heap_pops += 1
            predecessor = edges[predecessor_index]
            tree.update(
                target_rank[predecessor.target.end],
                scores[predecessor_index],
                predecessor_index,
            )

        predecessor_score, predecessor_index = tree.prefix_max(
            bisect_right(target_ends, edge.target.start)
        )
        scores[edge_index] = edge.weight + predecessor_score
        parents[edge_index] = predecessor_index
        heapq.heappush(pending, (edge.source.end, edge_index))
        if counts is not None:
            counts.heap_pushes += 1
        if _better(scores[edge_index], edge_index, scores[best_endpoint], best_endpoint):
            best_endpoint = edge_index

    chain_indices: list[int] = []
    current: int | None = best_endpoint
    while current is not None:
        chain_indices.append(current)
        current = parents[current]
    chain_indices.reverse()
    return Chain(tuple(edges[index] for index in chain_indices), scores[best_endpoint])


def _better(
    left_score: float,
    left_index: int | None,
    right_score: float,
    right_index: int | None,
) -> bool:
    if left_score != right_score:
        return left_score > right_score
    if left_index is None:
        return right_index is not None
    return right_index is not None and left_index < right_index
