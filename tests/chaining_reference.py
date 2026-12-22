"""Independent quadratic oracle and shared chain checks."""
from collections import Counter
from math import isclose
from typing import Sequence

from aligners.chainalign.models import Chain, Edge


def exhaustive_chain(edges: Sequence[Edge], *, pair_counts: list[int] | None = None) -> Chain:
    ordered = sorted(edges, key=lambda edge: edge.source.start)
    size = len(ordered)
    if not size:
        if pair_counts is not None:
            pair_counts.append(0)
        return Chain((), 0.0)
    scores = [0.0] * size
    parents: list[int | None] = [None] * size
    examined = 0
    for i, edge in enumerate(ordered):
        best_prefix = 0.0
        for j in range(i):
            previous = ordered[j]
            if pair_counts is not None:
                examined += 1
            if (previous.source.end <= edge.source.start
                    and previous.target.end <= edge.target.start
                    and scores[j] > best_prefix):
                best_prefix = scores[j]
                parents[i] = j
        scores[i] = edge.weight + best_prefix
    if pair_counts is not None:
        pair_counts.append(examined)
    endpoint = max(range(size), key=scores.__getitem__)
    anchors = []
    current: int | None = endpoint
    while current is not None:
        anchors.append(ordered[current])
        current = parents[current]
    return Chain(tuple(reversed(anchors)), scores[endpoint])


def validate_chain(edges: Sequence[Edge], chain: Chain) -> None:
    if bool(edges) != bool(chain.anchors):
        raise AssertionError("chain must be empty exactly when the input is empty")
    if Counter(chain.anchors) - Counter(edges) or len(set(chain.anchors)) != len(chain.anchors):
        raise AssertionError("chain contains a missing or repeated edge")
    for previous, current in zip(chain.anchors, chain.anchors[1:]):
        if previous.source.end > current.source.start or previous.target.end > current.target.start:
            raise AssertionError(f"overlapping or out-of-order anchors: {previous!r}, {current!r}")
    weight = sum(edge.weight for edge in chain.anchors)
    if not isclose(chain.score, weight, rel_tol=0, abs_tol=1e-9):
        raise AssertionError(f"chain score {chain.score} differs from anchor total {weight}")
