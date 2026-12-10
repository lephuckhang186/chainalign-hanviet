"""Fenwick chaining tests with an independent quadratic dynamic-programming oracle."""

import random
import unittest

from chainalign.chaining import maximum_weight_chain
from chainalign.models import Edge, Span


def exhaustive_chain_score(edges: list[Edge]) -> float:
    if not edges:
        return 0.0
    ordered = sorted(enumerate(edges), key=lambda item: (item[1].stable_key, item[0]))
    scores: dict[int, float] = {}
    best = float("-inf")
    for index, edge in ordered:
        predecessor_scores = [
            scores[previous_index]
            for previous_index, previous in ordered
            if previous.source.end <= edge.source.start
            and previous.target.end <= edge.target.start
            and previous_index in scores
        ]
        predecessor = max(0.0, max(predecessor_scores, default=0.0))
        scores[index] = edge.weight + predecessor
        best = max(best, scores[index])
    return best


def make_edge(source_start: int, target_start: int, source_length: int, target_length: int, weight: float) -> Edge:
    return Edge(
        Span(source_start, source_start + source_length),
        Span(target_start, target_start + target_length),
        0.8,
        weight,
    )


class ChainingTests(unittest.TestCase):
    def test_empty_and_negative_edges(self) -> None:
        self.assertEqual(maximum_weight_chain([]).anchors, ())
        edges = [make_edge(0, 0, 1, 1, -0.7), make_edge(1, 1, 1, 1, -0.2)]
        result = maximum_weight_chain(edges)
        self.assertEqual(len(result.anchors), 1)
        self.assertAlmostEqual(result.score, -0.2)

    def test_adjacent_edges_can_be_chained_and_overlapping_edges_cannot(self) -> None:
        edges = [
            make_edge(0, 0, 2, 1, 0.7),
            make_edge(2, 1, 1, 2, 0.6),
            make_edge(1, 1, 1, 1, 0.9),
            make_edge(3, 0, 1, 1, 0.8),
        ]
        result = maximum_weight_chain(edges)
        self.assertAlmostEqual(result.score, 1.3)
        for previous, current in zip(result.anchors, result.anchors[1:]):
            self.assertLessEqual(previous.source.end, current.source.start)
            self.assertLessEqual(previous.target.end, current.target.start)

    def test_fenwick_score_matches_quadratic_oracle_on_fixed_random_graphs(self) -> None:
        randomizer = random.Random(42)
        for _ in range(100):
            edges = []
            for _ in range(20):
                source_start = randomizer.randrange(8)
                target_start = randomizer.randrange(8)
                source_length = randomizer.randrange(1, 3)
                target_length = randomizer.randrange(1, 3)
                edges.append(
                    make_edge(
                        source_start,
                        target_start,
                        source_length,
                        target_length,
                        randomizer.choice([0.1, 0.2, 0.5, 1.0]),
                    )
                )
            result = maximum_weight_chain(edges)
            self.assertAlmostEqual(result.score, exhaustive_chain_score(edges), places=9)
            for previous, current in zip(result.anchors, result.anchors[1:]):
                self.assertLessEqual(previous.source.end, current.source.start)
                self.assertLessEqual(previous.target.end, current.target.start)


if __name__ == "__main__":
    unittest.main()
