"""Fenwick chaining tests with an independent quadratic dynamic-programming oracle."""

import random
import unittest

from aligners.chainalign.chaining import maximum_weight_chain
from aligners.chainalign.models import Edge, Span


from chaining_reference import exhaustive_chain, validate_chain


def make_edge(source_start: int, target_start: int, source_length: int, target_length: int, weight: float) -> Edge:
    return Edge(
        Span(source_start, source_start + source_length),
        Span(target_start, target_start + target_length),
        0.8,
        weight,
    )


class ChainingTests(unittest.TestCase):
    def test_known_optima(self) -> None:
        a = make_edge(0, 0, 1, 1, 2)
        b = make_edge(1, 1, 1, 1, 3)
        negative = make_edge(0, 0, 1, 1, -7)
        less_negative = make_edge(1, 1, 1, 1, -2)
        cases = {
            "empty": ([], 0),
            "single": ([a], 2),
            "adjacent and unsorted": ([b, a], 5),
            "source overlap": ([a, make_edge(0, 1, 1, 1, 3)], 3),
            "target overlap": ([a, make_edge(1, 0, 1, 1, 3)], 3),
            "crossing": ([make_edge(0, 1, 1, 1, 2), make_edge(1, 0, 1, 1, 3)], 3),
            "duplicate coordinates and ties": ([a, a, b], 5),
            "all negative": ([negative, less_negative], -2),
            "mixed": ([negative, make_edge(1, 1, 1, 1, 0), make_edge(2, 2, 1, 1, 3)], 3),
            "zero": ([make_edge(0, 0, 1, 1, 0)], 0),
        }
        for name, (edges, expected) in cases.items():
            with self.subTest(name=name, edges=edges):
                for solve in (exhaustive_chain, maximum_weight_chain):
                    result = solve(edges)
                    validate_chain(edges, result)
                    self.assertAlmostEqual(result.score, expected, delta=1e-9)
                if name == "adjacent and unsorted":
                    self.assertEqual(exhaustive_chain(edges).anchors, (a, b))

    def test_fenwick_score_matches_quadratic_oracle_on_fixed_random_graphs(self) -> None:
        randomizer = random.Random(42)
        for case in range(100):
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
            with self.subTest(seed=42, case=case, edges=edges):
                sparse = maximum_weight_chain(edges)
                reference = exhaustive_chain(edges)
                validate_chain(edges, sparse)
                validate_chain(edges, reference)
                self.assertAlmostEqual(sparse.score, reference.score, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
