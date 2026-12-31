"""Gap-bounded multi-chain extraction tests."""

import unittest

from aligners.chainalign.multichain import extract_multiple_chains
from aligners.chainalign.models import Edge, Span


def edge(source_start: int, target_start: int, weight: float) -> Edge:
    return Edge(Span(source_start, source_start + 1), Span(target_start, target_start + 1), 0.9, weight)


class MultiChainTests(unittest.TestCase):
    def test_extracts_two_monotonic_chains_that_cross_globally(self) -> None:
        edges = [
            edge(0, 4, 0.8),
            edge(1, 5, 0.7),
            edge(4, 0, 0.9),
            edge(5, 1, 0.8),
        ]
        chains = extract_multiple_chains(edges, max_gap=1, predecessor_limit=200, min_anchors=1)

        self.assertEqual([len(chain.anchors) for chain in chains], [2, 2])
        self.assertEqual(chains[0].anchors, (edges[2], edges[3]))
        self.assertEqual(chains[1].anchors, (edges[0], edges[1]))
        for chain in chains:
            for previous, current in zip(chain.anchors, chain.anchors[1:]):
                self.assertLessEqual(previous.source.end, current.source.start)
                self.assertLessEqual(previous.target.end, current.target.start)

    def test_gap_limit_bounds_links(self) -> None:
        edges = [
            edge(0, 0, 0.8),
            edge(1, 5, 0.1),
            edge(2, 2, 0.8),
        ]
        chains = extract_multiple_chains(edges, max_gap=0, predecessor_limit=1, min_anchors=2)
        self.assertEqual(chains, ())

    def test_predecessor_limit_counts_only_eligible_edges(self) -> None:
        valid = edge(0, 0, 0.8)
        wrong_target = edge(1, 5, 0.9)
        current = edge(2, 2, 0.8)
        chains = extract_multiple_chains(
            [valid, wrong_target, current], max_gap=1, predecessor_limit=1, min_anchors=2
        )
        self.assertEqual([chain.anchors for chain in chains], [(valid, current)])

    def test_predecessor_limit_still_caps_eligible_edges(self) -> None:
        earlier = edge(0, 1, 0.9)
        nearer = edge(1, 0, 0.6)
        current = edge(2, 2, 0.8)
        chains = extract_multiple_chains(
            [earlier, nearer, current], max_gap=1, predecessor_limit=1, min_anchors=2
        )
        self.assertEqual([chain.anchors for chain in chains], [(nearer, current)])

    def test_minimum_anchor_count_discards_short_chains(self) -> None:
        edges = [
            edge(0, 0, 0.8),
            edge(1, 1, 0.7),
            edge(5, 5, 0.2),
        ]
        chains = extract_multiple_chains(edges, max_gap=0, predecessor_limit=10, min_anchors=2)
        self.assertEqual(len(chains), 1)
        self.assertEqual(chains[0].anchors, tuple(edges[:2]))


if __name__ == "__main__":
    unittest.main()
