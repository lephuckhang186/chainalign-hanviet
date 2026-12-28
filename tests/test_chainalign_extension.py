"""Local multi-resolution DTW tests."""

import unittest

import numpy as np

from aligners.chainalign.extension import extend_chain, extend_gap
from aligners.chainalign.models import Edge, Gap, Sentence, Span


class ExtensionTests(unittest.TestCase):
    def test_one_by_one_gap_has_zero_margin_and_matches_for_negative_skip(self) -> None:
        pairs = extend_gap(
            Gap(Span(0, 1), Span(0, 1)),
            {1: np.array([[1.0, 0.0]])},
            {1: np.array([[0.2, 0.98]])},
            2,
            -0.5,
        )
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].source, Span(0, 1))
        self.assertEqual(pairs[0].target, Span(0, 1))

    def test_one_sided_gap_emits_no_pairs(self) -> None:
        self.assertEqual(
            extend_gap(Gap(Span(0, 1), None), {1: np.ones((1, 2))}, {}, 2, -0.5),
            [],
        )

    def test_skip_cost_changes_path_for_fixed_embeddings(self) -> None:
        source = {1: np.array([[1.0, 0.0], [0.6, 0.8]])}
        target = {1: np.array([[1.0, 0.0], [0.6, -0.8]])}
        gap = Gap(Span(0, 2), Span(0, 2))
        with_high_skip_penalty = extend_gap(gap, source, target, 2, -0.5)
        with_low_skip_penalty = extend_gap(gap, source, target, 2, -0.1)

        self.assertEqual(
            [(pair.source, pair.target) for pair in with_high_skip_penalty],
            [(Span(0, 1), Span(0, 1)), (Span(1, 2), Span(1, 2))],
        )
        self.assertEqual(
            [(pair.source, pair.target) for pair in with_low_skip_penalty],
            [(Span(0, 1), Span(0, 1))],
        )

    def test_chain_extension_fills_leading_internal_and_trailing_gaps(self) -> None:
        sentences = tuple(Sentence(f"s{i}", i) for i in range(3))
        targets = tuple(Sentence(f"t{i}", i) for i in range(3))
        anchor = Edge(Span(1, 2), Span(1, 2), 1.0, 1.0)
        vectors = {1: np.array([[1.0, 0.0]] * 3)}
        pairs = extend_chain((anchor,), sentences, targets, vectors, vectors, 2, -0.5)

        self.assertEqual(
            [(pair.source, pair.target, pair.origin) for pair in pairs],
            [
                (Span(0, 1), Span(0, 1), "extend"),
                (Span(1, 2), Span(1, 2), "anchor"),
                (Span(2, 3), Span(2, 3), "extend"),
            ],
        )

    def test_extension_can_select_multi_sentence_transition(self) -> None:
        source = {1: np.array([[1.0, 0.0], [0.0, 1.0]]), 2: np.array([[1.0, 0.0]])}
        target = {1: np.array([[1.0, 0.0]]), 2: np.array([[1.0, 0.0]])}
        pairs = extend_gap(Gap(Span(0, 2), Span(0, 1)), source, target, 3, -0.5)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].source, Span(0, 2))


if __name__ == "__main__":
    unittest.main()
