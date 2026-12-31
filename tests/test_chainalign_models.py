"""Data model contract tests for ChainAlign spans and scores."""

import unittest

from aligners.chainalign.models import Edge, Sentence, Span


class ChainAlignModelTests(unittest.TestCase):
    def test_sentence_preserves_optional_provenance(self) -> None:
        sentence = Sentence("text", 0, "s-1", "segment-1", "line:3")
        self.assertEqual(sentence.raw_locator, "line:3")

    def test_span_uses_non_empty_half_open_bounds(self) -> None:
        self.assertEqual(Span(2, 4).length, 2)
        for bounds in ((-1, 1), (1, 1), (2, 1), (True, 2)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                Span(*bounds)

    def test_sentence_requires_text_and_integer_position(self) -> None:
        with self.assertRaises(ValueError):
            Sentence("  ", 0)
        with self.assertRaises(ValueError):
            Sentence("text", True)

    def test_edge_scores_must_be_finite(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            Edge(Span(0, 1), Span(0, 1), float("nan"), 0.5)


if __name__ == "__main__":
    unittest.main()
