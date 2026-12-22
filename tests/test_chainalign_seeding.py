"""Numerical and resolution tests for embedding preparation and Seed."""

import unittest

import numpy as np

from aligners.chainalign.config import SeedConfig
from encoders.sentence import build_span_embeddings
from aligners.chainalign.models import Sentence, Span
from aligners.chainalign.seeding import generate_seed_edges, supported_resolutions


class FakeEncoder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return np.tile(np.array([[3.0, 4.0]]), (len(texts), 1))

    def metadata(self):
        return {"name": "fake"}


class EmbeddingAndSeedTests(unittest.TestCase):
    def test_all_ten_default_resolutions_are_supported(self) -> None:
        resolutions = supported_resolutions(5)
        self.assertEqual(len(resolutions), 10)
        self.assertTrue(all(item.source_length + item.target_length <= 5 for item in resolutions))

    def test_span_texts_are_joined_and_embeddings_normalized(self) -> None:
        sentences = [Sentence("one", 0), Sentence("two", 1)]
        encoder = FakeEncoder()
        embeddings = build_span_embeddings(sentences, 3, encoder)

        self.assertEqual(encoder.calls, [["one", "two"], ["one two"]])
        np.testing.assert_allclose(embeddings[1], [[0.6, 0.8], [0.6, 0.8]])
        np.testing.assert_allclose(embeddings[2], [[0.6, 0.8]])

    def test_seed_applies_threshold_top_k_and_hand_calculated_weight(self) -> None:
        source = [Sentence("aa", position) for position in range(3)]
        target = [Sentence("bb", 0), Sentence("cc", 1), Sentence("dd", 2)]
        config = SeedConfig(
            max_total_sentences=2,
            threshold_enabled=True,
            cosine_threshold=0.5,
            band_enabled=False,
            top_k_enabled=True,
            top_k=1,
            use_length_prior=True,
        )
        edges = generate_seed_edges(
            source,
            target,
            {1: np.array([[1.0, 0.0]] * 3)},
            {1: np.array([[0.5, np.sqrt(0.75)], [1.0, 0.0], [0.5, -np.sqrt(0.75)]])},
            config,
        )

        self.assertEqual(len(edges), 3)
        self.assertTrue(all(edge.target == Span(1, 2) for edge in edges))
        self.assertTrue(all(edge.cosine == 1.0 for edge in edges))
        self.assertTrue(all(abs(edge.weight - 1.0) < 1e-12 for edge in edges))

    def test_threshold_includes_equal_score_and_band_excludes_equal_boundary(self) -> None:
        source = [Sentence("aa", 0), Sentence("bb", 1)]
        target = [Sentence("cc", 0), Sentence("dd", 1)]
        config = SeedConfig(
            max_total_sentences=2,
            threshold_enabled=True,
            cosine_threshold=0.5,
            band_enabled=True,
            band_fraction=0.5,
            top_k_enabled=False,
            use_length_prior=False,
        )
        edges = generate_seed_edges(
            source,
            target,
            {1: np.array([[1.0, 0.0], [0.0, 1.0]])},
            {1: np.array([[1.0, 0.0], [0.5, np.sqrt(0.75)]])},
            config,
        )
        positions = {(edge.source.start, edge.target.start) for edge in edges}
        self.assertIn((0, 0), positions)
        self.assertNotIn((0, 1), positions)
        self.assertIn((1, 1), positions)

    def test_seed_rejects_negative_cosine_with_non_integer_exponent(self) -> None:
        config = SeedConfig(
            max_total_sentences=2,
            threshold_enabled=False,
            band_enabled=False,
            top_k_enabled=False,
            cosine_exponent=0.5,
            use_length_prior=False,
        )
        with self.assertRaisesRegex(ValueError, "negative cosine"):
            generate_seed_edges(
                [Sentence("a", 0)],
                [Sentence("b", 0)],
                {1: np.array([[1.0, 0.0]])},
                {1: np.array([[-1.0, 0.0]])},
                config,
            )


if __name__ == "__main__":
    unittest.main()
