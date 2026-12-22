"""Single-parameter Seed experiment tests."""

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from paper_experiments.config_io import load_config
from aligners.chainalign.models import Sentence
from aligners.chainalign.seeding import generate_seed_edges, supported_resolutions


class ConfigExperimentTests(unittest.TestCase):
    def test_top_k_is_independent_and_seed_ablation_keeps_extend_resolutions_full(self) -> None:
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs" / "chainalign" / "parallel.toml")
        sentences = [Sentence("ab", position) for position in range(3)]
        source_vectors = {1: np.array([[1.0, 0.0]] * 3)}
        target_vectors = {
            1: np.array([[0.8, 0.6], [1.0, 0.0], [0.8, -0.6]])
        }
        no_top_k = replace(config.seed, max_total_sentences=2, band_enabled=False, top_k_enabled=False)
        top_one = replace(no_top_k, top_k_enabled=True, top_k=1)

        all_edges = generate_seed_edges(sentences, sentences, source_vectors, target_vectors, no_top_k)
        top_edges = generate_seed_edges(sentences, sentences, source_vectors, target_vectors, top_one)

        self.assertEqual(len(all_edges), 9)
        self.assertEqual(len(top_edges), 3)
        self.assertTrue(all(edge.target.start == 1 for edge in top_edges))
        seed_ablation = replace(config.seed, resolutions=((1, 1), (1, 2), (2, 1)))
        self.assertEqual(len(seed_ablation.resolutions), 3)
        self.assertEqual(len(supported_resolutions(config.seed.max_total_sentences)), 10)


if __name__ == "__main__":
    unittest.main()
