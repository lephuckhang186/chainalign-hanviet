"""Independent small cases for the embedding entry point and sparse chain."""
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np

from aligners.chainalign.chaining import maximum_weight_chain
from paper_experiments.config_io import load_config
from aligners.chainalign.models import Sentence
from aligners.chainalign.aligner import align_from_embeddings
from aligners.chainalign.seeding import generate_seed_edges
from chaining_reference import exhaustive_chain


class ChainalignEmbeddingTests(unittest.TestCase):
    def test_many_to_one_with_unmatched_source_and_exhaustive_chain(self):
        cfg = load_config(Path('configs/chainalign/parallel.toml'))
        cfg = replace(cfg, seed=replace(cfg.seed, max_total_sentences=3,
            resolutions=((2, 1),), band_enabled=False, top_k_enabled=False,
            cosine_threshold=0.8, use_length_prior=False))
        src = tuple(Sentence(t, i) for i, t in enumerate(('a', 'b', 'extra')))
        tgt = (Sentence('ab', 0),)
        left = {1: np.array([[1., 0.], [1., 0.], [0., 1.]]),
                2: np.array([[1., 0.], [0., 1.]])}
        right = {1: np.array([[1., 0.]])}
        edges = generate_seed_edges(src, tgt, left, right, cfg.seed)
        self.assertEqual(len(edges), 1)
        self.assertAlmostEqual(edges[0].weight, 1.)
        self.assertEqual(maximum_weight_chain(edges), exhaustive_chain(edges))
        output = align_from_embeddings(src, tgt, cfg, left, right).result
        self.assertEqual([(p.source.start, p.source.end, p.target.start, p.target.end)
                          for p in output.pairs], [(0, 2, 0, 1)])
        self.assertEqual(output.unaligned_source, (2,))
        self.assertEqual(output.unaligned_target, ())
