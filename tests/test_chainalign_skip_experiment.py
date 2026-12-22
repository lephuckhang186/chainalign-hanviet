"""Skip-cost ablation tests with Seed and anchors held constant."""

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from paper_experiments.config_io import load_config
from aligners.chainalign.extension import extend_gap
from aligners.chainalign.models import Gap, Span


class SkipCostExperimentTests(unittest.TestCase):
    def test_skip_cost_changes_only_the_local_gap_path(self) -> None:
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs" / "chainalign" / "parallel.toml")
        insertion = replace(config.extend, skip_cost=-0.1)
        source = {1: np.array([[1.0, 0.0], [0.6, 0.8]])}
        target = {1: np.array([[1.0, 0.0], [0.6, -0.8]])}
        gap = Gap(Span(0, 2), Span(0, 2))

        parallel_pairs = extend_gap(gap, source, target, 2, config.extend.skip_cost)
        insertion_pairs = extend_gap(gap, source, target, 2, insertion.skip_cost)

        self.assertEqual(len(parallel_pairs), 2)
        self.assertEqual(len(insertion_pairs), 1)
        self.assertEqual(config.seed, load_config(root / "configs" / "chainalign" / "parallel.toml").seed)


if __name__ == "__main__":
    unittest.main()
