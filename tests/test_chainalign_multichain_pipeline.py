"""Multi-chain alignment integration tests with fixed sentence embeddings."""

import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from chainalign_cli.config_io import load_config
from aligners.chainalign.multichain import align_multiple_chains
from aligners.chainalign.models import Edge, Sentence, Span
from aligners.chainalign.aligner import align_from_embeddings
from chainalign_cli.pipeline import align_sentences
from encoders.sentence import build_span_embeddings


def edge(source_start: int, target_start: int, weight: float) -> Edge:
    return Edge(Span(source_start, source_start + 1), Span(target_start, target_start + 1), 0.9, weight)


class MultiChainPipelineTests(unittest.TestCase):
    def test_internal_extensions_preserve_all_anchors_without_sentence_reuse(self) -> None:
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs" / "chainalign" / "reordered.toml")
        edges = [
            edge(0, 4, 0.9),
            edge(2, 6, 0.9),
            edge(4, 0, 0.8),
            edge(6, 2, 0.8),
        ]
        sentences = tuple(Sentence(f"s{index}", index) for index in range(8))
        targets = tuple(Sentence(f"t{index}", index) for index in range(8))
        embeddings = {
            1: np.array([[1.0, 0.0]] * 8),
            2: np.array([[1.0, 0.0]] * 7),
        }

        pairs, chains = align_multiple_chains(
            edges, sentences, targets, embeddings, embeddings, config
        )

        self.assertEqual(len(chains), 2)
        self.assertTrue(all(pair.origin == "anchor" for pair in pairs if pair.source.start in {0, 2, 4, 6}))
        source_positions = [
            position for pair in pairs for position in range(pair.source.start, pair.source.end)
        ]
        target_positions = [
            position for pair in pairs for position in range(pair.target.start, pair.target.end)
        ]
        self.assertEqual(len(source_positions), len(set(source_positions)))
        self.assertEqual(len(target_positions), len(set(target_positions)))
        self.assertEqual(sum(pair.origin == "extend" for pair in pairs), 2)

    def test_pipeline_dispatches_reordered_config_to_multi_chain(self) -> None:
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs" / "chainalign" / "reordered.toml")
        config = replace(
            config,
            seed=replace(
                config.seed,
                max_total_sentences=2,
                resolutions=((1, 1),),
                cosine_threshold=0.8,
                band_enabled=False,
                top_k=1,
            ),
            chain=replace(config.chain, max_gap=0),
        )
        vectors = {
            "s0": np.array([1.0, 0.0, 0.0, 0.0]),
            "s1": np.array([0.0, 1.0, 0.0, 0.0]),
            "s2": np.array([0.0, 0.0, 1.0, 0.0]),
            "s3": np.array([0.0, 0.0, 0.0, 1.0]),
            "t0": np.array([0.0, 0.0, 1.0, 0.0]),
            "t1": np.array([0.0, 0.0, 0.0, 1.0]),
            "t2": np.array([1.0, 0.0, 0.0, 0.0]),
            "t3": np.array([0.0, 1.0, 0.0, 0.0]),
        }

        class FixedEncoder:
            def encode(self, texts):
                return np.stack([vectors[text] for text in texts]).astype(np.float32)

            def metadata(self):
                return {"model_id": "fixed-test-encoder"}

        source = tuple(Sentence(f"s{i}", i) for i in range(4))
        target = tuple(Sentence(f"t{i}", i) for i in range(4))

        outcome = align_sentences(source, target, config, FixedEncoder(), "s", "t", "test")
        source_vectors = build_span_embeddings(source, config.seed.max_total_sentences, FixedEncoder())
        target_vectors = build_span_embeddings(target, config.seed.max_total_sentences, FixedEncoder())
        replay = align_from_embeddings(source, target, config, source_vectors, target_vectors)
        self.assertEqual(replay.result, outcome.result)
        self.assertEqual(replay.metadata["counts"], outcome.metadata["counts"])

        self.assertEqual(
            {(pair.source.start, pair.target.start) for pair in outcome.result.pairs},
            {(0, 2), (1, 3), (2, 0), (3, 1)},
        )
        self.assertEqual({pair.chain_id for pair in outcome.result.pairs}, {0, 1})
        self.assertEqual(outcome.result.unaligned_source, ())
        self.assertEqual(outcome.result.unaligned_target, ())

        single_config = replace(config, chain=replace(config.chain, mode="single"))
        single = align_sentences(source, target, single_config, FixedEncoder(), "s", "t", "test")
        single_replay = align_from_embeddings(source, target, single_config, source_vectors, target_vectors)
        self.assertEqual(single_replay.result, single.result)
        self.assertEqual(single_replay.metadata["counts"], single.metadata["counts"])


if __name__ == "__main__":
    unittest.main()
