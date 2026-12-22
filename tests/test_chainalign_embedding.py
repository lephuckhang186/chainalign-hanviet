"""Encoder construction tests without downloading the LaBSE checkpoint."""

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from paper_experiments.config_io import load_config
from encoders.sentence import LabseEncoder


class LabseEncoderTests(unittest.TestCase):
    def test_full_alignment_config_is_applied_to_sentence_transformer(self) -> None:
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs" / "chainalign" / "parallel.toml")
        model = SimpleNamespace(tokenizer=SimpleNamespace(truncation_side=None))
        constructor = Mock(return_value=model)
        fake_sentence_transformers = ModuleType("sentence_transformers")
        fake_sentence_transformers.SentenceTransformer = constructor

        with patch.dict(sys.modules, {"sentence_transformers": fake_sentence_transformers}):
            encoder = LabseEncoder(config)

        constructor.assert_called_once_with(
            config.embedding.model_id,
            revision=config.embedding.revision,
            device=config.embedding.device,
            token=False,
        )
        self.assertEqual(model.max_seq_length, config.embedding.max_sequence_length)
        self.assertEqual(model.tokenizer.truncation_side, config.embedding.truncation)
        self.assertEqual(encoder.config, config.embedding)


if __name__ == "__main__":
    unittest.main()
