import unittest
from pathlib import Path

import numpy as np

from paper_experiments.config_io import load_config
from encoders.labse import prepare_spans


class RecordingEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return np.array([[float(len(text)), 1.0] for text in texts])


class SpanTests(unittest.TestCase):
    def test_span_order_and_normalization(self):
        config = load_config(Path('configs/chainalign/parallel.toml'))
        encoder = RecordingEncoder()
        spans = prepare_spans(['a', 'bb', 'ccc'], config, max_span=2, encoder=encoder)
        self.assertEqual(encoder.calls, [['a', 'bb', 'ccc'], ['a bb', 'bb ccc']])
        self.assertEqual(spans[1].shape, (3, 2))
        self.assertEqual(spans[2].shape, (2, 2))
        np.testing.assert_allclose(np.linalg.norm(spans[1], axis=1), 1)

    def test_empty_and_invalid_max_span(self):
        config = load_config(Path('configs/chainalign/parallel.toml'))
        self.assertEqual(prepare_spans([], config, max_span=2), {})
        with self.assertRaises(ValueError):
            prepare_spans(['x'], config, max_span=0)

    def test_labse_receives_locked_model_and_tokenizer_settings(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        from encoders.sentence import LabseEncoder
        config = load_config(Path('configs/chainalign/parallel.toml'))
        model = MagicMock()
        model.tokenizer.truncation_side = 'left'
        model.encode.return_value = np.ones((1, 3), dtype=np.float32)
        constructor = MagicMock(return_value=model)
        with patch.dict(sys.modules, {'sentence_transformers': SimpleNamespace(SentenceTransformer=constructor)}):
            encoder = LabseEncoder(config)
            result = encoder.encode(['hello'])
        constructor.assert_called_once_with(config.embedding.model_id, revision=config.embedding.revision,
                                            device='cpu', token=False)
        self.assertEqual(model.max_seq_length, 256)
        self.assertEqual(model.tokenizer.truncation_side, 'right')
        self.assertEqual(model.encode.call_args.kwargs['batch_size'], 16)
        self.assertTrue(model.encode.call_args.kwargs['normalize_embeddings'])
        self.assertEqual(result.shape, (1, 3))
