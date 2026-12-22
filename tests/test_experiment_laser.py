from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from encoders.laser import prepare_spans


class LaserSpanTests(unittest.TestCase):
    def test_checksum_mismatch_rejected_before_encoder_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / 'model.pt'
            model.write_bytes(b'model')
            with patch('encoders.laser.subprocess.run') as run:
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    prepare_spans(['text'], laser_root=directory, checkpoint=model,
                                  tokenizer='unused', checkpoint_sha256='0' * 64, max_span=1)
                run.assert_not_called()

    def test_cli_receives_ordered_spans_and_returns_length_blocks(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "encoders.laser.subprocess.run"
        ) as run:
            def embed(command, **kwargs):
                self.assertIn("--cpu", command)
                path = Path(command[command.index("--input") + 1])
                self.assertEqual(path.read_text().splitlines(), ["eins", "zwei", "eins zwei"])
                output = command[command.index("--output") + 1]
                np.array([[1, 0], [0, 1], [1, 1]], dtype="<f4").tofile(output)
                return run.return_value
            run.return_value.returncode = 0
            run.side_effect = embed
            result = prepare_spans(
                ["eins", "zwei"], laser_root=directory, checkpoint="model.pt",
                tokenizer="model.spm", max_span=2, dimension=2,
            )
        np.testing.assert_array_equal(result[1], [[1, 0], [0, 1]])
        np.testing.assert_array_equal(result[2], [[1, 1]])

    def test_alternative_backend_uses_worker(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            'encoders.laser.subprocess.run'
        ) as run:
            def embed(command, **kwargs):
                self.assertEqual(command[1:3], ['-m', 'encoders.laser_worker'])
                if command[3] == 'encode':
                    np.array([[1., 2.]], dtype='<f4').tofile(command[5])
                return run.return_value
            run.return_value.returncode = 0
            run.side_effect = embed
            result = prepare_spans(['one'], laser_root=directory, checkpoint='model',
                                   tokenizer='spm', max_span=1, dimension=2,
                                   backend='laserembeddings', python_executable='encoder-python',
                                   tokenizer_python='tokenizer-python')
        np.testing.assert_array_equal(result[1], [[1, 2]])
