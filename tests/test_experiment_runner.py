import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from paper_experiments.runner import main
from paper_experiments.runner import load_documents
from paper_experiments.transforms import insert_sentences, reorder_documents


class RunnerTests(unittest.TestCase):
    def test_fixture_covers_insertion_reorder_and_invalid_gold(self):
        root = Path(__file__).resolve().parents[1] / 'tests/fixtures/paper_experiments'
        documents = {doc.id: doc for doc in load_documents(root / 'manifest.toml', 'fixture')}
        insertion = insert_sentences(documents['short'], documents['donor'].source, 0.5, 0.5)
        self.assertEqual(insertion.document.gold[0], ((0, 2), (0,)))
        reordered = reorder_documents([documents['block_a'], documents['block_b']], ('block_b', 'block_a'))
        self.assertEqual(reordered.gold, (((0,), (1,)), ((1,), (0,))))
        self.assertEqual(documents['null'].gold[-1], ((1,), ()))
        with self.assertRaises(ValueError):
            load_documents(root / 'invalid.toml', 'fixture')

    def test_dtw_cli_scores_fixture_and_records_errors(self):
        root = Path(__file__).resolve().parents[1]
        config = root / "configs/experiments/p0/exp03/dtw.toml"
        manifest = root / "tests/fixtures/paper_experiments/manifest.toml"
        with TemporaryDirectory() as directory, patch("paper_experiments.runner.LabseEncoder") as encoder:
            def encode(texts):
                return np.array([[1.0, 0.0] if len(text.split()) >= 5 else [0.0, 1.0]
                                 for text in texts])
            encoder.return_value.encode.side_effect = encode
            output = Path(directory) / "ok"
            args = ["run", "--config", str(config), "--manifest"]
            self.assertEqual(main([*args, str(manifest), "--output-dir", str(output)]), 0)
            record = json.loads((output / "results.json").read_text())[0]
            self.assertEqual(record["pairs"], [[[0, 1], [0]]])
            self.assertEqual(record["strict"]["recall_match"], 1)
            steps = record['diagnostics']['dtw']['steps']
            self.assertEqual((steps[-1]['source_start'] + steps[-1]['source_size'],
                              steps[-1]['target_start'] + steps[-1]['target_size']), (2, 1))
            self.assertAlmostEqual(sum(step['score'] for step in steps), record['diagnostics']['dtw']['score'])
            error = Path(directory) / "error"
            self.assertEqual(main([*args, str(manifest.with_suffix(".missing")), "--output-dir", str(error)]), 2)
            self.assertEqual(json.loads((error / "status.json").read_text())["status"], "error")


class EffectiveConfigTests(unittest.TestCase):
    def test_explicit_defaults_compare_equal_and_changes_are_visible(self):
        from paper_experiments.runner import compare_effective, read_effective
        root = Path(__file__).resolve().parents[1]
        config = root / 'configs/experiments/p0/exp01/vecalign-labse.toml'
        with TemporaryDirectory() as tmp:
            explicit = Path(tmp) / 'explicit.toml'
            # Preserve the alignment file location by using an absolute path.
            alignment = root / 'configs/chainalign/parallel.toml'
            text = config.read_text().replace('../../../chainalign/parallel.toml', str(alignment))
            explicit.write_text(text + '\n[parameters]\nalignment_max_size = 4\n')
            default = read_effective(config)
            selected = read_effective(explicit)
            self.assertEqual(compare_effective(default, selected), {})
            explicit.write_text(text.replace('documents = ["short"]', 'documents = ["null"]') + '\n[parameters]\nalignment_max_size = 8\n')
            changes = compare_effective(default, read_effective(explicit))
            self.assertEqual(changes['parameters.alignment_max_size'], [4, 8])
            self.assertEqual(changes['documents'], [['short'], ['null']])

    def test_reject_unknown_parameter_before_loading_encoder(self):
        from paper_experiments.runner import read_effective
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bad.toml'
            path.write_text('experiment="exp01"\nsystem="vecalign"\ncorpus="fixture"\nalignment_config="' + str(root / 'configs/chainalign/parallel.toml') + '"\n[parameters]\nalignmnt_max_size=4\n')
            with self.assertRaisesRegex(ValueError, 'unknown.*alignmnt'):
                read_effective(path)


class PredictionValidationTests(unittest.TestCase):
    def test_repeated_or_unsorted_sentence_indices_are_rejected(self):
        from paper_experiments.runner import validate_predictions
        self.assertIsNone(validate_predictions([((0, 1), (0,)), ((2,), ())], 3, 1))
        with self.assertRaisesRegex(ValueError, 'reused'):
            validate_predictions([((0,), (0,)), ((0,), ())], 2, 1)
        with self.assertRaisesRegex(ValueError, 'ordered'):
            validate_predictions([((1, 0), (0,))], 2, 1)
        with self.assertRaisesRegex(ValueError, 'range'):
            validate_predictions([((2,), (0,))], 2, 1)
