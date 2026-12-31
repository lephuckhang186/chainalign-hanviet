"""CLI contract tests using a deterministic encoder fixture."""

import json
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from chainalign_cli.__main__ import run_cli


class DeterministicEncoder:
    def encode(self, texts):
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    def metadata(self):
        return {"model_id": "deterministic-test-encoder"}


def encoder_factory(config):
    return DeterministicEncoder()


class CliContractTests(unittest.TestCase):
    def test_cli_writes_provenance_pairs_and_effective_toml(self) -> None:
        config = Path(__file__).resolve().parents[1] / "configs" / "chainalign" / "parallel.toml"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            target = root / "target.jsonl"
            output = root / "result"
            source.write_text(
                '{"text":"天地玄黃。","sentence_id":"s0","segment_id":"seg-s","raw_locator":"line:1"}\n',
                encoding="utf-8",
            )
            target.write_text(
                '{"text":"Trời đất huyền hoàng.","sentence_id":"t0","segment_id":"seg-t","raw_locator":"line:8"}\n',
                encoding="utf-8",
            )

            code = run_cli(
                ["--source", str(source), "--target", str(target), "--config", str(config), "--output-dir", str(output)],
                encoder_factory,
            )

            self.assertEqual(code, 0)
            report = json.loads((output / "alignment.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["pairs"]), 1)
            self.assertEqual(report["pairs"][0]["origin"], "anchor")
            self.assertEqual(report["sentences"]["source"][0]["raw_locator"], "line:1")
            self.assertEqual(report["sentences"]["target"][0]["segment_id"], "seg-t")
            self.assertEqual(report["run"]["embedding"]["model_id"], "deterministic-test-encoder")
            self.assertTrue((output / "config.effective.toml").is_file())

    def test_invalid_jsonl_reports_input_line_and_does_not_create_output(self) -> None:
        config = Path(__file__).resolve().parents[1] / "configs" / "chainalign" / "parallel.toml"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            target = root / "target.jsonl"
            output = root / "result"
            source.write_text('{"text":"ok"}\n{invalid}\n', encoding="utf-8")
            target.write_text("", encoding="utf-8")

            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = run_cli(
                    ["--source", str(source), "--target", str(target), "--config", str(config), "--output-dir", str(output)],
                    encoder_factory,
                )

            self.assertEqual(code, 2)
            self.assertIn("source.jsonl:2", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_empty_input_is_valid_and_does_not_load_encoder(self) -> None:
        config = Path(__file__).resolve().parents[1] / "configs" / "chainalign" / "parallel.toml"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            target = root / "target.jsonl"
            output = root / "result"
            source.write_text("", encoding="utf-8")
            target.write_text('{"text":"đích"}\n', encoding="utf-8")

            def encoder_must_not_load(_):
                raise AssertionError("encoder must not load for empty-side input")

            code = run_cli(
                ["--source", str(source), "--target", str(target), "--config", str(config), "--output-dir", str(output)],
                encoder_must_not_load,
            )

            self.assertEqual(code, 0)
            report = json.loads((output / "alignment.json").read_text(encoding="utf-8"))
            self.assertEqual(report["pairs"], [])
            self.assertEqual(report["unaligned"]["target"], [0])

    def test_existing_output_directory_is_preserved(self) -> None:
        config = Path(__file__).resolve().parents[1] / "configs" / "chainalign" / "parallel.toml"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            target = root / "target.jsonl"
            output = root / "result"
            source.write_text("", encoding="utf-8")
            target.write_text("", encoding="utf-8")
            output.mkdir()
            marker = output / "keep.txt"
            marker.write_text("keep", encoding="utf-8")

            code = run_cli(
                ["--source", str(source), "--target", str(target), "--config", str(config), "--output-dir", str(output)],
                encoder_factory,
            )

            self.assertEqual(code, 2)
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
