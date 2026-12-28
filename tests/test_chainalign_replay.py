"""Replay tests for effective TOML configuration and stable outputs."""

import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from chainalign_cli.__main__ import run_cli
from chainalign_cli.config_io import load_config, write_effective_config


class ReplayEncoder:
    def encode(self, texts):
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    def metadata(self):
        return {"model_id": "replay-fixture"}


def create_encoder(_config):
    return ReplayEncoder()


class ReplayTests(unittest.TestCase):
    def test_effective_config_replays_pairs_with_filters_disabled(self) -> None:
        root = Path(__file__).resolve().parents[1]
        base = load_config(root / "configs" / "chainalign" / "parallel.toml")
        seed = replace(
            base.seed,
            threshold_enabled=False,
            band_enabled=False,
            top_k_enabled=False,
        )
        config = replace(base, seed=seed)
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            source = temp / "source.jsonl"
            target = temp / "target.jsonl"
            effective = temp / "effective.toml"
            source.write_text('{"text":"天地玄黃。","sentence_id":"s0"}\n', encoding="utf-8")
            target.write_text('{"text":"Trời đất huyền hoàng.","sentence_id":"t0"}\n', encoding="utf-8")
            write_effective_config(config, effective)

            reports = []
            for name in ("first", "second"):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = run_cli(
                        [
                            "--source", str(source),
                            "--target", str(target),
                            "--config", str(effective),
                            "--output-dir", str(temp / name),
                        ],
                        create_encoder,
                    )
                self.assertEqual(code, 0, stderr.getvalue())
                reports.append(json.loads((temp / name / "alignment.json").read_text(encoding="utf-8")))

            self.assertEqual(reports[0]["pairs"], reports[1]["pairs"])
            self.assertEqual(reports[0]["unaligned"], reports[1]["unaligned"])
            self.assertEqual(reports[0]["run"]["effective_config"], reports[1]["run"]["effective_config"])
            self.assertEqual(reports[0]["run"]["input_sha256"], reports[1]["run"]["input_sha256"])
            self.assertFalse(reports[0]["run"]["effective_config"]["seed"]["band_enabled"])


if __name__ == "__main__":
    unittest.main()
