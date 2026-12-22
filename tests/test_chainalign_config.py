"""Contract tests for the independent ChainAlign TOML configurations."""

from pathlib import Path
import tempfile
import unittest

from paper_experiments.config_io import load_config, write_effective_config


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "chainalign"
MINIMAL_EMBEDDING = (
    '[embedding]\nmodel_id = "example/model"\nrevision = "abc123"\n'
)


class ChainAlignConfigTests(unittest.TestCase):
    def test_three_profiles_are_independent_and_have_expected_differences(self) -> None:
        parallel = load_config(CONFIG_DIR / "parallel.toml")
        insertion = load_config(CONFIG_DIR / "insertion.toml")
        reordered = load_config(CONFIG_DIR / "reordered.toml")

        self.assertTrue(parallel.seed.band_enabled)
        self.assertEqual(parallel.extend.skip_cost, -0.5)
        self.assertFalse(insertion.seed.band_enabled)
        self.assertEqual(insertion.extend.skip_cost, -0.1)
        self.assertEqual(reordered.chain.mode, "multi")
        self.assertEqual(reordered.chain.max_gap, 3)
        self.assertEqual(reordered.chain.predecessor_limit, 200)

    def test_effective_configuration_is_valid_toml_and_can_be_reloaded(self) -> None:
        config = load_config(CONFIG_DIR / "parallel.toml")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "effective.toml"
            write_effective_config(config, path)
            self.assertEqual(load_config(path), config)

    def test_unknown_fields_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.toml"
            path.write_text("[seed]\nunknown = 1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown"):
                load_config(path)

    def test_invalid_numeric_values_are_rejected(self) -> None:
        for text, field in (
            ("[seed]\ntop_k = 0\n", "top_k"),
            ("[seed]\nband_fraction = 0.0\n", "band_fraction"),
            ("[extend]\nskip_cost = 0.1\n", "skip_cost"),
            ("[chain]\nmax_gap = -1\n", "max_gap"),
            (
                '[embedding]\nmodel_id = "example/model"\nrevision = "abc123"\nbatch_size = true\n',
                "batch_size",
            ),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "invalid.toml"
                prefix = "" if text.startswith("[embedding]") else MINIMAL_EMBEDDING
                path.write_text(prefix + text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, field):
                    load_config(path)


if __name__ == "__main__":
    unittest.main()
