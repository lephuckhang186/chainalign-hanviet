"""Experiment 01: baseline comparisons."""

from ..datasets import BENCHMARK_CORPORA


def materialize(root, add):
    for base in sorted((root / "exp01").glob("*.toml")):
        for corpus in BENCHMARK_CORPORA:
            add("exp01", f"{base.stem}-{corpus}", base, {"corpus": corpus}, {"corpus"})
