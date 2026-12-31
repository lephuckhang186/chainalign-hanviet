"""Experiment 03: full-grid DTW comparisons."""

from ..datasets import BENCHMARK_CORPORA


def materialize(root, add):
    for corpus in BENCHMARK_CORPORA:
        add("exp03", f"dtw-{corpus}", root / "p0/exp03/dtw.toml",
            {"corpus": corpus, "documents": None}, {"corpus", "documents"})
