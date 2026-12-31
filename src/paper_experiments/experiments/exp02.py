"""Experiment 02: ChainAlign ablations."""

from ..datasets import BENCHMARK_CORPORA


def materialize(root, add):
    for ablation in ("a0", "a1", "a2", "a3"):
        base = root / "p0/exp02" / f"{ablation}.toml"
        for corpus in BENCHMARK_CORPORA[:2]:
            add("exp02", f"{ablation}-{corpus}", base, {"corpus": corpus, "documents": None},
                {"corpus", "documents"})
