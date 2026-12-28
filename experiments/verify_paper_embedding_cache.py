"""Compare uncached, cache-populating, and cache-hit fixture results."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from paper_experiments.runner import run_condition


def read_records(path):
    return json.loads((path / "results.json").read_text(encoding="utf-8"))


def comparable(records):
    return [
        {
            "document": row["document"],
            "pairs": row["pairs"],
            "strict": row["strict"],
            "lax": row["lax"],
            "strict_metrics": row["strict_metrics"],
            "lax_metrics": row["lax_metrics"],
        }
        for row in records
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("configs/experiments/p0/exp01/chainalign.toml"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("tests/fixtures/paper_experiments/manifest.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args(argv)

    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    threads = args.threads or available
    if threads < 1 or threads > available:
        parser.error(f"--threads must be in 1..{available}")
    thread_environment = {name: str(threads) for name in
                          ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                           "NUMEXPR_NUM_THREADS")}
    os.environ.update(thread_environment)
    import torch
    torch.set_num_threads(threads)
    from threadpoolctl import threadpool_limits
    thread_limits = threadpool_limits(limits=threads)

    with tempfile.TemporaryDirectory(prefix="paper-embedding-cache-check-") as temporary:
        root = Path(temporary)
        cache = root / "cache"
        baseline_dir = root / "uncached"
        cold_dir = root / "cached-cold"
        warm_dir = root / "cached-warm"
        baseline = run_condition(args.config, args.manifest, baseline_dir)
        cold = run_condition(args.config, args.manifest, cold_dir, embedding_cache=cache)
        warm = run_condition(args.config, args.manifest, warm_dir, embedding_cache=cache)

        expected = comparable(read_records(baseline_dir))
        cold_result = comparable(read_records(cold_dir))
        warm_result = comparable(read_records(warm_dir))
        if expected != cold_result or expected != warm_result:
            raise SystemExit("cached fixture predictions or strict/lax metrics differ from uncached output")
        if cold["embedding_cache"]["misses_this_process"] <= 0:
            raise SystemExit("cold cache run did not populate the cache")
        if warm["embedding_cache"]["misses_this_process"] != 0:
            raise SystemExit("warm cache run did not reuse every fixture vector")

        result = {
            "status": "accepted",
            "config": str(args.config),
            "manifest": str(args.manifest),
            "documents": len(expected),
            "threads_requested": threads,
            "torch_threads": torch.get_num_threads(),
            "cpu_count": os.cpu_count(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "thread_environment": thread_environment,
            "uncached_matches_cached_cold": True,
            "uncached_matches_cached_warm": True,
            "cold_cache": cold["embedding_cache"],
            "warm_cache": warm["embedding_cache"],
            "strict_lax_scores_and_predictions": expected,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    del thread_limits
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
