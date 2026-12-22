#!/usr/bin/env bash
set -euo pipefail

output_root=${1:-"benchmark-priority/threadcheck-$(date -u +%Y%m%dT%H%M%SZ)"}
fixture_config=${2:-configs/experiments/p0/exp01/chainalign.toml}
fixture_manifest=${3:-tests/fixtures/paper_experiments/manifest.toml}

export PYTHONPATH=src
export HF_HUB_DISABLE_XET=1

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python3 -m paper_experiments.runner run \
    --config "$fixture_config" --manifest "$fixture_manifest" \
    --output-dir "$output_root/threads-1"

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  python3 -m paper_experiments.runner run \
    --config "$fixture_config" --manifest "$fixture_manifest" \
    --output-dir "$output_root/threads-2"

python3 -c 'import json, sys
from pathlib import Path
root = Path(sys.argv[1])
one = json.loads((root / "threads-1" / "results.json").read_text())[0]
two = json.loads((root / "threads-2" / "results.json").read_text())[0]
assert one["pairs"] == two["pairs"], (one["pairs"], two["pairs"])
assert one["strict_metrics"] == two["strict_metrics"]
assert one["lax_metrics"] == two["lax_metrics"]
print(json.dumps({"thread1_pairs": one["pairs"], "thread2_pairs": two["pairs"],
                  "strict_f1": one["strict_metrics"]["f1"],
                  "lax_f1": one["lax_metrics"]["f1"],
                  "predictions_identical": True, "metrics_identical": True}))' \
  "$output_root"
