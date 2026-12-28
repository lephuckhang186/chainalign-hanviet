"""Run the complete EXP-06 matrix through the resumable Colab dispatcher."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import tomllib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from paper_experiments.colab_benchmark import SpanInputs, build_plan, execute
from experiments.prepare_paper_matrix import materialize


def main() -> None:
    manifest = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(
        "data/chainalign-paper-benchmarks/manifest.toml"
    )
    run_root = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else Path(
        "experiments/outputs/paper/exp06-colab-20261223"
    )
    manifest_data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    cache = SpanInputs(manifest.parent, manifest_data["input_manifest_sha256"], {})
    matrix_root = Path(tempfile.mkdtemp(prefix="chainalign-exp06-", dir=PROJECT_ROOT)) / "matrix"
    materialize(matrix_root, manifest)
    configs = sorted((matrix_root / "exp06").glob("*.toml"))

    identity = hashlib.sha256()
    for source in sorted((PROJECT_ROOT / "src").rglob("*.py")):
        identity.update(source.relative_to(PROJECT_ROOT).as_posix().encode() + b"\0")
        identity.update(source.read_bytes())
    plan = build_plan(
        configs, manifest, cache, allow_encode=False, code_identity=identity.hexdigest()
    )
    for item in plan:
        print(item["id"], item["status"], item["strategy"], item["reason"], flush=True)

    provenance = {
        "run_id": run_root.name,
        "code_sha256": identity.hexdigest(),
        "cache_root": str(manifest.parent),
        "profiles": {},
        "runtime": "Colab CPU",
    }
    rows = execute(run_root, plan, manifest, cache, "resume", provenance=provenance)
    print(json.dumps({"conditions": len(rows), "run_root": str(run_root)}, indent=2))


if __name__ == "__main__":
    main()
