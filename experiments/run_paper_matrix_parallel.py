"""Resume paper conditions with a bounded worker pool."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tomllib
import traceback

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from paper_experiments.colab_benchmark import SpanInputs, _json, _status, summarize
from paper_experiments.runner import run_condition


def _event(path: Path, condition_dir: Path, condition_id: str, event: str, **detail) -> None:
    record = {
        "event": event,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "condition": condition_id,
        **detail,
    }
    with (condition_dir / "run.log").open("a", encoding="utf-8") as log:
        log.write(json.dumps(record, ensure_ascii=False) + "\n")
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(record, ensure_ascii=False) + "\n")


def _run_one(payload):
    item, root_text, manifest_text, dataset_text, snapshot, profiles = payload
    root = Path(root_text)
    manifest = Path(manifest_text)
    dataset_root = Path(dataset_text)
    condition_dir = root / item["id"]
    condition_dir.mkdir(parents=True, exist_ok=True)
    status_path = condition_dir / "status.json"
    previous = _status(status_path)
    if (previous.get("identity") == item["identity"] and previous.get("status") == "ok"
            and (item["experiment"] == "exp06"
                 or (condition_dir / "results.json").is_file())):
        return {"id": item["id"], "status": "ok", "reused": True}

    _json(status_path, {"identity": item["identity"], "status": "running"})
    _event(root / "worker-events.jsonl", condition_dir, item["id"], "condition_started")
    cache = SpanInputs(dataset_root, snapshot, profiles)
    try:
        status = run_condition(
            Path(item["config"]),
            manifest,
            condition_dir,
            prepared=cache.prepare if item["strategy"] == "npz" else None,
            progress=lambda index, total, document: _event(
                root / "worker-events.jsonl",
                condition_dir,
                item["id"],
                "document_started",
                document=document,
                document_index=index,
                document_total=total,
            ),
        )
    except Exception as error:
        status = {"status": "error", "type": type(error).__name__, "message": str(error)}
        with (condition_dir / "run.log").open("a", encoding="utf-8") as log:
            log.write(traceback.format_exc())
    _json(status_path, {"identity": item["identity"], **status})
    _event(root / "worker-events.jsonl", condition_dir, item["id"], "condition_finished",
           status=status["status"])
    return {"id": item["id"], "status": status["status"], "reused": False}


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit("usage: run_paper_matrix_parallel.py RUN_ROOT WORKERS [EXPERIMENT ...]")
    root = Path(sys.argv[1]).resolve()
    workers = max(1, int(sys.argv[2]))
    experiments = set(sys.argv[3:] or ("exp04", "exp05"))
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    manifest = Path(run["manifest"]).resolve()
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    profiles = run["profiles"]
    plan = run["conditions"]
    pending = []
    for source in plan:
        item = dict(source)
        if item["experiment"] not in experiments or item["status"] != "ready":
            continue
        current = _status(root / item["id"] / "status.json")
        if current.get("identity") == item["identity"] and current.get("status") == "ok":
            continue
        config = root / "configs" / item["experiment"] / f"{Path(item['config']).stem}.toml"
        if not config.is_file():
            raise FileNotFoundError(config)
        item["config"] = str(config.resolve())
        pending.append(item)

    print(f"Resuming {len(pending)} conditions with {workers} worker processes", flush=True)
    payloads = [
        (item, str(root), str(manifest), str(manifest.parent), data["input_manifest_sha256"], profiles)
        for item in pending
    ]
    outcomes = []
    # Recycle the worker after every condition so CUDA allocations from a
    # previous encoder run cannot accumulate and starve later conditions.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        max_tasks_per_child=1,
    ) as pool:
        futures = [pool.submit(_run_one, payload) for payload in payloads]
        for future in as_completed(futures):
            outcome = future.result()
            outcomes.append(outcome)
            print(json.dumps(outcome, ensure_ascii=False), flush=True)

    # Keep the saved plan pointed at reproducible, in-run TOMLs after the workers finish.
    replacements = {item["id"]: item for item in pending}
    updated_plan = []
    for source in plan:
        item = replacements.get(source["id"], dict(source))
        if item["status"] == "ready":
            item["config"] = str((root / "configs" / item["experiment"] /
                                  f"{Path(item['config']).stem}.toml").resolve())
        updated_plan.append(item)
    run["conditions"] = updated_plan
    _json(root / "run.json", run)
    summarize(root, updated_plan)
    counts = {}
    for result in outcomes:
        counts[result["status"]] = counts.get(result["status"], 0) + 1
    print(json.dumps({"finished": len(outcomes), "counts": counts}, indent=2), flush=True)
    return int(any(result["status"] not in {"ok"} for result in outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
