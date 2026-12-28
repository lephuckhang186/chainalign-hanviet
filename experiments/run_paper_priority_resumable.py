"""Run the EXP-01/02 Text+Berg and MAC priority queue one condition at a time.

Each runner result is durable before the next condition starts. Failed or
interrupted output directories are archived before a retry, and the per-EXP
summary is refreshed after every condition.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from statistics import mean

from paper_experiments.runner import read_effective
from paper_experiments.scoring import Counts, micro


FULL_COUNTS = {"exp01": 15, "exp02": 8, "exp03": 3, "exp04": 70, "exp05": 3, "exp06": 20}
SUMMARY_FIELDS = [
    "config", "status", "runner_exitcode", "exitcode", "experiment", "system", "corpus",
    "strict_precision", "strict_recall", "strict_f1", "lax_precision", "lax_recall", "lax_f1",
    "median_seconds", "successful_samples",
]
DOCUMENT_FIELDS = [
    "condition", "corpus", "system", "document", "strict_precision", "strict_recall",
    "strict_f1", "lax_precision", "lax_recall", "lax_f1",
]


def condition_counts(config_root):
    return {
        experiment: len(list((config_root / experiment).glob("*.toml")))
        for experiment in FULL_COUNTS
    }


def priority_configs(config_root):
    exp01 = {path.stem: path for path in (config_root / "exp01").glob("*.toml")}
    exp02 = {path.stem: path for path in (config_root / "exp02").glob("*.toml")}
    first = [exp01["chainalign-textberg"], exp01["chainalign-mac_test"]]
    system_order = {name: index for index, name in enumerate(
        ("bertalign", "sentalign", "vecalign-labse", "vecalign-laser")
    )}
    corpus_order = {"textberg": 0, "mac_test": 1}
    other_exp01 = [
        path for name, path in exp01.items()
        if name not in {"chainalign-textberg", "chainalign-mac_test"}
        and (name.endswith("-textberg") or name.endswith("-mac_test"))
    ]
    other_exp01.sort(key=lambda path: (
        system_order[path.stem.rsplit("-", 1)[0]],
        corpus_order["textberg" if path.stem.endswith("-textberg") else "mac_test"],
    ))
    exp02_priority = [
        exp02[f"{variant}-{corpus}"]
        for variant in ("a0", "a1", "a2", "a3")
        for corpus in ("textberg", "mac_test")
    ]
    return first + other_exp01 + exp02_priority


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def make_row(config, run_dir, status, runner_exitcode, run_id):
    row = {
        "config": str(config),
        **status,
        "runner_exitcode": runner_exitcode,
        "run_id": run_id,
        "run_dir": str(run_dir),
    }
    if runner_exitcode or status.get("status") != "ok":
        row["status"] = status.get("status", "worker_exit")
        if row["status"] == "ok":
            row["status"] = "error"
        return row

    effective = read_effective(config)
    row["experiment"] = effective["experiment"]
    row["system"] = effective["system"]
    row["corpus"] = effective["corpus"]
    results_path = run_dir / "results.json"
    if results_path.is_file():
        records = json.loads(results_path.read_text(encoding="utf-8"))
        for metric in ("strict", "lax"):
            counts = [Counts(**record[metric]) for record in records]
            values = (
                {name: mean(item.metrics()[name] for item in counts)
                 for name in ("precision", "recall", "f1")}
                if effective["corpus"] == "opus_books" else micro(counts).metrics()
            )
            row.update({f"{metric}_{name}": value for name, value in values.items()})
    return row


def atomic_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                         encoding="utf-8")
    temporary.replace(path)


def refresh_exp(exp_dir, configs):
    history_path = exp_dir / "matrix.jsonl"
    history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()
               if line.strip()] if history_path.is_file() else []
    latest = {}
    for row in history:
        latest[Path(row["config"]).stem] = row
    rows = [latest[path.stem] for path in configs if path.stem in latest]
    temporary = exp_dir / "summary.tsv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, SUMMARY_FIELDS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(exp_dir / "summary.tsv")

    docs = []
    for config in configs:
        row = latest.get(config.stem)
        if not row or row.get("status") != "ok":
            continue
        records_path = exp_dir / config.stem / "results.json"
        if not records_path.is_file():
            continue
        records = json.loads(records_path.read_text(encoding="utf-8"))
        for record in records:
            docs.append({
                "condition": config.stem,
                "corpus": row.get("corpus"),
                "system": row.get("system"),
                "document": record["document"],
                **{f"{metric}_{name}": value
                   for metric in ("strict", "lax")
                   for name, value in record[f"{metric}_metrics"].items()},
            })
    doc_path = exp_dir / "documents.tsv"
    doc_tmp = exp_dir / "documents.tsv.tmp"
    with doc_tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, DOCUMENT_FIELDS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(docs)
    doc_tmp.replace(doc_path)


def append_history(exp_dir, row):
    with (exp_dir / "matrix.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def archive_incomplete(exp_dir, condition, run_dir):
    attempts_root = exp_dir / "attempts" / condition
    attempts_root.mkdir(parents=True, exist_ok=True)
    existing = list(attempts_root.glob("attempt-*"))
    number = len(existing) + 1
    destination = attempts_root / f"attempt-{number:03d}"
    shutil.move(str(run_dir), destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path, default=Path("configs/experiments/materialized"))
    parser.add_argument("--manifest", type=Path, default=Path("data/benchmarks/manifest.toml"))
    parser.add_argument("--output-root", type=Path, default=Path("benchmark-priority"))
    parser.add_argument("--embedding-cache", type=Path,
                        help="reuse prewarmed LaBSE vectors for compatible quality conditions")
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU threads for accuracy runs; defaults to the current affinity")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_root = args.config_root.resolve()
    manifest = args.manifest.resolve()
    output_root = args.output_root.resolve()
    embedding_cache = args.embedding_cache.resolve() if args.embedding_cache else None
    counts = condition_counts(config_root)
    if counts != FULL_COUNTS:
        raise SystemExit(f"materialized condition counts differ: expected={FULL_COUNTS}, actual={counts}")
    configs = priority_configs(config_root)
    if len(configs) != 18:
        raise SystemExit(f"expected 18 EXP-01/02 Text+Berg and MAC conditions, got {len(configs)}")
    if args.dry_run:
        print(json.dumps({"full_counts_by_exp": counts,
                          "priority_count": len(configs),
                          "priority_configs": [str(path) for path in configs]}, indent=2))
        return 0

    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    threads = args.threads or available
    if threads < 1 or threads > available:
        raise SystemExit(f"threads must be in 1..{available}, got {threads}")
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = str(threads)
    try:
        import torch
        torch.set_num_threads(threads)
        torch_threads = torch.get_num_threads()
    except ImportError:
        torch_threads = None

    output_root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-pid{os.getpid()}"
    provenance = {
        "run_id": run_id,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "config_root": str(config_root),
        "condition_counts_by_exp": counts,
        "priority_count": len(configs),
        "priority_order": [str(path) for path in configs],
        "embedding_cache": str(embedding_cache) if embedding_cache else None,
        "python": sys.version,
        "cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "threads_requested": threads,
        "torch_threads": torch_threads,
        "thread_environment": {name: env.get(name) for name in
                                ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                 "NUMEXPR_NUM_THREADS")},
    }
    with (output_root / "run-provenance.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(provenance, ensure_ascii=False) + "\n")

    all_ok = True
    for index, config in enumerate(configs, start=1):
        exp_dir = output_root / config.parent.name
        exp_dir.mkdir(parents=True, exist_ok=True)
        exp_configs = [path for path in configs if path.parent.name == config.parent.name]
        run_dir = exp_dir / config.stem
        status_path = run_dir / "status.json"
        results_path = run_dir / "results.json"
        latest_history = {}
        history_path = exp_dir / "matrix.jsonl"
        if history_path.is_file():
            for line in history_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    latest_history[Path(entry["config"]).stem] = entry
        previous = latest_history.get(config.stem)
        status = read_json(status_path)
        if status.get("status") == "ok" and results_path.is_file():
            if not previous or previous.get("status") != "ok":
                append_history(exp_dir, make_row(config, run_dir, status, 0, run_id))
            refresh_exp(exp_dir, exp_configs)
            print(f"[{index}/{len(configs)}] kept completed {config.stem}", flush=True)
            continue

        if run_dir.exists():
            archived = archive_incomplete(exp_dir, config.stem, run_dir)
            archived_status = read_json(archived / "status.json")
            if not archived_status:
                archived_status = {"status": "interrupted", "message": "no final status.json"}
            archived_row = make_row(config, archived, archived_status,
                                    2 if archived_status["status"] != "ok" else 0, run_id)
            archived_row["attempt_dir"] = str(archived)
            append_history(exp_dir, archived_row)

        print(f"[{index}/{len(configs)}] starting {config.stem}", flush=True)
        command = [sys.executable, "-m", "paper_experiments.runner", "run",
                   "--config", str(config), "--manifest", str(manifest),
                   "--output-dir", str(run_dir)]
        condition = read_effective(config)
        if embedding_cache is not None and condition.get("encoder", "labse") == "labse":
            command.extend(("--embedding-cache", str(embedding_cache)))
        completed = subprocess.run(command, env=env, check=False)
        status = read_json(status_path)
        row = make_row(config, run_dir, status, completed.returncode, run_id)
        append_history(exp_dir, row)
        refresh_exp(exp_dir, exp_configs)
        print(f"[{index}/{len(configs)}] {config.stem}: {row.get('status')} "
              f"strict_f1={row.get('strict_f1')} lax_f1={row.get('lax_f1')}", flush=True)
        if row.get("status") != "ok":
            all_ok = False

    if not all_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
