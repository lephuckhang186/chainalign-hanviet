"""Prewarm reusable LaBSE span vectors for EXP-01/02 Text+Berg and MAC."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from aligners.chainalign.config import AlignmentConfig, ChainConfig, EmbeddingConfig, ExtendConfig, SeedConfig
from encoders.cache import CachedSentenceEncoder
from encoders.labse import LabseEncoder
from paper_experiments.runner import load_documents, prepare_document, read_effective


def alignment_config(condition):
    sections = deepcopy(condition["alignment"])
    if sections["seed"]["resolutions"] is not None:
        sections["seed"]["resolutions"] = tuple(tuple(item) for item in sections["seed"]["resolutions"])
    return AlignmentConfig(
        EmbeddingConfig(**sections["embedding"]),
        SeedConfig(**sections["seed"]),
        ChainConfig(**sections["chain"]),
        ExtendConfig(**sections["extend"]),
    )


def max_span(condition, config):
    system = condition["system"]
    parameters = condition["parameters"]
    if system == "sentalign":
        return parameters["max_concatenations"]
    if system == "vecalign":
        return parameters["alignment_max_size"]
    if system == "bertalign":
        return parameters["max_align"] - 1
    return config.seed.max_total_sentences - 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path,
                        default=Path("configs/experiments/materialized"))
    parser.add_argument("--manifest", type=Path, default=Path("data/benchmarks/manifest.toml"))
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--corpora", nargs="+", choices=("textberg", "mac_test"),
                        default=("textberg", "mac_test"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    config_root = args.config_root.resolve()
    manifest = args.manifest.resolve()
    cache_root = args.cache_root.resolve()
    output = args.output.resolve() if args.output else None
    available_threads = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                         else (os.cpu_count() or 1))
    threads = args.threads or available_threads
    if threads < 1 or threads > available_threads:
        parser.error(f"--threads must be in 1..{available_threads}")
    thread_environment = {name: str(threads) for name in
                          ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                           "NUMEXPR_NUM_THREADS")}
    os.environ.update(thread_environment)
    if output is None and not args.dry_run:
        parser.error("--output is required unless --dry-run is set")

    chain_condition = read_effective(config_root / "exp01" / "chainalign-textberg.toml")
    sent_condition = read_effective(config_root / "exp01" / "sentalign-textberg.toml")
    chain_config = alignment_config(chain_condition)
    sent_config = alignment_config(sent_condition)
    if chain_config.embedding != sent_config.embedding:
        raise SystemExit("ChainAlign and SentAlign LaBSE settings differ; cannot share a cache")

    compatible = []
    for experiment in ("exp01", "exp02"):
        for config_path in sorted((config_root / experiment).glob("*.toml")):
            condition = read_effective(config_path)
            if condition.get("encoder", "labse") != "labse":
                continue
            if condition["corpus"] not in {"textberg", "mac_test"}:
                continue
            config = alignment_config(condition)
            if config.embedding != chain_config.embedding:
                raise SystemExit(f"LaBSE settings differ in {config_path}")
            if condition["system"] == "sentalign":
                available_span = max_span(sent_condition, sent_config)
            else:
                available_span = max_span(chain_condition, chain_config)
            if max_span(condition, config) > available_span:
                raise SystemExit(f"cache does not cover required span size in {config_path}")
            compatible.append((config_path, condition, config))

    if len(compatible) != 16:
        raise SystemExit(f"expected 16 compatible EXP-01/02 Text+Berg and MAC conditions, got {len(compatible)}")

    if args.dry_run:
        print(json.dumps({
            "status": "dry-run-ok",
            "manifest": str(manifest),
            "cache_root": str(cache_root),
            "corpora": list(args.corpora),
            "threads_requested": threads,
            "available_threads": available_threads,
            "compatible_configurations": [str(path) for path, _, _ in compatible],
            "embedding_settings": chain_config.embedding.__dict__,
        }, ensure_ascii=False, indent=2))
        return 0
    import torch
    torch.set_num_threads(threads)
    from threadpoolctl import threadpool_limits
    thread_limits = threadpool_limits(limits=threads)

    warm_counts = {corpus: {"documents": 0, "generic_spans": 0, "sentalign_spans": 0}
                   for corpus in args.corpora}
    progress_path = cache_root / "prewarm-progress.jsonl"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with CachedSentenceEncoder(LabseEncoder(chain_config), cache_root) as cache:
        for corpus in warm_counts:
            documents = load_documents(manifest, corpus)
            base_condition = {**chain_condition, "corpus": corpus}
            sent_for_corpus = {**sent_condition, "corpus": corpus}
            for index, document in enumerate(documents, start=1):
                prepare_document(document, base_condition, chain_config, cache)
                warm_counts[corpus]["generic_spans"] += sum(
                    max(0, len(side) - size + 1)
                    for side in (document.source, document.target)
                    for size in range(1, max_span(base_condition, chain_config) + 1)
                )
                prepare_document(document, sent_for_corpus, sent_config, cache)
                warm_counts[corpus]["sentalign_spans"] += sum(
                    max(0, len(side) - size + 1)
                    for side in (document.source, document.target)
                    for size in range(1, max_span(sent_for_corpus, sent_config) + 1)
                )
                warm_counts[corpus]["documents"] += 1
                cache_report = cache.report()
                progress = {
                    "run_id": run_id,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "corpus": corpus,
                    "document": document.id,
                    "documents_in_corpus": len(documents),
                    "document_index": index,
                    "generic_spans": sum(
                        max(0, len(side) - size + 1)
                        for side in (document.source, document.target)
                        for size in range(1, max_span(base_condition, chain_config) + 1)
                    ),
                    "sentalign_spans": sum(
                        max(0, len(side) - size + 1)
                        for side in (document.source, document.target)
                        for size in range(1, max_span(sent_for_corpus, sent_config) + 1)
                    ),
                    "cache_vectors": cache_report["entry_count"],
                    "cache_misses_this_process": cache_report["misses_this_process"],
                }
                with progress_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(progress, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                print(f"prewarmed {corpus} {index}/{len(documents)} {document.id} "
                      f"cache_vectors={progress['cache_vectors']}", flush=True)
        report = cache.report()

    cache_path = Path(report["path"])
    def file_info(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return {"path": str(path), "size_bytes": path.stat().st_size,
                "sha256": digest.hexdigest()}

    file_manifest = {
        "database": file_info(cache_path),
        "progress": file_info(progress_path),
    }
    report["file_size_bytes"] = file_manifest["database"]["size_bytes"]
    report["file_sha256"] = file_manifest["database"]["sha256"]
    payload = {
        "status": "ok",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "corpora": list(args.corpora),
        "threads_requested": threads,
        "torch_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "thread_environment": thread_environment,
        "compatible_configurations": [str(path) for path, _, _ in compatible],
        "prewarmed": warm_counts,
        "embedding_cache": report,
        "file_manifest": file_manifest,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    del thread_limits
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
