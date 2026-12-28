"""Build context-bound LaBSE span caches with the legacy benchmark snapshot."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from chainalign.config import AlignmentConfig, ChainConfig, EmbeddingConfig, ExtendConfig, SeedConfig
from chainalign.embedding import LabseEncoder
from encoders.document_cache import DocumentSpanCache, sha256_file
from preproduce_experiment import runner
from preproduce_experiment.sentalign import prepare_spans as prepare_sentalign_spans


def make_config(condition):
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
    parameters = condition.get("parameters", {})
    if system == "sentalign":
        return parameters["max_concatenations"]
    if system == "vecalign":
        return parameters["alignment_max_size"]
    if system == "bertalign":
        return parameters["max_align"] - 1
    return config.seed.max_total_sentences - 1


def fsync_json(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)


def file_record(root: Path, path: Path) -> dict[str, object]:
    return {
        "path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path,
                        default=Path("configs/experiments/materialized"))
    parser.add_argument("--manifest", type=Path, default=Path("data/benchmarks/manifest.toml"))
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--corpus", choices=("mac_test", "textberg", "opus_books"), required=True)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-only", action="store_true",
                        help="verify every prewarmed document entry without encoding or storing vectors")
    args = parser.parse_args(argv)

    config_root = args.config_root.resolve()
    manifest = args.manifest.resolve()
    cache_root = args.cache_root.resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    corpus_root = cache_root / args.corpus
    corpus_root.mkdir(parents=True, exist_ok=True)

    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    threads = args.threads or available
    if threads < 1 or threads > available:
        parser.error(f"--threads must be in 1..{available}")
    thread_env = {name: str(threads) for name in
                  ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                   "NUMEXPR_NUM_THREADS")}
    os.environ.update(thread_env)
    import torch
    torch.set_num_threads(threads)
    from threadpoolctl import threadpool_limits
    thread_limiter = threadpool_limits(limits=threads)

    chain_path = config_root / "exp01" / f"chainalign-{args.corpus}.toml"
    sent_path = config_root / "exp01" / f"sentalign-{args.corpus}.toml"
    chain_condition = runner.read_effective(chain_path)
    sent_condition = runner.read_effective(sent_path)
    chain_config = make_config(chain_condition)
    sent_config = make_config(sent_condition)
    if chain_config.embedding != sent_config.embedding:
        raise SystemExit("ChainAlign and SentAlign LaBSE settings differ")

    compatible = []
    for experiment in ("exp01", "exp02"):
        for config_path in sorted((config_root / experiment).glob("*.toml")):
            condition = runner.read_effective(config_path)
            if condition["corpus"] != args.corpus or condition.get("encoder", "labse") != "labse":
                continue
            config = make_config(condition)
            if config.embedding != chain_config.embedding:
                raise SystemExit(f"LaBSE settings differ in {config_path}")
            available_span = (max_span(sent_condition, sent_config)
                              if condition["system"] == "sentalign"
                              else max_span(chain_condition, chain_config))
            if max_span(condition, config) > available_span:
                raise SystemExit(f"cache does not cover {config_path}")
            compatible.append({
                "path": str(config_path),
                "sha256": sha256_file(config_path),
                "system": condition["system"],
                "max_span": max_span(condition, config),
                "cache_mode": "sentalign" if condition["system"] == "sentalign" else "generic",
            })

    expected_compatible = 4 if args.corpus == "opus_books" else 8
    if len(compatible) != expected_compatible:
        raise SystemExit(f"expected {expected_compatible} compatible LaBSE EXP-01/02 conditions "
                         f"for {args.corpus}, got {len(compatible)}")

    effective_dir = corpus_root / "effective-configs"
    effective_dir.mkdir(parents=True, exist_ok=True)
    effective_records = []
    for record in compatible:
        condition = runner.read_effective(Path(record["path"]))
        text = runner.effective_toml(condition)
        effective_path = effective_dir / f"{Path(record['path']).stem}.effective.toml"
        temporary = effective_path.with_name(effective_path.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        temporary.replace(effective_path)
        effective_records.append({
            "condition": record["path"],
            "raw_config_sha256": record["sha256"],
            "effective_config_path": effective_path.relative_to(cache_root).as_posix(),
            "effective_config_sha256": sha256_file(effective_path),
            "effective_config_size_bytes": effective_path.stat().st_size,
        })

    dataset_sha256 = sha256_file(manifest)
    if args.dry_run:
        print(json.dumps({
            "status": "dry-run-ok",
            "corpus": args.corpus,
            "dataset_manifest_sha256": dataset_sha256,
            "compatible_conditions": compatible,
            "embedding_settings": chain_config.embedding.__dict__,
            "generic_max_span": max_span(chain_condition, chain_config),
            "sentalign_max_span": max_span(sent_condition, sent_config),
            "threads_requested": threads,
        }, ensure_ascii=False, indent=2))
        del thread_limiter
        return 0

    documents = runner.load_documents(manifest, args.corpus)
    encoder = LabseEncoder(chain_config)
    encoder_settings = encoder.metadata()
    manifest_path = corpus_root / "manifest.json"
    progress_path = corpus_root / "progress.jsonl"
    config_hashes = {"chainalign": sha256_file(chain_path), "sentalign": sha256_file(sent_path)}
    static_manifest = {
        "schema": 1,
        "corpus": args.corpus,
        "dataset_manifest_sha256": dataset_sha256,
        "config_hashes": config_hashes,
        "effective_configurations": effective_records,
        "encoder": encoder_settings,
        "compatible_conditions": compatible,
        "generic_max_span": max_span(chain_condition, chain_config),
        "sentalign_max_span": max_span(sent_condition, sent_config),
        "threads_requested": threads,
        "cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "thread_environment": thread_env,
    }

    prior_records = {}
    if manifest_path.is_file():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, value in static_manifest.items():
            if prior.get(key) != value:
                raise SystemExit(f"existing cache manifest differs at {key}; refusing cross-context reuse")
        prior_records = {item["cache_key"]: item for item in prior.get("entries", [])}

    if args.verify_only:
        if not manifest_path.is_file():
            raise SystemExit("cannot verify a cache before its corpus manifest exists")
        verification_path = corpus_root / "cache-hit-verification.jsonl"
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-pid{os.getpid()}"
        verified_documents = 0
        verified_entries = 0
        with verification_path.open("a", encoding="utf-8") as stream:
            for index, document in enumerate(documents, start=1):
                cache = DocumentSpanCache(
                    cache_root,
                    manifest_sha256=dataset_sha256,
                    corpus=args.corpus,
                    document_id=document.id,
                    source_texts=document.source,
                    target_texts=document.target,
                    encoder=encoder_settings,
                )
                generic = cache.load("generic", max_span(chain_condition, chain_config),
                                     document.source, document.target)
                sentalign = cache.load("sentalign", max_span(sent_condition, sent_config),
                                       document.source, document.target)
                if generic is None or sentalign is None:
                    raise SystemExit(f"cache miss during verify-only for {document.id}")
                row = {
                    "run_id": run_id,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "corpus": args.corpus,
                    "document_id": document.id,
                    "document_index": index,
                    "document_count": len(documents),
                    "generic_status": generic["status"],
                    "sentalign_status": sentalign["status"],
                    "generic_entries": generic["entry_count"],
                    "sentalign_entries": sentalign["entry_count"],
                    "cache_keys": [generic["cache_key"], sentalign["cache_key"]],
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                verified_documents += 1
                verified_entries += generic["entry_count"] + sentalign["entry_count"]
                print(f"verified cache hit {args.corpus} {index}/{len(documents)} {document.id} "
                      f"entries={generic['entry_count'] + sentalign['entry_count']}", flush=True)
        prior["last_cache_hit_verification"] = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "verified_documents": verified_documents,
            "verified_entries": verified_entries,
            "file": file_record(cache_root, verification_path),
        }
        fsync_json(manifest_path, prior)
        print(json.dumps(prior["last_cache_hit_verification"], ensure_ascii=False, indent=2))
        del thread_limiter
        return 0

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-pid{os.getpid()}"
    progress_path.touch(exist_ok=True)
    if not manifest_path.is_file():
        fsync_json(manifest_path, {
            **static_manifest,
            "status": "building",
            "run_id": run_id,
            "document_count": len(documents),
            "documents_completed_this_run": 0,
            "completed_documents": [],
            "entry_count": 0,
            "bytes": 0,
            "entries": [],
            "progress_file": file_record(cache_root, progress_path),
        })
    document_records = []
    for index, document in enumerate(documents, start=1):
        cache = DocumentSpanCache(
            cache_root,
            manifest_sha256=dataset_sha256,
            corpus=args.corpus,
            document_id=document.id,
            source_texts=document.source,
            target_texts=document.target,
            encoder=encoder_settings,
        )
        modes = []
        generic_span = max_span(chain_condition, chain_config)
        generic = cache.load("generic", generic_span, document.source, document.target)
        if generic is None:
            source = runner.prepare_spans(document.source, chain_config,
                                          max_span=generic_span, encoder=encoder)
            target = runner.prepare_spans(document.target, chain_config,
                                          max_span=generic_span, encoder=encoder)
            generic = cache.store("generic", generic_span, document.source, document.target,
                                  source, target)
        modes.append(generic)

        sent_span = max_span(sent_condition, sent_config)
        sentalign = cache.load("sentalign", sent_span, document.source, document.target)
        if sentalign is None:
            source = prepare_sentalign_spans(document.source, sent_span, encoder)
            target = prepare_sentalign_spans(document.target, sent_span, encoder)
            sentalign = cache.store("sentalign", sent_span, document.source, document.target,
                                    source, target)
        modes.append(sentalign)

        entries = []
        for item in modes:
            array_path = Path(item["path"])
            metadata_path = Path(item["metadata_path"])
            record = {
                "cache_key": item["cache_key"],
                "document_id": document.id,
                "mode": "generic" if item is generic else "sentalign",
                "entry_count": item["entry_count"],
                "array_file": file_record(cache_root, array_path),
                "metadata_file": file_record(cache_root, metadata_path),
            }
            prior_records[item["cache_key"]] = record
            entries.append(record)

        progress = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "corpus": args.corpus,
            "document_id": document.id,
            "document_index": index,
            "document_count": len(documents),
            "generic_status": generic["status"],
            "sentalign_status": sentalign["status"],
            "generic_entries": generic["entry_count"],
            "sentalign_entries": sentalign["entry_count"],
            "cache_keys": [item["cache_key"] for item in entries],
        }
        with progress_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(progress, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

        document_records.append(progress)
        payload = {
            **static_manifest,
            "status": "building",
            "run_id": run_id,
            "document_count": len(documents),
            "documents_completed_this_run": index,
            "completed_documents": sorted({item["document_id"] for item in prior_records.values()}),
            "entry_count": sum(item["entry_count"] for item in prior_records.values()),
            "bytes": sum(item["array_file"]["size_bytes"] + item["metadata_file"]["size_bytes"]
                         for item in prior_records.values()),
            "entries": sorted(prior_records.values(), key=lambda item: (item["document_id"], item["mode"])),
            "progress_file": file_record(cache_root, progress_path),
        }
        fsync_json(manifest_path, payload)
        print(f"cached {args.corpus} {index}/{len(documents)} {document.id}: "
              f"generic={generic['status']} sentalign={sentalign['status']} "
              f"entries={generic['entry_count'] + sentalign['entry_count']}", flush=True)

    payload["documents_completed_this_run"] = len(document_records)
    payload["status"] = "complete"
    payload["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    payload["cache_manifest_sha256"] = sha256_file(manifest_path)
    fsync_json(manifest_path, payload)
    print(json.dumps({key: payload[key] for key in
                      ("corpus", "document_count", "documents_completed_this_run", "entry_count", "bytes",
                       "dataset_manifest_sha256", "cache_manifest_sha256")}, indent=2))
    del thread_limiter
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
