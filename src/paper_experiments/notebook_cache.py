"""Inspect and create the first LaBSE cache entries from Kaggle notebooks."""
from __future__ import annotations

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import platform
import shutil
import subprocess
import tomllib
from time import monotonic
from typing import Any

import numpy as np

from aligners.chainalign.config import (
    AlignmentConfig,
    ChainConfig,
    EmbeddingConfig,
    ExtendConfig,
    SeedConfig,
)
from encoders.document_cache import DocumentSpanCache, sha256_file
from encoders.laser import prepare_spans as prepare_laser_spans
from encoders.sentence import LabseEncoder
from paper_experiments.datasets import BENCHMARK_CORPORA, load_kaggle_documents


LABSE_REVISION = "836121a0533e5664b21c7aacc5d22951f2b8b25b"
LASER_CHECKPOINT_SHA256 = "4f82476d54ff92ea13ca74858a741b9ef17d52f0905615ce45ea9621ea7f7cc2"
LASER_TOKENIZER_SHA256 = "1f7ef5da4408b94a096ff72d31d90f8ba438b4ab772764eb50c3db5e201fb384"
LASER_DIMENSION = 1024


DEFAULT_TIME_LIMIT_SECONDS = 11 * 60 * 60


class _TimeLimitReached(Exception):
    """Stop before starting a new unit of work."""


def _write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _validate_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("dataset_ref") != "nvtd1796/chainalign-paper-benchmarks":
        raise ValueError("dataset_ref must be nvtd1796/chainalign-paper-benchmarks")
    version = config.get("dataset_version")
    if version != "latest" and (type(version) is not int or version < 1):
        raise ValueError("dataset_version must be a positive integer or latest")
    slug = config.get("kaggle_kernel_slug")
    if not isinstance(slug, str) or not slug or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789-" for char in slug):
        raise ValueError("kaggle_kernel_slug must be a private Kaggle slug")
    if config.get("private") is not True:
        raise ValueError("MVP notebooks must remain private")
    if config.get("selection_order") != "manifest":
        raise ValueError("document selection order must be manifest")
    if config.get("corpus") not in BENCHMARK_CORPORA:
        raise ValueError("unsupported corpus")
    if config.get("mode", "inspect") not in {"inspect", "pilot", "resume", "verify"}:
        raise ValueError("mode must be inspect, pilot, resume, or verify")
    if config.get("mode", "inspect") == "pilot" and not config.get("pilot_id"):
        raise ValueError("pilot mode requires pilot_id")
    if (not config.get("profiles") or set(config["profiles"]) - {"generic", "sentalign", "laser"}
            or len(set(config["profiles"])) != len(config["profiles"])):
        raise ValueError("profiles must uniquely select generic, sentalign, and/or laser")
    labse_profiles = set(config["profiles"]) & {"generic", "sentalign"}
    if config.get("mode", "inspect") == "pilot" and labse_profiles and labse_profiles != {"generic", "sentalign"}:
        raise ValueError("LaBSE pilot must select generic and sentalign span modes together")
    if config.get("max_span", 0) < 1:
        raise ValueError("max_span must be positive")
    limit = config.get("pilot_sentence_limit")
    if type(limit) is not int or limit < 1:
        raise ValueError("pilot_sentence_limit must be a positive integer")
    time_limit = config.get("time_limit_seconds", DEFAULT_TIME_LIMIT_SECONDS)
    if type(time_limit) not in (int, float) or not isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit_seconds must be finite and positive")
    embedding = config.get("embedding")
    if not isinstance(embedding, dict):
        raise ValueError("embedding settings are required")
    if embedding.get("model_id") != "sentence-transformers/LaBSE":
        raise ValueError("embedding.model_id must be sentence-transformers/LaBSE")
    if embedding.get("revision") != LABSE_REVISION:
        raise ValueError("LaBSE revision is not the locked paper revision")
    mode = config.get("mode", "inspect")
    allowed_devices = {"cpu", "cuda"} if mode == "resume" else {"cuda"}
    if labse_profiles and embedding.get("device") not in allowed_devices:
        expected = "cpu or cuda" if mode == "resume" else "cuda"
        raise ValueError(f"LaBSE {mode} requires device={expected}")
    if type(embedding.get("batch_size")) is not int or embedding["batch_size"] < 1:
        raise ValueError("embedding.batch_size must be positive")
    if embedding.get("max_sequence_length") != 256 or embedding.get("truncation") != "right":
        raise ValueError("LaBSE pilot requires max_sequence_length=256 and right truncation")
    if "laser" in config["profiles"]:
        laser = config.get("laser")
        if not isinstance(laser, dict):
            raise ValueError("laser settings are required when selecting the laser profile")
        if laser.get("backend") != "laserembeddings":
            raise ValueError("LASER notebooks require the locked laserembeddings backend")
        if laser.get("checkpoint_sha256") != LASER_CHECKPOINT_SHA256:
            raise ValueError("LASER checkpoint checksum is not the locked Vecalign asset")
        if laser.get("tokenizer_sha256") != LASER_TOKENIZER_SHA256:
            raise ValueError("LASER tokenizer checksum is not the locked Vecalign asset")
        if laser.get("dimension") != LASER_DIMENSION or laser.get("device") != "cpu":
            raise ValueError("LASER requires the locked 1024-dimensional CPU worker")
        for key in ("laser_root", "checkpoint", "tokenizer", "python_executable", "tokenizer_python"):
            if not isinstance(laser.get(key), str):
                raise ValueError(f"laser.{key} must be a path string (blank until provisioned)")
    document_ids = config.get("document_ids")
    if document_ids is not None:
        if (not isinstance(document_ids, list) or not document_ids
                or any(not isinstance(value, str) or not value for value in document_ids)):
            raise ValueError("document_ids must be a non-empty list of document IDs")
        if len(set(document_ids)) != len(document_ids):
            raise ValueError("document_ids must be unique")
    return config


def load_config(path: Path | str | None = None, *, text: str | None = None) -> dict[str, Any]:
    """Load the shared notebook TOML contract and reject unsafe combinations."""
    if (path is None) == (text is None):
        raise ValueError("provide exactly one of path or text")
    config = tomllib.loads(text if text is not None else Path(path).read_text(encoding="utf-8"))
    return _validate_config(config)


def _runtime_info() -> dict[str, Any]:
    import torch

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _profile_id(
    metadata: dict[str, Any],
    sentence_limit: int | None = None,
    *,
    artifact_scope: str | None = None,
) -> str:
    scope = artifact_scope or f"pilot-prefix-{sentence_limit}"
    identity = {**metadata, "artifact_scope": scope}
    return sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def _save_pad(output_dir: Path, vector: np.ndarray, metadata: dict[str, Any]) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "pad.npy"
    temporary = path.with_name("pad.npy.tmp")
    with temporary.open("wb") as stream:
        np.save(stream, vector, allow_pickle=False)
        stream.flush()
    temporary.replace(path)
    sidecar = path.with_suffix(".json")
    details = {
        "shape": list(vector.shape),
        "dtype": str(vector.dtype),
        "file_size_bytes": path.stat().st_size,
        "file_sha256": sha256_file(path),
        "metadata": metadata,
    }
    sidecar.write_text(json.dumps(details, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    details["path"] = str(path)
    details["metadata_path"] = str(sidecar)
    return details


def _laser_metadata(laser: dict[str, Any], *, artifact_scope: str) -> dict[str, Any]:
    """Return the portable identity for the locked, CPU-only Vecalign LASER profile."""
    return {
        "model_id": "facebookresearch/LASER2-NLLB",
        "backend": laser["backend"],
        "backend_version": "laserembeddings==1.1.2",
        "checkpoint_sha256": LASER_CHECKPOINT_SHA256,
        "tokenizer_sha256": LASER_TOKENIZER_SHA256,
        "tokenizer": "laser2.spm",
        "dimension": LASER_DIMENSION,
        "device": "cpu",
        "actual_device": "cpu",
        "encoder_environment": "Python 3.10; torch==1.13.1+cpu; numpy==1.26.4; sacremoses==0.0.35",
        "tokenizer_environment": "Python 3.10; sentencepiece==0.2.0; sacremoses==0.1.0",
        "artifact_scope": artifact_scope,
    }


def _laser_asset_status(laser: dict[str, Any]) -> dict[str, Any]:
    """Check mounted files and separate worker interpreters without loading LASER."""
    missing = []
    for key in ("laser_root", "checkpoint", "tokenizer", "python_executable", "tokenizer_python"):
        value = laser.get(key, "")
        path = Path(value).expanduser() if value else None
        if (path is None or not path.exists()
                or key in {"checkpoint", "tokenizer", "python_executable", "tokenizer_python"} and not path.is_file()):
            missing.append(key)
    checksums = {}
    for key, expected_key, expected in (
        ("checkpoint", "checkpoint_sha256", LASER_CHECKPOINT_SHA256),
        ("tokenizer", "tokenizer_sha256", LASER_TOKENIZER_SHA256),
    ):
        value = laser.get(key, "")
        path = Path(value).expanduser() if value else None
        if path is not None and path.is_file():
            digest = sha256_file(path)
            checksums[key] = digest
            if digest != expected:
                missing.append(f"{key}_checksum_mismatch")
    root_value = laser.get("laser_root", "")
    if root_value:
        root = Path(root_value).expanduser()
        if root.exists() and not root.is_dir():
            missing.append("laser_root_not_directory")
    environments = {}
    probes = (
        ("encoder", laser.get("python_executable", ""), {
            "laserembeddings": "1.1.2", "torch": "1.13.1+cpu",
            "numpy": "1.26.4", "sacremoses": "0.0.35",
        }),
        ("tokenizer", laser.get("tokenizer_python", ""), {
            "sentencepiece": "0.2.0", "sacremoses": "0.1.0",
        }),
    )
    for name, executable, expected in probes:
        path = Path(executable).expanduser() if executable else None
        if path is None or not path.is_file():
            continue
        packages = json.dumps(list(expected))
        probe = (
            "import importlib.metadata as m, json, sys; "
            f"names={packages}; "
            "print(json.dumps({'python': '.'.join(map(str, sys.version_info[:2])), "
            "'packages': {name: m.version(name) for name in names}}))"
        )
        try:
            process = subprocess.run([str(path), "-c", probe], capture_output=True, text=True, timeout=20)
            if process.returncode:
                raise RuntimeError(process.stderr.strip() or process.stdout.strip() or "version probe failed")
            actual = json.loads(process.stdout)
            environments[name] = {"actual": actual, "expected": {"python": "3.10", "packages": expected}}
            if actual.get("python") != "3.10" or actual.get("packages") != expected:
                missing.append(f"{name}_environment_mismatch")
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError, subprocess.TimeoutExpired):
            environments[name] = {"actual": None, "expected": {"python": "3.10", "packages": expected}}
            missing.append(f"{name}_environment_unavailable")
    return {
        "ready": not missing,
        "missing": list(dict.fromkeys(missing)),
        "checksums": checksums,
        "environments": environments,
        "expected_checksums": {
            "checkpoint": LASER_CHECKPOINT_SHA256,
            "tokenizer": LASER_TOKENIZER_SHA256,
        },
    }


def _prepare_laser(texts, laser: dict[str, Any], *, max_span: int) -> dict[int, np.ndarray]:
    """Use the locked Vecalign adapter and verify its float32 span vectors."""
    return prepare_laser_spans(
        texts, laser_root=laser["laser_root"], checkpoint=laser["checkpoint"],
        tokenizer=laser["tokenizer"], max_span=max_span, dimension=LASER_DIMENSION,
        checkpoint_sha256=LASER_CHECKPOINT_SHA256, tokenizer_sha256=LASER_TOKENIZER_SHA256,
        backend=laser["backend"], python_executable=laser["python_executable"],
        tokenizer_python=laser["tokenizer_python"],
    )


def _run_laser_pilot(config, doc, snapshot, report, *, output_root, started_at, progress=None):
    sentence_limit = config["pilot_sentence_limit"]
    source, target = doc.source[:sentence_limit], doc.target[:sentence_limit]
    if not source or not target:
        raise ValueError(f"pilot document {doc.id} has an empty prefix")
    laser = config["laser"]
    assets = _laser_asset_status(laser)
    if not assets["ready"]:
        raise FileNotFoundError("LASER profile assets/environment unavailable: " + ", ".join(assets["missing"]))
    metadata = _laser_metadata(laser, artifact_scope=f"pilot-prefix-{sentence_limit}")
    profile_id = _profile_id(metadata, artifact_scope=f"pilot-prefix-{sentence_limit}")
    profile_root = (Path(output_root) / config["corpus"] / "embedding_cache" / "laser" / profile_id)
    cache = DocumentSpanCache(
        output_root, manifest_sha256=snapshot["snapshot_sha256"], corpus=config["corpus"],
        document_id=doc.id, source_texts=source, target_texts=target, encoder=metadata,
        storage_root=profile_root / doc.id.replace("/", "%2F"),
    )
    artifact = {
        "encoder": "laser", "profile_id": profile_id, "profile_identity": metadata,
        "id": doc.id, "scope": "subset-only", "source_sentences": len(source),
        "target_sentences": len(target), "cache_entries": [], "pad": None, "complete": False,
    }
    report["artifacts"].append(artifact)
    report.setdefault("profiles", {})["laser"] = {**metadata, "profile_id": profile_id, "assets": assets}
    summary = report.setdefault("cache_summary", {})

    def check_deadline():
        if monotonic() - started_at >= config.get("time_limit_seconds", DEFAULT_TIME_LIMIT_SECONDS):
            raise _TimeLimitReached

    try:
        check_deadline()
        source_vectors = _prepare_laser(source, laser, max_span=config["max_span"])
        report["encoder_calls"] += 1
        report["encoded_texts"] = report.get("encoded_texts", 0) + sum(len(values) for values in source_vectors.values())
        check_deadline()
        target_vectors = _prepare_laser(target, laser, max_span=config["max_span"])
        report["encoder_calls"] += 1
        report["encoded_texts"] += sum(len(values) for values in target_vectors.values())
        stored = cache.store("laser", config["max_span"], source, target, source_vectors, target_vectors)
        verified = cache.load("laser", config["max_span"], source, target)
        artifact["cache_entries"].append({
            "mode": "laser", "path": stored["path"], "metadata_path": stored["metadata_path"],
            "file_sha256": stored["file_sha256"], "file_size_bytes": stored["file_size_bytes"],
            "vector_count": verified["entry_count"],
            "arrays": {
                "source": {str(k): {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in source_vectors.items()},
                "target": {str(k): {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in target_vectors.items()},
            },
        })
        summary["encoded"] = summary.get("encoded", 0) + 1
        check_deadline()
        pad = _prepare_laser(["PAD"], laser, max_span=1)[1][0]
        report["encoder_calls"] += 1
        report["encoded_texts"] += 1
        pad_info = _save_pad(profile_root, np.asarray(pad, dtype=np.float32), metadata)
        artifact["pad"] = _verify_pad(Path(pad_info["path"]), metadata, dimension=LASER_DIMENSION)
        artifact["complete"] = True
        summary["encoder_calls"] = report["encoder_calls"]
        summary["encoded_texts"] = report["encoded_texts"]
        if progress:
            progress(1, 1, doc.id)
    except _TimeLimitReached:
        report["status"] = "time_limit_reached"


def run(
    config: dict[str, Any],
    *,
    dataset_root: Path | str,
    output_root: Path | str | None = None,
    encoder_factory=None,
    runtime: dict[str, Any] | None = None,
    progress=None,
    started_at: float | None = None,
) -> dict[str, Any]:
    """Run inspect or a prefix-limited LaBSE pilot; never encode beyond MVP scope."""
    started_at = monotonic() if started_at is None else started_at
    config = _validate_config(config)
    time_limit = config.get("time_limit_seconds", DEFAULT_TIME_LIMIT_SECONDS)

    def check_deadline():
        if monotonic() - started_at >= time_limit:
            raise _TimeLimitReached

    mode = config["mode"]
    if mode == "verify":
        raise NotImplementedError("verify is outside the inspect/pilot/resume implementation")
    runtime = runtime or _runtime_info()
    labse_selected = bool(set(config["profiles"]) & {"generic", "sentalign"})
    if (mode in {"pilot", "resume"} and labse_selected
            and config["embedding"]["device"] == "cuda" and not runtime.get("cuda_available")):
        raise RuntimeError(f"{mode} requires a CUDA GPU; no encoder was initialized")

    corpus = config["corpus"]
    if mode == "pilot":
        documents, snapshot = load_kaggle_documents(
            Path(dataset_root), corpus, document_ids=[config["pilot_id"]],
        )
    else:
        documents, snapshot = load_kaggle_documents(
            Path(dataset_root), corpus, document_ids=config.get("document_ids"),
        )
    manifest_order = snapshot["document_ids"]
    selected_ids = (manifest_order if mode == "inspect" and not config.get("document_ids")
                    else [doc.id for doc in documents])
    selected_docs = [document for document in documents if document.id in set(selected_ids)]
    sentence_limit = config["pilot_sentence_limit"]
    max_span = config["max_span"]
    output = Path(output_root or config.get("output_root") or ".").resolve()
    scope_dir = output / f"pilot-prefix-{sentence_limit}" if mode == "pilot" else output
    restore_root = Path(config.get("restore_root") or dataset_root).resolve()
    input_cache_root = restore_root
    run_report: dict[str, Any] = {
        "dataset_ref": config["dataset_ref"],
        "dataset_version": config["dataset_version"],
        "kaggle_kernel_slug": config["kaggle_kernel_slug"],
        "private": config["private"],
        "selection_order": config["selection_order"],
        "corpus": corpus,
        "mode": mode,
        "scope": ("full-corpus-inspect" if mode == "inspect" else
                  "full-document" if mode == "resume" else "subset-only"),
        "pilot_sentence_limit": sentence_limit,
        "selected_ids": selected_ids,
        "manifest_order": manifest_order,
        "snapshot": snapshot,
        "validation_scope": ("full-corpus" if mode == "inspect" and not config.get("document_ids") else
                              "selected-documents" if config.get("document_ids") else
                              "selected-document-only" if mode == "pilot" else "full-corpus"),
        "corpus_totals": snapshot["manifest_totals"],
        "validated_scope_totals": snapshot["validated_scope_totals"],
        "runtime": runtime,
        "artifacts": [],
        "encoder_calls": 0,
    }
    report_path = scope_dir / corpus / "embedding_cache" / f"run-{mode}.json"
    run_report.update(status="running", time_limit_seconds=time_limit, report_path=str(report_path))

    def save_progress():
        run_report["elapsed_seconds"] = monotonic() - started_at
        _write_report(report_path, run_report)

    if mode == "inspect":
        try:
            from importlib.metadata import PackageNotFoundError, version

            libraries = {}
            for package in ("sentence-transformers", "torch", "transformers"):
                try:
                    libraries[package] = version(package)
                except PackageNotFoundError:
                    pass
        except ImportError:
            libraries = {}
        embedding = config["embedding"]
        inspect_profile = {
            "model_id": embedding["model_id"], "revision": embedding["revision"],
            "asset_revision": embedding["revision"], "device": embedding["device"],
            "batch_size": embedding["batch_size"],
            "max_sequence_length": embedding["max_sequence_length"],
            "truncation": embedding["truncation"], **libraries,
        }
        laser_profile = (_laser_metadata(config["laser"], artifact_scope="full-document")
                         if "laser" in config["profiles"] else None)
        laser_id = (_profile_id(laser_profile, artifact_scope="full-document")
                    if laser_profile else None)
        laser_status = (_laser_asset_status(config["laser"])
                        if laser_profile else None)
        cache_statuses = []
        for index, doc in enumerate(selected_docs, 1):
            if progress:
                progress(index, len(selected_docs), doc.id)
            item = {"id": doc.id, "source_sentences": len(doc.source),
                    "target_sentences": len(doc.target), "profiles": {}}
            for span_mode in config["profiles"]:
                if span_mode == "laser":
                    laser = config["laser"]
                    cache = DocumentSpanCache(
                        input_cache_root, manifest_sha256=snapshot["snapshot_sha256"],
                        corpus=corpus, document_id=doc.id, source_texts=doc.source,
                        target_texts=doc.target, encoder=laser_profile,
                        storage_root=(input_cache_root / corpus / "embedding_cache" / "laser"
                                      / laser_id / doc.id.replace("/", "%2F")),
                    )
                    try:
                        cached = cache.load("laser", max_span, doc.source, doc.target)
                        state = "hit" if cached else "missing" if laser_status["ready"] else "unavailable"
                        cache_statuses.append("missing" if state == "unavailable" else state)
                        pad = _verify_pad(
                            input_cache_root / corpus / "embedding_cache" / "laser" / laser_id / "pad.npy",
                            laser_profile, dimension=LASER_DIMENSION,
                        )
                        item["profiles"]["laser"] = {
                            "status": state,
                            "vector_count": cached["entry_count"] if cached else 0,
                            "path": cached["path"] if cached else None,
                            "file_sha256": cached["file_sha256"] if cached else None,
                            "assets": laser_status,
                            "profile_id": laser_id,
                            "profile_identity": laser_profile,
                            "pad": pad,
                        }
                        if state == "unavailable":
                            item["profiles"]["laser"]["error"] = "LASER assets/environment unavailable: " + ", ".join(laser_status["missing"])
                    except (OSError, ValueError, KeyError) as error:
                        cache_statuses.append("error")
                        item["profiles"]["laser"] = {
                            "status": "error", "error": str(error), "assets": laser_status,
                            "profile_id": laser_id, "profile_identity": laser_profile,
                        }
                    continue
                cache = DocumentSpanCache(
                    input_cache_root, manifest_sha256=snapshot["snapshot_sha256"],
                    corpus=corpus, document_id=doc.id, source_texts=doc.source,
                    target_texts=doc.target, encoder=inspect_profile,
                    storage_root=(input_cache_root / corpus / "embedding_cache" / "labse"
                                  / _profile_id(inspect_profile, sentence_limit)
                                  / doc.id.replace("/", "%2F")),
                )
                try:
                    cached = cache.load(span_mode, max_span, doc.source, doc.target)
                    state = "hit" if cached else "missing"
                    cache_statuses.append(state)
                    item["profiles"][span_mode] = {
                        "status": state,
                        "vector_count": cached["entry_count"] if cached else 0,
                        "path": cached["path"] if cached else None,
                        "file_sha256": cached["file_sha256"] if cached else None,
                    }
                except (OSError, ValueError, KeyError) as error:
                    cache_statuses.append("error")
                    item["profiles"][span_mode] = {"status": "error", "error": str(error)}
            run_report["artifacts"].append(item)
        run_report["cache_summary"] = {
            "hit": cache_statuses.count("hit"), "missing": cache_statuses.count("missing"),
            "error": cache_statuses.count("error"), "encoder_calls": 0,
        }
    elif mode == "pilot" and config["profiles"] == ["laser"]:
        try:
            _run_laser_pilot(
                config, selected_docs[0], snapshot, run_report,
                output_root=scope_dir, started_at=started_at, progress=progress,
            )
        except _TimeLimitReached:
            run_report["status"] = "time_limit_reached"
    elif mode == "pilot":
        doc = selected_docs[0]
        source = doc.source[:sentence_limit]
        target = doc.target[:sentence_limit]
        n, m = len(source), len(target)
        if not n or not m:
            raise ValueError(f"pilot document {doc.id} has an empty prefix")
        try:
            embedding = config["embedding"]
            alignment_config = AlignmentConfig(
                embedding=EmbeddingConfig(
                    model_id=embedding["model_id"], revision=embedding["revision"],
                    device=embedding["device"], batch_size=embedding["batch_size"],
                    max_sequence_length=embedding["max_sequence_length"],
                    truncation=embedding["truncation"],
                ),
                seed=SeedConfig(), chain=ChainConfig(), extend=ExtendConfig(),
            )
            check_deadline()
            encoder = (encoder_factory or LabseEncoder)(alignment_config)
            metadata = encoder.metadata()
            metadata["asset_revision"] = embedding["revision"]
            metadata["actual_device"] = str(encoder.model.device)
            metadata["sentence_transformer_loaded"] = True
            metadata["actual_device"] = str(encoder.model.device)
            metadata["artifact_scope"] = f"pilot-prefix-{sentence_limit}"
            profile_id = _profile_id(metadata, sentence_limit)
            if not str(getattr(encoder.model, "device", "")).startswith("cuda"):
                raise RuntimeError("LaBSE did not load on CUDA; refusing to write a CPU cache")

            class CountingEncoder:
                def __init__(self, wrapped):
                    self.wrapped = wrapped
                    self.calls = 0
                    self.texts = 0

                def encode(self, texts):
                    check_deadline()
                    self.calls += 1
                    self.texts += len(texts)
                    run_report["encoder_calls"] = self.calls
                    run_report["encoded_texts"] = self.texts
                    return self.wrapped.encode(texts)

                def metadata(self):
                    return self.wrapped.metadata()

            counted = CountingEncoder(encoder)
            artifact_root = scope_dir / corpus / "embedding_cache" / "labse" / profile_id
            cache = DocumentSpanCache(
                scope_dir, manifest_sha256=snapshot["snapshot_sha256"], corpus=corpus,
                document_id=doc.id, source_texts=source, target_texts=target, encoder=metadata,
                storage_root=artifact_root / doc.id.replace("/", "%2F"),
            )

            entries = []
            artifact = {
                "id": doc.id, "scope": "subset-only", "source_sentences": n,
                "target_sentences": m, "gold_scope": "fixture-only-prefix-complete-groups",
                "cache_entries": entries, "pad": None, "complete": False,
            }
            run_report["profile"] = {**metadata, "profile_id": profile_id}
            run_report["artifacts"].append(artifact)
            for span_mode in (profile for profile in config["profiles"] if profile != "laser"):
                check_deadline()
                if span_mode == "generic":
                    source_vectors = prepare_generic(source, alignment_config, max_span=max_span, encoder=counted)
                    target_vectors = prepare_generic(target, alignment_config, max_span=max_span, encoder=counted)
                else:
                    source_vectors = prepare_sentalign(source, max_span, counted)
                    target_vectors = prepare_sentalign(target, max_span, counted)
                stored = cache.store(span_mode, max_span, source, target, source_vectors, target_vectors)
                verified = cache.load(span_mode, max_span, source, target)
                entries.append({
                    "mode": span_mode,
                    "path": stored["path"],
                    "metadata_path": stored["metadata_path"],
                    "file_sha256": stored["file_sha256"],
                    "file_size_bytes": stored["file_size_bytes"],
                    "vector_count": verified["entry_count"],
                    "arrays": {
                        "source": {str(k): {"shape": list(v.shape), "dtype": str(v.dtype)}
                                   for k, v in source_vectors.items()},
                        "target": {str(k): {"shape": list(v.shape), "dtype": str(v.dtype)}
                                   for k, v in target_vectors.items()},
                    },
                })
                save_progress()
            pad_vectors = np.asarray(counted.encode(["PAD"]), dtype=np.float32)
            if pad_vectors.shape != (1, 768) or not np.isfinite(pad_vectors).all():
                raise ValueError(f"invalid LaBSE PAD vector shape/values: {pad_vectors.shape}")
            pad_norm = np.linalg.norm(pad_vectors[0])
            if not np.isfinite(pad_norm) or pad_norm == 0:
                raise ValueError("invalid LaBSE PAD vector norm")
            pad_vectors[0] /= pad_norm
            pad_path = scope_dir / corpus / "embedding_cache" / "labse" / profile_id
            pad = _save_pad(pad_path, pad_vectors[0], metadata)
            saved_pad = np.load(pad["path"], allow_pickle=False)
            if (saved_pad.shape != (768,) or saved_pad.dtype != np.float32
                    or not np.isfinite(saved_pad).all() or sha256_file(Path(pad["path"])) != pad["file_sha256"]):
                raise ValueError("saved PAD failed checksum, shape, dtype, or finite-value verification")
            saved_pad = np.load(pad["path"], allow_pickle=False)
            if (saved_pad.shape != (768,) or saved_pad.dtype != np.float32
                    or not np.isfinite(saved_pad).all() or sha256_file(Path(pad["path"])) != pad["file_sha256"]):
                raise ValueError("saved PAD failed checksum, shape, dtype, or finite-value verification")
            artifact["pad"] = pad
            artifact["complete"] = True
            if progress:
                progress(1, 1, doc.id)
        except _TimeLimitReached:
            run_report["status"] = "time_limit_reached"
        if "laser" in config["profiles"] and run_report["status"] != "time_limit_reached":
            try:
                _run_laser_pilot(
                    config, doc, snapshot, run_report,
                    output_root=scope_dir, started_at=started_at, progress=progress,
                )
            except _TimeLimitReached:
                run_report["status"] = "time_limit_reached"
    else:
        if labse_selected:
            labse_config = {**config, "profiles": [profile for profile in config["profiles"] if profile != "laser"]}
            _run_resume(
                labse_config, selected_docs, snapshot, run_report,
                dataset_root=Path(dataset_root), output_root=output,
                encoder_factory=encoder_factory, runtime=runtime,
                started_at=started_at, progress=progress,
            )
        if "laser" in config["profiles"]:
            _run_laser_resume(
                config, selected_docs, snapshot, run_report,
                dataset_root=Path(dataset_root), output_root=output,
                started_at=started_at, progress=progress,
            )
    if run_report["status"] == "running":
        has_errors = mode == "resume" and run_report.get("cache_summary", {}).get("error", 0) > 0
        run_report["status"] = "complete_with_errors" if has_errors else "complete"
    save_progress()
    return run_report


def _run_laser_resume(
    config, documents, snapshot, report, *, dataset_root, output_root, started_at, progress=None,
):
    """Resume LASER full-document vectors and PAD through the same verified cache contract."""
    time_limit = config.get("time_limit_seconds", DEFAULT_TIME_LIMIT_SECONDS)
    restore_root = Path(config.get("restore_root") or dataset_root).resolve()
    output_root = Path(output_root).resolve()
    checkpoint_value = config.get("checkpoint_destination")
    checkpoint_root = Path(checkpoint_value).resolve() if checkpoint_value else output_root
    if (output_root == restore_root or output_root.is_relative_to(restore_root)
            or checkpoint_root == restore_root or checkpoint_root.is_relative_to(restore_root)):
        raise ValueError("output_root and checkpoint_destination must not write inside restore_root")

    laser = config["laser"]
    assets = _laser_asset_status(laser)
    metadata = _laser_metadata(laser, artifact_scope="full-document")
    profile_id = _profile_id(metadata, artifact_scope="full-document")
    profile_root = output_root / config["corpus"] / "embedding_cache" / "laser" / profile_id
    restore_profile_root = restore_root / config["corpus"] / "embedding_cache" / "laser" / profile_id
    checkpoint_profile_root = checkpoint_root / config["corpus"] / "embedding_cache" / "laser" / profile_id
    report.setdefault("profiles", {})["laser"] = {
        **metadata, "profile_id": profile_id, "assets": assets,
    }
    report.setdefault("profile_identities", {})["laser"] = {
        "artifact_scope": "full-document", "requested_device": "cpu", "actual_device": "cpu",
        "checkpoint_sha256": LASER_CHECKPOINT_SHA256,
        "tokenizer_sha256": LASER_TOKENIZER_SHA256,
    }
    summary = report.setdefault("cache_summary", {})
    for key in ("laser_hit", "laser_restored_hit", "laser_encoded", "laser_error", "laser_pad_hit", "laser_pad_encoded"):
        summary.setdefault(key, 0)
    summary.setdefault("error", 0)

    def check_deadline():
        if monotonic() - started_at >= time_limit:
            raise _TimeLimitReached

    for index, document in enumerate(documents, 1):
        try:
            check_deadline()
        except _TimeLimitReached:
            report["status"] = "time_limit_reached"
            break
        if progress:
            progress(index, len(documents), document.id)
        document_leaf = document.id.replace("/", "%2F")
        local_cache = DocumentSpanCache(
            output_root, manifest_sha256=snapshot["snapshot_sha256"], corpus=config["corpus"],
            document_id=document.id, source_texts=document.source, target_texts=document.target,
            encoder=metadata, storage_root=profile_root / document_leaf,
        )
        restore_cache = DocumentSpanCache(
            restore_root, manifest_sha256=snapshot["snapshot_sha256"], corpus=config["corpus"],
            document_id=document.id, source_texts=document.source, target_texts=document.target,
            encoder=metadata, storage_root=restore_profile_root / document_leaf,
        )
        checkpoint_cache = DocumentSpanCache(
            checkpoint_root, manifest_sha256=snapshot["snapshot_sha256"], corpus=config["corpus"],
            document_id=document.id, source_texts=document.source, target_texts=document.target,
            encoder=metadata, storage_root=checkpoint_profile_root / document_leaf,
        )
        artifact = {
            "encoder": "laser", "profile_id": profile_id, "profile_identity": metadata,
            "id": document.id, "scope": "full-document",
            "source_sentences": len(document.source), "target_sentences": len(document.target),
            "cache_entries": [], "complete": False, "checkpoint_complete": False,
        }
        report["artifacts"].append(artifact)
        recovered_error = False
        try:
            check_deadline()
            try:
                entry = local_cache.load("laser", config["max_span"], document.source, document.target)
            except (OSError, ValueError, KeyError) as error:
                recovered_error = True
                report.setdefault("errors", []).append({"id": document.id, "mode": "laser", "source": "output", "error": str(error)})
                local_cache.quarantine("laser", config["max_span"])
                entry = None
            status = "hit" if entry else None
            if entry is None:
                try:
                    restored = restore_cache.load("laser", config["max_span"], document.source, document.target)
                    if restored is not None:
                        entry = local_cache.import_entry(
                            "laser", config["max_span"], document.source, document.target, restored["path"],
                        )
                        status = "restored_hit" if entry else None
                except (OSError, ValueError, KeyError) as error:
                    report.setdefault("errors", []).append({"id": document.id, "mode": "laser", "source": "restore", "error": str(error)})
            if entry is None:
                if not assets["ready"]:
                    raise FileNotFoundError("LASER profile unavailable: " + ", ".join(assets["missing"]))
                check_deadline()
                source_vectors = _prepare_laser(document.source, laser, max_span=config["max_span"])
                report["encoder_calls"] = report.get("encoder_calls", 0) + 1
                report["encoded_texts"] = report.get("encoded_texts", 0) + sum(len(value) for value in source_vectors.values())
                check_deadline()
                target_vectors = _prepare_laser(document.target, laser, max_span=config["max_span"])
                report["encoder_calls"] += 1
                report["encoded_texts"] += sum(len(value) for value in target_vectors.values())
                entry = local_cache.store(
                    "laser", config["max_span"], document.source, document.target,
                    source_vectors, target_vectors,
                )
                status = "recomputed_after_error" if recovered_error else "encoded"
            if entry is None:
                raise ValueError("LASER cache entry unavailable after restore or encode")
            if checkpoint_root != output_root:
                checkpoint_path = checkpoint_cache._paths("laser", config["max_span"])[0]
                checkpoint_entry = checkpoint_cache.export_from_path(
                    entry["path"], checkpoint_path, "laser", config["max_span"],
                    document.source, document.target,
                )
                if checkpoint_entry is None:
                    raise ValueError(f"LASER checkpoint copy failed verification: {checkpoint_path}")
            else:
                checkpoint_path = Path(entry["path"])
                checkpoint_entry = local_cache.load("laser", config["max_span"], document.source, document.target)
            artifact["cache_entries"].append({
                "mode": "laser", "status": status, "path": entry["path"],
                "file_sha256": entry["file_sha256"], "file_size_bytes": entry["file_size_bytes"],
                "vector_count": entry["entry_count"], "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": checkpoint_entry["file_sha256"], "checkpoint_status": "verified",
            })
            summary[f"laser_{status if status in {'hit', 'restored_hit'} else 'encoded'}"] += 1
            summary["hit" if status == "hit" else "restored_hit" if status == "restored_hit" else "encoded"] = summary.get(
                "hit" if status == "hit" else "restored_hit" if status == "restored_hit" else "encoded", 0
            ) + 1
            artifact["complete"] = artifact["checkpoint_complete"] = True
        except _TimeLimitReached:
            report["status"] = "time_limit_reached"
        except Exception as error:
            report.setdefault("errors", []).append({"id": document.id, "mode": "laser", "source": "resume", "error": str(error)})
            summary["laser_error"] += 1
            summary["error"] += 1
            artifact["cache_entries"].append({"mode": "laser", "status": "error", "error": str(error)})
        report["elapsed_seconds"] = monotonic() - started_at
        _write_report(Path(report["report_path"]), report)
        if report["status"] == "time_limit_reached":
            break

    if report.get("status") != "time_limit_reached":
        pad_path = profile_root / "pad.npy"
        restore_pad = restore_profile_root / "pad.npy"
        checkpoint_pad = checkpoint_profile_root / "pad.npy"
        try:
            check_deadline()
            try:
                pad = _verify_pad(pad_path, metadata, dimension=LASER_DIMENSION)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
                report.setdefault("errors", []).append({"source": "output", "mode": "laser-pad", "error": str(error)})
                _quarantine_pad(pad_path)
                pad = None
            if pad is None:
                try:
                    restored_pad = _verify_pad(restore_pad, metadata, dimension=LASER_DIMENSION)
                    if restored_pad is not None:
                        pad_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(restore_pad, pad_path)
                        shutil.copyfile(restore_pad.with_suffix(".json"), pad_path.with_suffix(".json"))
                        pad = _verify_pad(pad_path, metadata, dimension=LASER_DIMENSION)
                        summary["laser_pad_hit"] += 1
                except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
                    report.setdefault("errors", []).append({"source": "restore", "mode": "laser-pad", "error": str(error)})
            if pad is None:
                if not assets["ready"]:
                    raise FileNotFoundError("LASER PAD unavailable: " + ", ".join(assets["missing"]))
                check_deadline()
                vector = _prepare_laser(["PAD"], laser, max_span=1)[1][0]
                report["encoder_calls"] = report.get("encoder_calls", 0) + 1
                report["encoded_texts"] = report.get("encoded_texts", 0) + 1
                _save_pad(profile_root, np.asarray(vector, dtype=np.float32), metadata)
                pad = _verify_pad(pad_path, metadata, dimension=LASER_DIMENSION)
                summary["laser_pad_encoded"] += 1
            if checkpoint_root != output_root:
                checkpoint_profile_root.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(pad_path, checkpoint_pad)
                shutil.copyfile(pad_path.with_suffix(".json"), checkpoint_pad.with_suffix(".json"))
                pad = _verify_pad(checkpoint_pad, metadata, dimension=LASER_DIMENSION)
            report["laser_pad"] = {**pad, "checkpoint_status": "verified"}
        except _TimeLimitReached:
            report["status"] = "time_limit_reached"
        except Exception as error:
            report.setdefault("errors", []).append({"source": "resume", "mode": "laser-pad", "error": str(error)})
            summary["laser_error"] += 1
            summary["error"] += 1


def _verify_pad(path: Path, metadata: dict[str, Any], *, dimension: int = 768) -> dict[str, Any] | None:
    sidecar = path.with_suffix(".json")
    if not path.exists() and not sidecar.exists():
        return None
    if not path.is_file() or not sidecar.is_file():
        raise ValueError(f"incomplete PAD cache entry: {path}")
    details = json.loads(sidecar.read_text(encoding="utf-8"))
    vector = np.load(path, allow_pickle=False)
    checksum = sha256_file(path)
    if (details.get("metadata") != metadata or details.get("shape") != [dimension]
            or details.get("dtype") != "float32" or details.get("file_size_bytes") != path.stat().st_size
            or details.get("file_sha256") != checksum or vector.shape != (dimension,)
            or vector.dtype != np.float32 or not np.isfinite(vector).all()):
        raise ValueError(f"PAD cache identity, checksum, shape, dtype, or values mismatch: {path}")
    return {
        "path": str(path), "metadata_path": str(sidecar), "shape": [dimension],
        "dtype": "float32", "file_size_bytes": path.stat().st_size,
        "file_sha256": checksum, "metadata": metadata,
    }


def _quarantine_pad(path: Path) -> str | None:
    sidecar = path.with_suffix(".json")
    present = [candidate for candidate in (path, sidecar) if candidate.exists()]
    if not present:
        return None
    quarantine = path.parent / "quarantine"
    quarantine.mkdir(parents=True, exist_ok=True)
    token = f"{int(monotonic() * 1_000_000)}-{path.name}"
    for candidate in present:
        candidate.replace(quarantine / f"{token}-{candidate.name}")
    return str(quarantine)


def _run_resume(
    config: dict[str, Any],
    documents,
    snapshot: dict[str, Any],
    report: dict[str, Any],
    *,
    dataset_root: Path,
    output_root: Path,
    encoder_factory,
    runtime: dict[str, Any],
    started_at: float,
    progress=None,
) -> None:
    """Resume verified full-document entries, reading attached outputs without mutation."""
    time_limit = config.get("time_limit_seconds", DEFAULT_TIME_LIMIT_SECONDS)
    restore_root = Path(config.get("restore_root") or dataset_root).resolve()
    output_root = output_root.resolve()
    checkpoint_value = config.get("checkpoint_destination")
    checkpoint_root = Path(checkpoint_value).resolve() if checkpoint_value else output_root
    if restore_root is not None:
        if (output_root == restore_root or output_root.is_relative_to(restore_root)
                or checkpoint_root == restore_root or checkpoint_root.is_relative_to(restore_root)):
            raise ValueError("output_root and checkpoint_destination must not write inside restore_root")

    def check_deadline():
        if monotonic() - started_at >= time_limit:
            raise _TimeLimitReached

    def save_progress():
        report["elapsed_seconds"] = monotonic() - started_at
        _write_report(Path(report["report_path"]), report)

    report["restore_root"] = str(restore_root)
    report["output_root"] = str(output_root)
    report["checkpoint_root"] = str(checkpoint_root)
    report["time_limit_seconds"] = time_limit
    report["progress"] = {"documents_completed": 0, "documents_total": len(documents),
                          "current_document": None}
    report["cache_summary"] = {
        "hit": 0, "restored_hit": 0, "encoded": 0, "error": 0,
        "documents_complete": 0, "documents_total": len(documents),
        "encoder_calls": 0, "encoded_texts": 0,
    }

    embedding = config["embedding"]
    alignment_config = AlignmentConfig(
        embedding=EmbeddingConfig(
            model_id=embedding["model_id"], revision=embedding["revision"],
            device=embedding["device"], batch_size=embedding["batch_size"],
            max_sequence_length=embedding["max_sequence_length"],
            truncation=embedding["truncation"],
        ),
        seed=SeedConfig(), chain=ChainConfig(), extend=ExtendConfig(),
    )
    check_deadline()
    encoder = (encoder_factory or LabseEncoder)(alignment_config)
    metadata = dict(encoder.metadata())
    metadata["actual_device"] = str(getattr(getattr(encoder, "model", None), "device", embedding["device"]))
    metadata["artifact_scope"] = "full-document"
    actual_device = metadata["actual_device"]
    if embedding["device"] == "cuda" and not actual_device.startswith("cuda"):
        raise RuntimeError("LaBSE did not load on CUDA; refusing to read or write a CPU profile")
    if embedding["device"] == "cpu" and not actual_device.startswith("cpu"):
        raise RuntimeError("LaBSE did not load on CPU; refusing to read or write a GPU profile")
    profile_id = _profile_id(metadata, artifact_scope="full-document")
    profile_root = output_root / config["corpus"] / "embedding_cache" / "labse" / profile_id
    restore_profile_root = (restore_root / config["corpus"] / "embedding_cache" / "labse" / profile_id
                            if restore_root else None)
    checkpoint_profile_root = (checkpoint_root / config["corpus"] / "embedding_cache" / "labse" / profile_id)
    report["profile"] = {**metadata, "profile_id": profile_id}
    report["profile_identity"] = {
        "artifact_scope": "full-document", "requested_device": embedding["device"],
        "actual_device": actual_device,
    }

    class CountingEncoder:
        def __init__(self, wrapped):
            self.wrapped = wrapped
            self.calls = 0
            self.texts = 0

        def encode(self, texts):
            check_deadline()
            vectors = self.wrapped.encode(texts)
            self.calls += 1
            self.texts += len(texts)
            report["encoder_calls"] = self.calls
            report["encoded_texts"] = self.texts
            report["cache_summary"]["encoder_calls"] = self.calls
            report["cache_summary"]["encoded_texts"] = self.texts
            return vectors

        def metadata(self):
            return self.wrapped.metadata()

    counted = CountingEncoder(encoder)
    max_span = config["max_span"]
    for index, document in enumerate(documents, 1):
        try:
            check_deadline()
        except _TimeLimitReached:
            report["status"] = "time_limit_reached"
            break
        report["progress"].update(current_document=document.id)
        if progress:
            progress(index, len(documents), document.id)
        document_leaf = document.id.replace("/", "%2F")
        local_cache = DocumentSpanCache(
            output_root, manifest_sha256=snapshot["snapshot_sha256"],
            corpus=config["corpus"], document_id=document.id,
            source_texts=document.source, target_texts=document.target, encoder=metadata,
            storage_root=profile_root / document_leaf,
        )
        restore_cache = None
        if restore_profile_root is not None:
            restore_cache = DocumentSpanCache(
                restore_root, manifest_sha256=snapshot["snapshot_sha256"],
                corpus=config["corpus"], document_id=document.id,
                source_texts=document.source, target_texts=document.target, encoder=metadata,
                storage_root=restore_profile_root / document_leaf,
            )
        checkpoint_cache = DocumentSpanCache(
            checkpoint_root, manifest_sha256=snapshot["snapshot_sha256"],
            corpus=config["corpus"], document_id=document.id,
            source_texts=document.source, target_texts=document.target, encoder=metadata,
            storage_root=checkpoint_profile_root / document_leaf,
        )
        artifact = {
            "id": document.id, "scope": "full-document",
            "source_sentences": len(document.source), "target_sentences": len(document.target),
            "cache_entries": [], "complete": False, "checkpoint_complete": False,
        }
        report["artifacts"].append(artifact)
        for span_mode in config["profiles"]:
            entry_result = None
            recovered_error = False
            try:
                check_deadline()
                try:
                    entry_result = local_cache.load(
                        span_mode, max_span, document.source, document.target,
                    )
                except (OSError, ValueError, KeyError) as error:
                    recovered_error = True
                    report.setdefault("errors", []).append({
                        "id": document.id, "mode": span_mode,
                        "source": "output", "error": str(error),
                    })
                    local_cache.quarantine(span_mode, max_span)

                entry_status = "hit" if entry_result else None
                if entry_result is None and restore_cache is not None:
                    try:
                        restored = restore_cache.load(
                            span_mode, max_span, document.source, document.target,
                        )
                        if restored is not None:
                            entry_result = local_cache.import_entry(
                                span_mode, max_span, document.source, document.target,
                                restored["path"],
                            )
                            entry_status = "restored_hit" if entry_result else None
                    except (OSError, ValueError, KeyError) as error:
                        report.setdefault("errors", []).append({
                            "id": document.id, "mode": span_mode,
                            "source": "restore", "error": str(error),
                        })

                if entry_result is None:
                    if span_mode == "generic":
                        source_vectors = prepare_generic(
                            document.source, alignment_config, max_span=max_span, encoder=counted,
                        )
                        target_vectors = prepare_generic(
                            document.target, alignment_config, max_span=max_span, encoder=counted,
                        )
                    else:
                        source_vectors = prepare_sentalign(document.source, max_span, counted)
                        target_vectors = prepare_sentalign(document.target, max_span, counted)
                    entry_result = local_cache.store(
                        span_mode, max_span, document.source, document.target,
                        source_vectors, target_vectors,
                    )
                    entry_status = "recomputed_after_error" if recovered_error else "encoded"
                if entry_result is None:
                    raise ValueError("cache entry was not available after restore or encode")

                checkpoint_path = Path(entry_result["path"])
                checkpoint_status = "verified"
                if checkpoint_root != output_root:
                    checkpoint_path = checkpoint_cache._paths(span_mode, max_span)[0]
                    checkpoint_entry = checkpoint_cache.export_from_path(
                        entry_result["path"], checkpoint_path,
                        span_mode, max_span, document.source, document.target,
                    )
                    if checkpoint_entry is None:
                        raise ValueError(f"checkpoint copy failed verification: {checkpoint_path}")
                else:
                    checkpoint_entry = local_cache.load(
                        span_mode, max_span, document.source, document.target,
                    )
                record = {
                    "mode": span_mode, "status": entry_status,
                    "path": entry_result["path"], "file_sha256": entry_result["file_sha256"],
                    "file_size_bytes": entry_result["file_size_bytes"],
                    "vector_count": entry_result["entry_count"],
                    "checkpoint_path": str(checkpoint_path),
                    "checkpoint_sha256": checkpoint_entry["file_sha256"],
                    "checkpoint_status": checkpoint_status,
                }
                artifact["cache_entries"].append(record)
                report["cache_summary"][entry_status if entry_status in {"hit", "restored_hit"} else "encoded"] += 1
            except _TimeLimitReached:
                report["status"] = "time_limit_reached"
                break
            except Exception as error:
                report.setdefault("errors", []).append({
                    "id": document.id, "mode": span_mode, "source": "resume", "error": str(error),
                })
                report["cache_summary"]["error"] += 1
                artifact["cache_entries"].append({"mode": span_mode, "status": "error", "error": str(error)})
            save_progress()
        successful_modes = {entry.get("mode") for entry in artifact["cache_entries"]
                            if entry.get("status") in {"hit", "restored_hit", "encoded", "recomputed_after_error"}
                            and entry.get("checkpoint_status") == "verified"}
        artifact["complete"] = successful_modes == set(config["profiles"])
        artifact["checkpoint_complete"] = artifact["complete"]
        if artifact["complete"]:
            report["cache_summary"]["documents_complete"] += 1
        report["progress"].update(
            documents_completed=sum(item["complete"] for item in report["artifacts"]),
            current_document=None,
        )
        save_progress()
        if report["status"] == "time_limit_reached":
            break

    if report["status"] != "time_limit_reached":
        pad_path = profile_root / "pad.npy"
        restore_pad = restore_profile_root / "pad.npy" if restore_profile_root else None
        try:
            check_deadline()
            try:
                pad = _verify_pad(pad_path, metadata)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
                report.setdefault("errors", []).append({"source": "output", "mode": "pad", "error": str(error)})
                _quarantine_pad(pad_path)
                pad = None
            if pad is None and restore_pad is not None:
                try:
                    restored_pad = _verify_pad(restore_pad, metadata)
                    if restored_pad is not None:
                        pad_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(restore_pad, pad_path)
                        shutil.copyfile(restore_pad.with_suffix(".json"), pad_path.with_suffix(".json"))
                        pad = _verify_pad(pad_path, metadata)
                except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
                    report.setdefault("errors", []).append({"source": "restore", "mode": "pad", "error": str(error)})
            if pad is None:
                check_deadline()
                vectors = np.asarray(counted.encode(["PAD"]), dtype=np.float32)
                if vectors.shape != (1, 768) or not np.isfinite(vectors).all():
                    raise ValueError(f"invalid LaBSE PAD vector shape/values: {vectors.shape}")
                norm = np.linalg.norm(vectors[0])
                if not np.isfinite(norm) or norm == 0:
                    raise ValueError("invalid LaBSE PAD vector norm")
                vectors[0] /= norm
                _save_pad(profile_root, vectors[0], metadata)
                pad = _verify_pad(pad_path, metadata)
            if checkpoint_root != output_root:
                checkpoint_profile_root.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(pad_path, checkpoint_profile_root / "pad.npy")
                shutil.copyfile(pad_path.with_suffix(".json"), checkpoint_profile_root / "pad.json")
                _verify_pad(checkpoint_profile_root / "pad.npy", metadata)
            report["pad"] = {**pad, "checkpoint_status": "verified"}
        except _TimeLimitReached:
            report["status"] = "time_limit_reached"
        except Exception as error:
            report.setdefault("errors", []).append({"source": "resume", "mode": "pad", "error": str(error)})
            report["cache_summary"]["error"] += 1


def prepare_generic(texts, config, *, max_span, encoder):
    from encoders.labse import prepare_spans
    return prepare_spans(texts, config, max_span=max_span, encoder=encoder)


def prepare_sentalign(texts, max_span, encoder):
    from aligners.sentalign.aligner import prepare_spans
    return prepare_spans(texts, max_span, encoder)
