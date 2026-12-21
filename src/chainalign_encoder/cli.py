"""Command-line interface for inspecting, encoding and validating corpora."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import xml.etree.ElementTree as ET
from zipfile import BadZipFile

from .backend import LaBSEEncoder, MODEL_ID, MODEL_REVISION
from .datasets import DATASET_REGISTRY, Dataset, load_han_viet
from .model import Document, RESOLUTIONS, SCHEMA_VERSION, digest, validate_identifier
from .pipeline import OverlengthError, encode_document, execution_context
from .storage import load_artifact, write_json


DEFAULT_OUTPUT = Path("artifacts/embeddings")


def _encoding_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", choices=[MODEL_ID], default=MODEL_ID)
    parser.add_argument("--revision", default=MODEL_REVISION, help="Full LaBSE checkpoint commit SHA.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, help="Reduce the model's effective token limit.")
    parser.add_argument("--overlength", choices=("error", "truncate"), default="error")
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Root for embedding artifacts.")


def _dataset_options(parser: argparse.ArgumentParser, *, allow_prepared: bool) -> None:
    parser.add_argument("--dataset", choices=DATASET_REGISTRY, required=True)
    roots = parser.add_mutually_exclusive_group()
    roots.add_argument("--root", type=Path, help="Dataset directory. Defaults to data/raw/<dataset>.")
    if allow_prepared:
        roots.add_argument("--prepared", type=Path, help="Read document JSON output by prepare.")
    parser.add_argument("--dataset-revision", help="Record the input release if no Git checkout is available.")


def _custom_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--source-language", default="han")
    parser.add_argument("--target-language", default="vi")
    parser.add_argument("--document", default="custom")
    parser.add_argument("--dataset-revision")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproduce ChainAlign's LaBSE span embeddings.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "prepare", "validate-dataset", "encode", "benchmark"):
        sub = commands.add_parser(name)
        _dataset_options(sub, allow_prepared=name in ("encode", "benchmark"))
        sub.add_argument("--report", type=Path, help="Write the JSON report to this file.")
        if name == "prepare":
            sub.add_argument("--output", type=Path, default=Path("artifacts/prepared"))
        if name in ("encode", "benchmark"):
            _encoding_options(sub)
            sub.add_argument("--document", help="Process only this document ID.")
    for name in ("inspect-custom", "encode-custom"):
        custom = commands.add_parser(name)
        _custom_options(custom)
        custom.add_argument("--report", type=Path)
        if name == "encode-custom":
            _encoding_options(custom)
        else:
            custom.add_argument("--gold", type=Path, help="Optional separate zero-based gold JSON.")
    validate = commands.add_parser("validate-artifacts")
    validate.add_argument("--dataset", choices=(*DATASET_REGISTRY, "han_viet"))
    validate.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    validate.add_argument("--path", type=Path, help="Validate one generation.")
    validate.add_argument("--report", type=Path)
    return parser


def _emit(report: dict, path: Path | None) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, report)
    print(json.dumps(report, indent=2))


def _prepare(dataset: Dataset, output: Path) -> None:
    documents = {}
    directory = output / dataset.dataset_id
    for document in dataset.documents:
        path = directory / document.document_id
        path.mkdir(parents=True, exist_ok=True)
        payload = document.to_dict()
        write_json(path / "document.json", payload)
        documents[document.document_id] = digest(payload)
        if document.document_id in dataset.gold:
            write_json(path / "gold.json", {"index_base": 0, **asdict(dataset.gold[document.document_id])})
    with TemporaryDirectory(dir=directory) as staging:
        manifest = Path(staging) / "dataset.json"
        write_json(manifest, {"schema_version": SCHEMA_VERSION, "documents": documents,
                              "provenance": dataset.provenance})
        manifest.replace(directory / "dataset.json")


def _load_prepared(root: Path, dataset_id: str) -> Dataset:
    path = root / dataset_id
    manifest = json.loads((path / "dataset.json").read_bytes())
    if manifest["schema_version"] != SCHEMA_VERSION or not isinstance(manifest["documents"], dict):
        raise ValueError(f"{path}: unsupported prepared dataset manifest")
    documents = []
    for document_id, checksum in manifest["documents"].items():
        validate_identifier(document_id)
        payload = json.loads((path / document_id / "document.json").read_bytes())
        if digest(payload) != checksum:
            raise ValueError(f"{path}: prepared document checksum mismatch: {document_id}")
        doc = Document.from_dict(payload)
        if doc.document_id != document_id:
            raise ValueError(f"{path}: document ID in JSON differs from manifest: {document_id}")
        documents.append(doc)
    return Dataset(dataset_id, tuple(documents), {}, manifest["provenance"])


def _validate_artifacts(args: argparse.Namespace) -> int:
    if args.path is not None:
        paths = (args.path,)
    else:
        base = args.output / args.dataset if args.dataset else args.output
        pattern = "*/*" if args.dataset else "*/*/*"
        paths = tuple(sorted(path for path in base.glob(pattern)
                             if path.is_dir() and not path.name.startswith(".")))
    if not paths:
        raise ValueError("No published encoder artifact generations found")
    results = []
    for path in paths:
        try:
            artifact = load_artifact(path)
            results.append({"path": str(path), "document_id": artifact.document.document_id, "valid": True})
        except ValueError as error:
            results.append({"path": str(path), "error": str(error), "valid": False})
    found = all(item["valid"] for item in results)
    _emit({"status": "complete" if found else "invalid", "artifacts": results}, args.report)
    return 0 if found else 1


def _encode(dataset: Dataset, args: argparse.Namespace, started: float, loading: float) -> int:
    documents = [doc for doc in dataset.documents if not args.document or doc.document_id == args.document]
    if not documents:
        raise ValueError(f"Document {args.document!r} was not found in {dataset.dataset_id}")
    model_start = perf_counter()
    encoder = LaBSEEncoder(revision=args.revision, device=args.device, batch_size=args.batch_size,
                           max_length=args.max_length, cache_dir=args.model_cache)
    encoder.synchronize()
    model_loading = perf_counter() - model_start
    encoder.reset_peak_memory()
    context = execution_context()
    results, failures = [], []
    source_count = target_count = computed_spans = total_spans = 0
    for doc in documents:
        try:
            encoded = encode_document(doc, encoder, args.output, policy=args.overlength,
                                      provenance=dataset.provenance, context=context)
            results.append(asdict(encoded) | {"path": str(encoded.path), "document_id": doc.document_id})
        except (OSError, ValueError, RuntimeError) as error:
            failure = {"document_id": doc.document_id, "error": str(error)}
            if isinstance(error, OverlengthError):
                failure["token_stats"] = error.token_stats
            failures.append(failure)
            print(f"{doc.document_id}: {error}", file=sys.stderr)
            continue
        n_source, n_target = len(doc.source_sentences), len(doc.target_sentences)
        source_count += n_source
        target_count += n_target
        span_count = sum(max(0, n - k + 1) for k in RESOLUTIONS for n in (n_source, n_target))
        total_spans += span_count
        if not encoded.cache_hit:
            computed_spans += span_count
    stage_totals = {stage: sum(item["timings"][stage] for item in results) for stage in (
        "span_generation", "token_inspection", "encoding", "artifact_writing", "cache_validation",
    )}
    cache_hits = sum(item["cache_hit"] for item in results)
    token_rows = [entry for item in (*results, *failures)
                  for side in item.get("token_stats", {}).values() for entry in side.values()]
    report = {
        "status": "complete" if not failures else ("partial" if results else "failed"),
        "scope": "single-document" if args.document else "dataset",
        "mode": "warm" if results and cache_hits == len(results) else "mixed" if cache_hits else "cold",
        "command": args.command, "dataset": dataset.stats(), "encoder": encoder.metadata(),
        "execution_context": context, "overlength_policy": args.overlength,
        "timings_seconds": {"dataset_loading": loading, "model_loading": model_loading, **stage_totals,
                            "end_to_end": perf_counter() - started},
        "source_sentences": source_count, "target_sentences": target_count,
        "spans": total_spans, "embeddings_computed": computed_spans,
        "embeddings_per_second": computed_spans / stage_totals["encoding"] if stage_totals["encoding"] else None,
        "artifact_bytes": sum(path.stat().st_size for item in results for path in Path(item["path"]).iterdir()
                              if path.is_file()),
        "peak_gpu_allocated_bytes": encoder.peak_gpu_bytes(),
        "peak_ram_bytes": None,
        "truncated_spans": sum(row["truncated_spans"] for row in token_rows),
        "overlength_spans": sum(row["overlength_spans"] for row in token_rows),
        "max_observed_tokens": max((row["max_observed_tokens"] for row in token_rows), default=0),
        "documents": results, "failures": failures,
    }
    _emit(report, args.report)
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        if args.command == "validate-artifacts":
            return _validate_artifacts(args)
        started = perf_counter()
        if args.command.endswith("-custom"):
            dataset = load_han_viet(args.source, args.target, source_language=args.source_language,
                                   target_language=args.target_language, document_id=args.document,
                                   revision=args.dataset_revision, gold_path=getattr(args, "gold", None))
        elif getattr(args, "prepared", None) is not None:
            dataset = _load_prepared(args.prepared, args.dataset)
        else:
            root = args.root or (Path("data/raw") / args.dataset)
            dataset = DATASET_REGISTRY[args.dataset](
                root, include_gold=args.command not in ("encode", "benchmark"), revision=args.dataset_revision,
            )
        loading = perf_counter() - started
        if args.command in ("encode", "benchmark", "encode-custom"):
            return _encode(dataset, args, started, loading)
        if args.command == "prepare":
            _prepare(dataset, args.output)
        report = dataset.stats()
        _emit(report, args.report)
        return int(args.command == "validate-dataset" and bool(report["gold_unmapped"]))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ET.ParseError, BadZipFile) as error:
        print(f"chainalign-encoder: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
