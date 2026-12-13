"""Run independent encoder inference and report document-level measurements."""

from dataclasses import dataclass
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from .backend import SentenceEncoder
from .model import Document, RESOLUTIONS, digest, spans
from .storage import artifact_identity, generation_lock, load_artifact, publish, validate_matrix


@dataclass(frozen=True)
class EncodeResult:
    path: Path
    cache_hit: bool
    timings: dict[str, float]
    token_stats: dict


class OverlengthError(ValueError):
    def __init__(self, document_id: str, limit: int, token_stats: dict) -> None:
        self.token_stats = token_stats
        affected = [
            f"{side} {resolution}: {stats['overlength_spans']} overlength spans, "
            f"maximum {stats['max_observed_tokens']} tokens"
            for side, resolutions in token_stats.items()
            for resolution, stats in resolutions.items()
            if stats["overlength_spans"]
        ]
        super().__init__(
            f"{document_id} {'; '.join(affected)} (limit {limit}). "
            "Review input or explicitly select --overlength truncate."
        )


def execution_context() -> dict:
    checkout = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=checkout, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain", "--", "src/chainalign_encoder", "pyproject.toml"],
            cwd=checkout, capture_output=True, text=True, check=True,
        ).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unavailable", None
    return {"code_commit": commit, "encoder_checkout_dirty": dirty, "platform": platform.platform(),
            "python": platform.python_version(), "processor": platform.processor() or platform.machine()}


def encode_document(
    document: Document,
    encoder: SentenceEncoder,
    root: Path,
    *,
    policy: str = "error",
    provenance: dict | None = None,
    context: dict | None = None,
) -> EncodeResult:
    if policy not in ("error", "truncate"):
        raise ValueError(f"Unknown overlength policy: {policy}")
    settings = dict(encoder.metadata())
    settings.update(embedding_dimension=encoder.dimension, max_sequence_length=encoder.max_length)
    identity = artifact_identity(document, settings, policy)
    key = digest(identity)
    destination = root / document.dataset_id / document.document_id / key
    timings = dict(span_generation=0.0, token_inspection=0.0, encoding=0.0, artifact_writing=0.0,
                   cache_validation=0.0)
    synchronize = getattr(encoder, "synchronize", None)

    with generation_lock(destination.parent, key):
        if destination.is_dir():
            start = perf_counter()
            try:
                cached = load_artifact(destination)
                return EncodeResult(destination, True, {**timings, "cache_validation": perf_counter() - start},
                                    cached.metadata["token_stats"])
            except ValueError:
                timings["cache_validation"] = perf_counter() - start

        sides = {"source": document.source_sentences, "target": document.target_sentences}
        texts_by_side = {}
        token_stats = {}
        for side, sentences in sides.items():
            texts_by_side[side] = {}
            token_stats[side] = {}
            for k in RESOLUTIONS:
                start = perf_counter()
                texts = [span.text for span in spans(sentences, k)]
                texts_by_side[side][k] = texts
                timings["span_generation"] += perf_counter() - start
                start = perf_counter()
                lengths = encoder.token_lengths(texts) if texts else []
                timings["token_inspection"] += perf_counter() - start
                if len(lengths) != len(texts):
                    raise ValueError(f"{document.document_id} {side} k{k}: token count rows differ from spans")
                maximum = max(lengths, default=0)
                overlength = sum(length > encoder.max_length for length in lengths)
                token_stats[side][f"k{k}"] = {
                    "span_count": len(texts), "max_observed_tokens": maximum,
                    "overlength_spans": overlength,
                    "truncated_spans": overlength if policy == "truncate" else 0,
                }
        if policy == "error" and any(
            stats["overlength_spans"] for resolutions in token_stats.values() for stats in resolutions.values()
        ):
            raise OverlengthError(document.document_id, encoder.max_length, token_stats)

        matrices = {}
        for side, resolutions in texts_by_side.items():
            matrices[side] = {}
            for k, texts in resolutions.items():
                try:
                    if synchronize:
                        synchronize()
                    start = perf_counter()
                    matrix = (encoder.encode(texts) if texts else
                              np.empty((0, encoder.dimension), dtype=np.float32))
                    if synchronize:
                        synchronize()
                    timings["encoding"] += perf_counter() - start
                    validate_matrix(matrix, len(texts), encoder.dimension)
                except (RuntimeError, ValueError) as error:
                    raise ValueError(f"{document.document_id} {side} k{k}: {error}") from error
                matrices[side][k] = matrix
        metadata = {
            "schema_version": identity["schema_version"],
            "cache_key": key, "identity": identity, "dataset_id": document.dataset_id,
            "document_id": document.document_id, "source_language": document.source_language,
            "target_language": document.target_language,
            "source_sentence_count": len(document.source_sentences),
            "target_sentence_count": len(document.target_sentences),
            "token_stats": token_stats, "provenance": provenance or {},
            "execution_context": context if context is not None else execution_context(),
        }
        start = perf_counter()
        publish(destination, document, metadata, matrices["source"], matrices["target"])
        timings["artifact_writing"] += perf_counter() - start
        return EncodeResult(destination, False, timings, token_stats)
