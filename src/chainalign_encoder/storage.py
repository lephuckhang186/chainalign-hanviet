"""Whole-document artifact publication and validated model-free loading."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from zipfile import BadZipFile

import numpy as np

from .model import Document, RESOLUTIONS, SCHEMA_VERSION, SEPARATOR, digest, json_bytes


MATRIX_KEYS = {f"k{k}" for k in RESOLUTIONS}
PAYLOAD_FILES = (
    "document.json", "metadata.json", "source_embeddings.npz",
    "target_embeddings.npz", "validation.json",
)


def write_json(path: Path, value: object) -> None:
    path.write_bytes(json_bytes(value) + b"\n")


def _checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def validate_matrix(matrix: np.ndarray, rows: int, dimension: int) -> None:
    if matrix.shape != (rows, dimension) or matrix.dtype != np.float32:
        raise ValueError(f"Expected float32 matrix ({rows}, {dimension}), got {matrix.shape} {matrix.dtype}")
    if not np.isfinite(matrix).all():
        raise ValueError("Matrix contains NaN or Inf")
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, rtol=0, atol=1e-4):
        raise ValueError("Matrix contains vectors outside the unit norm tolerance")


def artifact_identity(document: Document, encoder: dict, policy: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION, "document_hash": digest(document.to_dict()),
        "source_content_hash": digest([(s.original_id, s.text) for s in document.source_sentences]),
        "target_content_hash": digest([(s.original_id, s.text) for s in document.target_sentences]),
        "encoder": encoder, "resolutions": list(RESOLUTIONS), "span_separator": SEPARATOR,
        "stride": 1, "span_interval": "half-open", "index_base": 0, "storage_dtype": "float32",
        "truncation_policy": policy,
    }


@dataclass(frozen=True)
class Artifact:
    document: Document
    metadata: dict
    source: dict[int, np.ndarray]
    target: dict[int, np.ndarray]


def _load_arrays(path: Path, count: int, dimension: int) -> dict[int, np.ndarray]:
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != MATRIX_KEYS or len(arrays.files) != len(MATRIX_KEYS):
            raise ValueError(f"{path.name}: expected exactly k1 through k4")
        matrices = {k: arrays[f"k{k}"] for k in RESOLUTIONS}
    for k, matrix in matrices.items():
        validate_matrix(matrix, max(0, count - k + 1), dimension)
    return matrices


def load_artifact(path: Path) -> Artifact:
    return _read_artifact(path, verify_location=True)


def _read_artifact(path: Path, *, verify_location: bool) -> Artifact:
    try:
        hashes = json.loads((path / "checksums.json").read_bytes())
        if set(hashes) != set(PAYLOAD_FILES):
            raise ValueError("Invalid checksum manifest")
        for name in PAYLOAD_FILES:
            if _checksum(path / name) != hashes[name]:
                raise ValueError(f"checksum mismatch for {name}")
        document = Document.from_dict(json.loads((path / "document.json").read_bytes()))
        metadata = json.loads((path / "metadata.json").read_bytes())
        identity = metadata["identity"]
        expected = artifact_identity(document, identity["encoder"], identity["truncation_policy"])
        key = digest(expected)
        if identity != expected or key != metadata["cache_key"]:
            raise ValueError("Artifact identity mismatch")
        for field in ("schema_version", "dataset_id", "document_id", "source_language", "target_language"):
            value = SCHEMA_VERSION if field == "schema_version" else getattr(document, field)
            if metadata[field] != value:
                raise ValueError(f"Artifact {field} mismatch")
        if verify_location and (path.parent.parent.name, path.parent.name, path.name) != (
            document.dataset_id, document.document_id, key
        ):
            raise ValueError("Artifact directory does not match embedded dataset, document and cache identity")
        dimension = identity["encoder"]["embedding_dimension"]
        if type(dimension) is not int or dimension <= 0 or identity["encoder"]["normalized"] is not True:
            raise ValueError("Invalid embedding dimension or normalization contract")
        n_source, n_target = len(document.source_sentences), len(document.target_sentences)
        if (metadata["source_sentence_count"], metadata["target_sentence_count"]) != (n_source, n_target):
            raise ValueError("Artifact sentence count mismatch")
        source = _load_arrays(path / "source_embeddings.npz", n_source, dimension)
        target = _load_arrays(path / "target_embeddings.npz", n_target, dimension)
        validation = json.loads((path / "validation.json").read_bytes())
        if validation != {"schema_version": SCHEMA_VERSION, "validated": True, "matrices": 8}:
            raise ValueError("Invalid artifact validation record")
        return Artifact(document, metadata, source, target)
    except (OSError, ValueError, KeyError, TypeError, EOFError, AttributeError, BadZipFile) as error:
        raise ValueError(f"Invalid embedding artifact {path}: {error}") from error


@contextmanager
def generation_lock(parent: Path, key: str):
    """Release the writer lock when the process exits, including on interruption."""
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / f".{key}.lock").open("a+b") as stream:
        if os.name == "nt":
            import errno
            import msvcrt

            while True:
                try:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(0.1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
            yield


def publish(
    destination: Path, document: Document, metadata: dict,
    source: dict[int, np.ndarray], target: dict[int, np.ndarray],
) -> None:
    """Publish a fully verified generation while the caller holds its lock."""
    with TemporaryDirectory(prefix=".stage-", dir=destination.parent) as temp:
        stage = Path(temp) / "generation"
        stage.mkdir()
        for side, matrices in (("source", source), ("target", target)):
            np.savez(stage / f"{side}_embeddings.npz", **{f"k{k}": matrix for k, matrix in matrices.items()})
        write_json(stage / "document.json", document.to_dict())
        write_json(stage / "metadata.json", metadata)
        write_json(stage / "validation.json", {"schema_version": SCHEMA_VERSION,
                                               "validated": True, "matrices": 8})
        write_json(stage / "checksums.json", {name: _checksum(stage / name) for name in PAYLOAD_FILES})
        _read_artifact(stage, verify_location=False)
        if destination.exists():
            # Only invalid generations reach this point. Move them out of the
            # public path before installing the validated replacement.
            shutil.move(destination, Path(temp) / "invalid")
        stage.rename(destination)
