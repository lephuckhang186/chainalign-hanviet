"""Context-bound storage for precomputed document span embeddings."""

from __future__ import annotations

from datetime import datetime, timezone
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid
from typing import Mapping
from urllib.parse import quote

import numpy as np
from numpy.typing import NDArray

try:
    import fcntl
except ImportError:  # pragma: no cover - Kaggle and supported local runs are POSIX.
    fcntl = None


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class DocumentSpanCache:
    """Store arrays only under matching manifest, document, encoder, and span keys."""

    def __init__(
        self,
        root: Path | str,
        *,
        manifest_sha256: str,
        corpus: str,
        document_id: str,
        source_texts: tuple[str, ...] | list[str],
        target_texts: tuple[str, ...] | list[str],
        encoder: Mapping[str, str | int | float],
        storage_root: Path | str | None = None,
    ) -> None:
        source_hash = _sha256_bytes(_canonical(list(source_texts)))
        target_hash = _sha256_bytes(_canonical(list(target_texts)))
        self.root = Path(root)
        self.storage_root = Path(storage_root) if storage_root is not None else None
        self.context = {
            "schema": 1,
            "dataset_manifest_sha256": manifest_sha256,
            "corpus": corpus,
            "document_id": document_id,
            "source_text_sha256": source_hash,
            "target_text_sha256": target_hash,
            "encoder": dict(encoder),
        }
        self.context_sha256 = _sha256_bytes(_canonical(self.context))
        document_dir = quote(document_id, safe="")
        self.directory = (
            self.storage_root if self.storage_root is not None
            else self.root / corpus / document_dir / self.context_sha256[:20]
        )

    def _settings(self, mode: str, max_span: int) -> dict[str, object]:
        if mode not in {"generic", "sentalign", "laser"}:
            raise ValueError(f"unsupported span cache mode: {mode}")
        if type(max_span) is not int or max_span < 1:
            raise ValueError("max_span must be a positive integer")
        return {
            "mode": mode,
            "max_span": max_span,
            "layout": "length-major-start-order-v1",
            "text_construction": (
                "space-join-no-trim-v1" if mode == "generic"
                else "trim-empty-to-BLANK_LINE-space-join-truncate-10000-v1" if mode == "sentalign"
                else "vecalign-laser-space-join-no-trim-v1"
            ),
        }

    def _paths(self, mode: str, max_span: int) -> tuple[Path, Path, str]:
        settings = self._settings(mode, max_span)
        key = _sha256_bytes(_canonical({**self.context, "span_settings": settings}))
        stem = f"{mode}-k{max_span}-{key[:20]}"
        return self.directory / f"{stem}.npz", self.directory / f"{stem}.json", key

    @contextmanager
    def _writer_lock(self, lock_path: Path):
        """Serialize writers for one key; the OS releases this lock if a process exits."""
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as stream:
            if fcntl is None:
                raise RuntimeError("document cache writes require POSIX file locks")
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _quarantine_unlocked(self, mode: str, max_span: int) -> list[str]:
        array_path, metadata_path, _ = self._paths(mode, max_span)
        candidates = [array_path, metadata_path,
                      array_path.with_name(array_path.name + ".tmp"),
                      metadata_path.with_name(metadata_path.name + ".tmp")]
        present = [path for path in candidates if path.exists()]
        if not present:
            return []
        quarantine_dir = self.directory / "quarantine"
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        token = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-{uuid.uuid4().hex[:8]}"
        moved = []
        for path in present:
            target = quarantine_dir / f"{token}-{path.name}"
            os.replace(path, target)
            moved.append(str(target))
        return moved

    def quarantine(self, mode: str, max_span: int) -> list[str]:
        """Move a broken writable entry and its staging files away from the hit path."""
        _, _, key = self._paths(mode, max_span)
        with self._writer_lock(self.directory / f".{key}.lock"):
            return self._quarantine_unlocked(mode, max_span)

    @staticmethod
    def _validate_side(
        arrays, prefix: str, texts: tuple[str, ...] | list[str], max_span: int,
        expected_dtype: str,
    ):
        values = {}
        for size in range(1, min(max_span, len(texts)) + 1):
            key = f"{prefix}_{size}"
            if key not in arrays:
                raise ValueError(f"cache file is missing array {key}")
            value = np.asarray(arrays[key])
            expected_rows = len(texts) - size + 1
            if (value.ndim != 2 or value.shape[0] != expected_rows or value.shape[1] == 0
                    or str(value.dtype) != expected_dtype
                    or not np.isfinite(value).all()):
                raise ValueError(f"cache array {key} has an invalid shape, dtype, or values")
            values[size] = value
        return values

    def load(
        self,
        mode: str,
        max_span: int,
        source_texts: tuple[str, ...] | list[str],
        target_texts: tuple[str, ...] | list[str],
        *,
        path: Path | None = None,
    ) -> dict[str, object] | None:
        array_path, metadata_path, key = self._paths(mode, max_span)
        if path is not None:
            array_path, metadata_path = path, path.with_suffix(".json")
        if not array_path.is_file() and not metadata_path.is_file():
            return None
        if not array_path.is_file() or not metadata_path.is_file():
            raise ValueError(f"incomplete document embedding cache entry: {array_path}")

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid document embedding cache metadata: {metadata_path}") from error
        settings = self._settings(mode, max_span)
        expected_dtype = "float64" if mode == "generic" else "float32"
        if (metadata.get("cache_key") != key or metadata.get("context") != self.context
                or metadata.get("span_settings") != settings or metadata.get("array_file") != array_path.name):
            raise ValueError(f"document embedding cache key mismatch: {array_path}")
        if (metadata.get("file_size_bytes") != array_path.stat().st_size
                or metadata.get("file_sha256") != sha256_file(array_path)):
            raise ValueError(f"document embedding cache checksum mismatch: {array_path}")

        with np.load(array_path, allow_pickle=False) as archive:
            expected = metadata["arrays"]
            if (set(archive.files) != set(expected) or any(
                list(archive[name].shape) != value["shape"] or str(archive[name].dtype) != value["dtype"]
                for name, value in expected.items()
            )):
                raise ValueError(f"document embedding cache shape or dtype mismatch: {array_path}")
            source = self._validate_side(archive, "source", source_texts, max_span, expected_dtype)
            target = self._validate_side(archive, "target", target_texts, max_span, expected_dtype)
        entry_count = sum(value.shape[0] for value in source.values()) + sum(
            value.shape[0] for value in target.values())
        if entry_count != metadata.get("entry_count"):
            raise ValueError(f"document embedding cache entry count mismatch: {array_path}")
        return {
            "status": "hit",
            "cache_key": key,
            "path": str(array_path),
            "metadata_path": str(metadata_path),
            "entry_count": entry_count,
            "file_size_bytes": metadata["file_size_bytes"],
            "file_sha256": metadata["file_sha256"],
            "source_embeddings": source,
            "target_embeddings": target,
        }

    def store(
        self,
        mode: str,
        max_span: int,
        source_texts: tuple[str, ...] | list[str],
        target_texts: tuple[str, ...] | list[str],
        source_embeddings: Mapping[int, NDArray],
        target_embeddings: Mapping[int, NDArray],
    ) -> dict[str, object]:
        _, _, key = self._paths(mode, max_span)
        with self._writer_lock(self.directory / f".{key}.lock"):
            return self._store_unlocked(
                mode, max_span, source_texts, target_texts,
                source_embeddings, target_embeddings,
            )

    def _store_unlocked(
        self,
        mode: str,
        max_span: int,
        source_texts: tuple[str, ...] | list[str],
        target_texts: tuple[str, ...] | list[str],
        source_embeddings: Mapping[int, NDArray],
        target_embeddings: Mapping[int, NDArray],
    ) -> dict[str, object]:
        array_path, metadata_path, key = self._paths(mode, max_span)
        settings = self._settings(mode, max_span)
        expected_dtype = "float64" if mode == "generic" else "float32"
        expected_sizes = range(1, min(max_span, len(source_texts)) + 1)
        if set(source_embeddings) != set(expected_sizes):
            raise ValueError("source span arrays do not match cache span settings")
        expected_sizes = range(1, min(max_span, len(target_texts)) + 1)
        if set(target_embeddings) != set(expected_sizes):
            raise ValueError("target span arrays do not match cache span settings")

        source = self._validate_mapping(source_embeddings, source_texts, "source")
        target = self._validate_mapping(target_embeddings, target_texts, "target")
        if any(str(value.dtype) != expected_dtype for value in (*source.values(), *target.values())):
            raise ValueError(f"{mode} span arrays must use {expected_dtype}")
        try:
            existing = self.load(mode, max_span, source_texts, target_texts)
        except (OSError, ValueError, KeyError):
            self._quarantine_unlocked(mode, max_span)
            existing = None
        if existing is not None:
            return existing
        payload = {**source, **target}
        array_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = array_path.with_name(array_path.name + ".tmp")
        metadata_tmp = metadata_path.with_name(metadata_path.name + ".tmp")
        temporary.unlink(missing_ok=True)
        metadata_tmp.unlink(missing_ok=True)
        with temporary.open("wb") as stream:
            np.savez(stream, **payload)
            stream.flush()
            os.fsync(stream.fileno())

        entry_count = sum(value.shape[0] for value in source_embeddings.values()) + sum(
            value.shape[0] for value in target_embeddings.values())
        metadata = {
            "cache_key": key,
            "context": self.context,
            "span_settings": settings,
            "array_file": array_path.name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "entry_count": entry_count,
            "file_size_bytes": temporary.stat().st_size,
            "file_sha256": sha256_file(temporary),
            "arrays": {
                name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for name, value in payload.items()
            },
        }
        metadata_tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
        with metadata_tmp.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, array_path)
        os.replace(metadata_tmp, metadata_path)
        try:
            verified = self.load(mode, max_span, source_texts, target_texts)
        except (OSError, ValueError, KeyError):
            self._quarantine_unlocked(mode, max_span)
            raise
        if verified is None:
            self._quarantine_unlocked(mode, max_span)
            raise ValueError(f"stored cache entry disappeared before verification: {array_path}")
        return {
            "status": "miss-store",
            "cache_key": key,
            "path": str(array_path),
            "metadata_path": str(metadata_path),
            "entry_count": entry_count,
            "file_size_bytes": metadata["file_size_bytes"],
            "file_sha256": metadata["file_sha256"],
        }

    def export_entry(
        self,
        mode: str,
        max_span: int,
        source_texts: tuple[str, ...] | list[str],
        target_texts: tuple[str, ...] | list[str],
        destination: Path | str,
    ) -> dict[str, object] | None:
        """Copy a verified NPZ/JSON pair without changing either file's bytes."""
        entry = self.load(mode, max_span, source_texts, target_texts)
        if entry is None:
            return None
        source_path = Path(entry["path"])
        return self.export_from_path(
            source_path, destination, mode, max_span, source_texts, target_texts,
        )

    def import_entry(
        self,
        mode: str,
        max_span: int,
        source_texts: tuple[str, ...] | list[str],
        target_texts: tuple[str, ...] | list[str],
        source_path: Path | str,
    ) -> dict[str, object] | None:
        """Read a verified external pair, then preserve it at the local cache key."""
        source_path = Path(source_path)
        entry = self.load(mode, max_span, source_texts, target_texts, path=source_path)
        if entry is None:
            return None
        destination, _, _ = self._paths(mode, max_span)
        return self.export_from_path(
            source_path, destination, mode, max_span, source_texts, target_texts,
        )

    def export_from_path(self, source_path, destination, mode, max_span, source_texts, target_texts):
        """Copy an already validated path into this cache's canonical location."""
        source_path = Path(source_path)
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        source_verified = self.load(mode, max_span, source_texts, target_texts, path=source_path)
        if source_verified is None:
            return None
        canonical_path, _, key = self._paths(mode, max_span)
        with self._writer_lock(self.directory / f".{key}.lock"):
            if destination == canonical_path:
                try:
                    current = self.load(mode, max_span, source_texts, target_texts)
                except (OSError, ValueError, KeyError):
                    self._quarantine_unlocked(mode, max_span)
                    current = None
                if current is not None:
                    return current
            token = uuid.uuid4().hex
            temporary_array = destination.with_name(f".{destination.stem}.{token}.tmp.npz")
            temporary_metadata = temporary_array.with_suffix(".json")
            try:
                shutil.copyfile(source_path, temporary_array)
                metadata = json.loads(source_path.with_suffix(".json").read_text(encoding="utf-8"))
                metadata["array_file"] = destination.name
                temporary_metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
                with temporary_array.open("rb") as stream:
                    os.fsync(stream.fileno())
                with temporary_metadata.open("rb") as stream:
                    os.fsync(stream.fileno())
                os.replace(temporary_array, destination)
                os.replace(temporary_metadata, destination.with_suffix(".json"))
                verified = self.load(mode, max_span, source_texts, target_texts, path=destination)
                if verified is None:
                    raise ValueError(f"copied cache entry disappeared: {destination}")
                return verified
            except Exception:
                temporary_array.unlink(missing_ok=True)
                temporary_metadata.unlink(missing_ok=True)
                if destination == canonical_path:
                    self._quarantine_unlocked(mode, max_span)
                raise

    @staticmethod
    def _validate_mapping(mapping, texts, prefix):
        result = {}
        for size, raw in mapping.items():
            key = f"{prefix}_{size}"
            value = np.asarray(raw)
            expected_rows = len(texts) - size + 1
            if (value.ndim != 2 or value.shape[0] != expected_rows or value.shape[1] == 0
                    or not np.isfinite(value).all()):
                raise ValueError(f"span array {key} has an invalid shape or values")
            result[key] = np.ascontiguousarray(value)
        return result
