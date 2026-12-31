import json

import numpy as np
import pytest

from encoders.document_cache import DocumentSpanCache, sha256_file


def cache_at(root, *, device="cuda"):
    return DocumentSpanCache(
        root, manifest_sha256="manifest", corpus="textberg", document_id="001",
        source_texts=("a", "b", "c"), target_texts=("x", "y"),
        encoder={"model": "labse", "revision": "locked", "device": device},
    )


def valid_arrays(dtype):
    source = {1: np.ones((3, 768), dtype=dtype), 2: np.ones((2, 768), dtype=dtype),
              3: np.ones((1, 768), dtype=dtype)}
    target = {1: np.ones((2, 768), dtype=dtype), 2: np.ones((1, 768), dtype=dtype)}
    return source, target


def test_span_rows_dtype_and_readback(tmp_path):
    cache = cache_at(tmp_path)
    source, target = valid_arrays(np.float64)
    stored = cache.store("generic", 4, ("a", "b", "c"), ("x", "y"), source, target)
    loaded = cache.load("generic", 4, ("a", "b", "c"), ("x", "y"))
    assert stored["entry_count"] == 9
    assert loaded["entry_count"] == 9
    assert [array.dtype for array in loaded["source_embeddings"].values()] == [np.float64] * 3
    assert [array.shape[0] for array in loaded["source_embeddings"].values()] == [3, 2, 1]


def test_sentalign_dtype_and_bad_shape_are_rejected(tmp_path):
    cache = cache_at(tmp_path)
    source, target = valid_arrays(np.float32)
    cache.store("sentalign", 4, ("a", "b", "c"), ("x", "y"), source, target)
    wrong_source = {**source, 2: np.ones((1, 768), dtype=np.float32)}
    with pytest.raises(ValueError, match="invalid shape"):
        cache.store("sentalign", 4, ("a", "b", "c"), ("x", "y"), wrong_source, target)
    with pytest.raises(ValueError, match="must use float64"):
        cache.store("generic", 4, ("a", "b", "c"), ("x", "y"), source, target)


def test_missing_pair_and_checksum_failure_are_reported(tmp_path):
    cache = cache_at(tmp_path)
    source, target = valid_arrays(np.float64)
    stored = cache.store("generic", 4, ("a", "b", "c"), ("x", "y"), source, target)
    Path = __import__("pathlib").Path
    metadata_path = Path(stored["metadata_path"])
    metadata_path.unlink()
    with pytest.raises(ValueError, match="incomplete"):
        cache.load("generic", 4, ("a", "b", "c"), ("x", "y"))
    stored = cache.store("generic", 4, ("a", "b", "c"), ("x", "y"), source, target)
    with open(stored["path"], "ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        cache.load("generic", 4, ("a", "b", "c"), ("x", "y"))


def test_profile_mismatch_is_a_miss_and_load_is_read_only(tmp_path, monkeypatch):
    cache = cache_at(tmp_path, device="cpu")
    source, target = valid_arrays(np.float64)
    cache.store("generic", 4, ("a", "b", "c"), ("x", "y"), source, target)
    gpu_cache = cache_at(tmp_path, device="cuda")
    assert gpu_cache.load("generic", 4, ("a", "b", "c"), ("x", "y")) is None
    def no_mkdir(*args, **kwargs):
        raise AssertionError("read-only cache lookup attempted to create a directory")
    monkeypatch.setattr("pathlib.Path.mkdir", no_mkdir)
    assert cache.load("generic", 4, ("a", "b", "c"), ("x", "y"))["status"] == "hit"


def test_export_import_preserve_npz_checksum(tmp_path):
    source_cache = cache_at(tmp_path / "source")
    source, target = valid_arrays(np.float64)
    stored = source_cache.store("generic", 4, ("a", "b", "c"), ("x", "y"), source, target)
    original_hash = sha256_file(__import__("pathlib").Path(stored["path"]))
    exported_path = tmp_path / "transfer" / "entry.npz"
    exported = source_cache.export_entry("generic", 4, ("a", "b", "c"), ("x", "y"), exported_path)
    target_cache = cache_at(tmp_path / "target")
    imported = target_cache.import_entry("generic", 4, ("a", "b", "c"), ("x", "y"), exported_path)
    assert exported["file_sha256"] == original_hash
    assert imported["file_sha256"] == original_hash
