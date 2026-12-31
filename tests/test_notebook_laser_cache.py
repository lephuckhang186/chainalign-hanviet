from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np

from paper_experiments import notebook_cache
from paper_experiments.datasets import Document


def config(mode, profiles=("laser",)):
    return {
        "dataset_ref": "nvtd1796/chainalign-paper-benchmarks", "dataset_version": 3,
        "dataset_root": "", "kaggle_kernel_slug": "chainalign-labse-cache-text-berg-mvp",
        "private": True, "selection_order": "manifest", "corpus": "textberg",
        "mode": mode, "pilot_id": "001", "pilot_sentence_limit": 2,
        "profiles": list(profiles), "max_span": 2, "time_limit_seconds": 39600,
        "output_root": "", "restore_root": "", "checkpoint_destination": "",
        "embedding": {
            "model_id": "sentence-transformers/LaBSE", "revision": notebook_cache.LABSE_REVISION,
            "device": "cuda", "batch_size": 16, "max_sequence_length": 256,
            "truncation": "right",
        },
        "laser": {
            "backend": "laserembeddings", "device": "cpu", "dimension": 1024,
            "laser_root": "/mounted/LASER", "checkpoint": "/mounted/laser2.pt",
            "tokenizer": "/mounted/laser2.spm",
            "checkpoint_sha256": notebook_cache.LASER_CHECKPOINT_SHA256,
            "tokenizer_sha256": notebook_cache.LASER_TOKENIZER_SHA256,
            "python_executable": "/working/laser-encoder/bin/python",
            "tokenizer_python": "/working/laser-tokenizer/bin/python",
        },
    }


def documents(root, corpus, document_ids=None):
    doc = Document("001", ("source one", "source two", "source three"),
                   ("target one", "target two", "target three"), (((0,), (0,)),))
    snapshot = {
        "snapshot_sha256": "snapshot", "distribution_sha256": "distribution",
        "document_ids": ["001"],
        "manifest_totals": {"documents": 1, "source_sentences": 3,
                            "target_sentences": 3, "gold_pairs": 1, "gold_null": 0},
        "validated_scope_totals": {"documents": 1, "source_sentences": 3,
                                   "target_sentences": 3, "gold_pairs": 1, "gold_null": 0},
    }
    return [doc], snapshot


def laser_arrays(texts, *, max_span):
    return {
        size: np.full((len(texts) - size + 1, 1024), size, dtype=np.float32)
        for size in range(1, min(max_span, len(texts)) + 1)
    }


def ready_assets(laser):
    return {"ready": True, "missing": [], "checksums": {
        "checkpoint": notebook_cache.LASER_CHECKPOINT_SHA256,
        "tokenizer": notebook_cache.LASER_TOKENIZER_SHA256,
    }, "expected_checksums": {
        "checkpoint": notebook_cache.LASER_CHECKPOINT_SHA256,
        "tokenizer": notebook_cache.LASER_TOKENIZER_SHA256,
    }}


def test_laser_pilot_writes_separate_float32_profile_and_pad(tmp_path, monkeypatch):
    monkeypatch.setattr(notebook_cache, "load_kaggle_documents", documents)
    monkeypatch.setattr(notebook_cache, "_laser_asset_status", ready_assets)
    calls = []

    def prepare(texts, laser, *, max_span):
        calls.append(tuple(texts))
        return laser_arrays(texts, max_span=max_span)

    monkeypatch.setattr(notebook_cache, "_prepare_laser", prepare)
    report = notebook_cache.run(
        config("pilot"), dataset_root=tmp_path / "input", output_root=tmp_path / "output",
        runtime={"cuda_available": False},
    )
    artifact = report["artifacts"][0]
    assert report["status"] == "complete"
    assert report["encoder_calls"] == 3
    assert calls == [("source one", "source two"), ("target one", "target two"), ("PAD",)]
    assert artifact["encoder"] == "laser"
    assert artifact["cache_entries"][0]["mode"] == "laser"
    assert artifact["cache_entries"][0]["vector_count"] == 6
    assert artifact["cache_entries"][0]["arrays"]["source"]["1"]["dtype"] == "float32"
    assert artifact["profile_identity"]["actual_device"] == "cpu"
    assert artifact["profile_id"] in artifact["cache_entries"][0]["path"]
    assert artifact["pad"]["shape"] == [1024]
    assert artifact["pad"]["dtype"] == "float32"
    assert Path(artifact["pad"]["path"]).is_file()


def test_laser_resume_restores_full_document_cache_and_pad_without_encoding(tmp_path, monkeypatch):
    monkeypatch.setattr(notebook_cache, "load_kaggle_documents", documents)
    monkeypatch.setattr(notebook_cache, "_laser_asset_status", ready_assets)
    calls = []

    def prepare(texts, laser, *, max_span):
        calls.append(tuple(texts))
        return laser_arrays(texts, max_span=max_span)

    monkeypatch.setattr(notebook_cache, "_prepare_laser", prepare)
    first = notebook_cache.run(
        config("resume"), dataset_root=tmp_path / "dataset", output_root=tmp_path / "first",
        runtime={"cuda_available": False},
    )
    assert first["status"] == "complete"
    assert first["encoder_calls"] == 3
    assert first["artifacts"][0]["scope"] == "full-document"
    first_output = tmp_path / "first"

    calls.clear()
    second_settings = config("resume")
    second_settings["restore_root"] = str(first_output)
    second = notebook_cache.run(
        second_settings, dataset_root=tmp_path / "dataset", output_root=tmp_path / "second",
        runtime={"cuda_available": False},
    )
    assert second["status"] == "complete"
    assert calls == []
    assert second["cache_summary"]["laser_restored_hit"] == 1
    assert second["cache_summary"]["laser_pad_hit"] == 1
    assert second["artifacts"][0]["cache_entries"][0]["checkpoint_status"] == "verified"


def test_laser_inspect_reports_missing_assets_without_loading_an_encoder(tmp_path, monkeypatch):
    monkeypatch.setattr(notebook_cache, "load_kaggle_documents", documents)
    monkeypatch.setattr(notebook_cache, "_laser_asset_status", lambda laser: {
        "ready": False, "missing": ["checkpoint", "tokenizer"], "checksums": {},
        "expected_checksums": {
            "checkpoint": notebook_cache.LASER_CHECKPOINT_SHA256,
            "tokenizer": notebook_cache.LASER_TOKENIZER_SHA256,
        },
    })

    def forbidden(*args, **kwargs):
        raise AssertionError("inspect must not initialize the LASER encoder")

    monkeypatch.setattr(notebook_cache, "_prepare_laser", forbidden)
    result = notebook_cache.run(
        config("inspect"), dataset_root=tmp_path / "dataset", output_root=tmp_path / "output",
        runtime={"cuda_available": False},
    )
    assert result["encoder_calls"] == 0
    assert result["artifacts"][0]["profiles"]["laser"]["status"] == "unavailable"
    assert "checkpoint" in result["artifacts"][0]["profiles"]["laser"]["error"]


def test_laser_pilot_keeps_soft_time_limit_before_next_encoder_call(tmp_path, monkeypatch):
    monkeypatch.setattr(notebook_cache, "load_kaggle_documents", documents)
    monkeypatch.setattr(notebook_cache, "_laser_asset_status", ready_assets)
    monkeypatch.setattr(notebook_cache, "monotonic", lambda: 1.0)

    def forbidden(*args, **kwargs):
        raise AssertionError("the LASER encoder must not start after the soft deadline")

    monkeypatch.setattr(notebook_cache, "_prepare_laser", forbidden)
    settings = config("pilot")
    settings["time_limit_seconds"] = 1
    result = notebook_cache.run(
        settings, dataset_root=tmp_path / "input", output_root=tmp_path / "output",
        runtime={"cuda_available": False}, started_at=0.0,
    )
    assert result["status"] == "time_limit_reached"
    assert result["encoder_calls"] == 0


def test_laser_profile_rejects_changed_locked_checksums():
    settings = config("pilot")
    settings["laser"]["checkpoint_sha256"] = "0" * 64
    try:
        notebook_cache._validate_config(settings)
    except ValueError as error:
        assert "locked Vecalign asset" in str(error)
    else:
        raise AssertionError("changed LASER checksum was accepted")


def test_laser_asset_readiness_checks_locked_files_and_both_python_environments(tmp_path, monkeypatch):
    settings = config("pilot")["laser"]
    root = tmp_path / "LASER"
    root.mkdir()
    settings["laser_root"] = str(root)
    for key in ("checkpoint", "tokenizer", "python_executable", "tokenizer_python"):
        path = tmp_path / key
        path.write_bytes(b"fixture")
        settings[key] = str(path)
    monkeypatch.setattr(
        notebook_cache, "sha256_file",
        lambda path: notebook_cache.LASER_CHECKPOINT_SHA256 if str(path).endswith("checkpoint")
        else notebook_cache.LASER_TOKENIZER_SHA256,
    )

    def probe(command, **kwargs):
        is_encoder = command[0] == settings["python_executable"]
        packages = ({"laserembeddings": "1.1.2", "torch": "1.13.1+cpu",
                     "numpy": "1.26.4", "sacremoses": "0.0.35"} if is_encoder else
                    {"sentencepiece": "0.2.0", "sacremoses": "0.1.0"})
        return SimpleNamespace(returncode=0, stdout=json.dumps({"python": "3.10", "packages": packages}), stderr="")

    monkeypatch.setattr(notebook_cache.subprocess, "run", probe)
    result = notebook_cache._laser_asset_status(settings)
    assert result["ready"]
    assert result["environments"]["encoder"]["actual"]["python"] == "3.10"
    assert result["checksums"]["checkpoint"] == notebook_cache.LASER_CHECKPOINT_SHA256
