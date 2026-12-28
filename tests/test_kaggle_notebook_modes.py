import hashlib
from pathlib import Path
import tomllib

import numpy as np
import pytest

from paper_experiments import notebook_cache
from paper_experiments.datasets import Document


def config(mode):
    return {
        "dataset_ref": "nvtd1796/chainalign-paper-benchmarks", "dataset_version": 3,
        "dataset_root": "", "kaggle_kernel_slug": "chainalign-labse-cache-text-berg-mvp",
        "private": True, "selection_order": "manifest", "corpus": "textberg",
        "mode": mode, "pilot_id": "001",
        "pilot_sentence_limit": 10, "profiles": ["generic", "sentalign"], "max_span": 4,
        "output_root": "", "restore_root": "", "checkpoint_destination": "",
        "embedding": {"model_id": "sentence-transformers/LaBSE",
                      "revision": notebook_cache.LABSE_REVISION, "device": "cuda",
                      "batch_size": 16, "max_sequence_length": 256, "truncation": "right"},
    }


def fixture_documents(root, corpus, document_ids=None):
    document = Document("001", tuple(f"source {i}" for i in range(12)),
                        tuple(f"target {i}" for i in range(13)), (((0,), (0,)),))
    snapshot = {
        "snapshot_sha256": "snapshot-hash", "distribution_sha256": "distribution-hash",
        "document_ids": ["001", "002", "003"],
        "manifest_totals": {"documents": 3, "source_sentences": 33,
                            "target_sentences": 36, "gold_pairs": 1, "gold_null": 0},
        "validated_scope_totals": {"documents": 1, "source_sentences": 12,
                                   "target_sentences": 13, "gold_pairs": 1, "gold_null": 0},
    }
    return [document], snapshot


class FakeEncoder:
    def __init__(self, alignment_config):
        self.model = type("Model", (), {"device": "cuda:0"})()
        self.calls = []

    def metadata(self):
        return {"model_id": "sentence-transformers/LaBSE", "revision": notebook_cache.LABSE_REVISION,
                "device": "cuda", "batch_size": 16, "max_sequence_length": 256,
                "truncation": "right", "sentence-transformers": "test", "torch": "test",
                "transformers": "test"}

    def encode(self, texts):
        self.calls.append(tuple(texts))
        vectors = np.ones((len(texts), 768), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors


def test_inspect_checks_full_manifest_without_creating_encoder(tmp_path, monkeypatch):
    monkeypatch.setattr(notebook_cache, "load_kaggle_documents", fixture_documents)
    def forbidden(*args):
        raise AssertionError("inspect constructed an encoder")
    report = notebook_cache.run(
        config("inspect"), dataset_root=tmp_path, output_root=tmp_path / "out",
        encoder_factory=forbidden,
        runtime={"python": "test", "cuda_available": False},
    )
    assert report["validation_scope"] == "full-corpus"
    assert report["corpus_totals"]["documents"] == 3
    assert report["encoder_calls"] == 0
    assert report["cache_summary"]["encoder_calls"] == 0


def test_pilot_is_subset_only_and_saves_both_span_modes_and_pad(tmp_path, monkeypatch):
    seen = []
    def selected_loader(root, corpus, *, document_ids=None):
        seen.append(document_ids)
        return fixture_documents(root, corpus, document_ids)
    monkeypatch.setattr(notebook_cache, "load_kaggle_documents", selected_loader)
    encoders = []
    def factory(alignment_config):
        encoder = FakeEncoder(alignment_config)
        encoders.append(encoder)
        return encoder
    report = notebook_cache.run(
        config("pilot"), dataset_root=tmp_path / "input", output_root=tmp_path / "out",
        encoder_factory=factory, runtime={"python": "test", "cuda_available": True,
                                          "gpu_name": "test GPU"},
    )
    artifact = report["artifacts"][0]
    assert seen == [["001"]]
    assert report["validation_scope"] == "selected-document-only"
    assert artifact["scope"] == "subset-only"
    assert (artifact["source_sentences"], artifact["target_sentences"]) == (10, 10)
    assert [entry["mode"] for entry in artifact["cache_entries"]] == ["generic", "sentalign"]
    assert [entry["vector_count"] for entry in artifact["cache_entries"]] == [68, 68]
    assert report["encoder_calls"] == 11
    assert report["encoded_texts"] == 137
    assert artifact["pad"]["dtype"] == "float32"
    pad_path = Path(artifact["pad"]["path"])
    assert pad_path.is_file()
    assert hashlib.sha256(pad_path.read_bytes()).hexdigest() == artifact["pad"]["file_sha256"]
    assert "pilot-prefix-10" in artifact["pad"]["path"]


def test_missing_gpu_fails_before_encoder_initialization(tmp_path, monkeypatch):
    monkeypatch.setattr(notebook_cache, "load_kaggle_documents", fixture_documents)
    def forbidden(*args):
        raise AssertionError("encoder initialized without CUDA")
    with pytest.raises(RuntimeError, match="requires a CUDA GPU"):
        notebook_cache.run(config("pilot"), dataset_root=tmp_path, encoder_factory=forbidden,
                           runtime={"cuda_available": False})


def test_unknown_pilot_id_is_rejected_before_encoder_initialization(tmp_path, monkeypatch):
    def reject_unknown(root, corpus, *, document_ids=None):
        if document_ids != ["missing"]:
            raise AssertionError(f"expected only the requested ID, got {document_ids}")
        raise ValueError("unknown textberg document IDs: ['missing']")
    monkeypatch.setattr(notebook_cache, "load_kaggle_documents", reject_unknown)
    def forbidden(*args):
        raise AssertionError("encoder initialized for an invalid ID")
    invalid = config("pilot")
    invalid["pilot_id"] = "missing"
    with pytest.raises(ValueError, match="unknown textberg document IDs"):
        notebook_cache.run(invalid, dataset_root=tmp_path, encoder_factory=forbidden,
                           runtime={"cuda_available": True})


def test_config_contract_accepts_all_declared_modes_and_defaults_to_inspect():
    text = Path("configs/experiments/embedding-cache/textberg.toml").read_text(encoding="utf-8")
    assert notebook_cache.load_config(text=text)["mode"] == "inspect"
    for mode in ("inspect", "pilot", "resume", "verify"):
        changed = text.replace('mode = "inspect"', f'mode = "{mode}"')
        assert notebook_cache.load_config(text=changed)["mode"] == mode
    with pytest.raises(ValueError, match="device=cuda"):
        notebook_cache.load_config(text=text.replace('device = "cuda"', 'device = "cpu"'))


def test_config_contract_accepts_all_declared_modes_and_defaults_to_inspect():
    text = Path("configs/experiments/embedding-cache/textberg.toml").read_text(encoding="utf-8")
    assert notebook_cache.load_config(text=text)["mode"] == "inspect"
    for mode in ("inspect", "pilot", "resume", "verify"):
        changed = text.replace('mode = "inspect"', f'mode = "{mode}"')
        assert notebook_cache.load_config(text=changed)["mode"] == mode
    with pytest.raises(ValueError, match="device=cuda"):
        notebook_cache.load_config(text=text.replace('device = "cuda"', 'device = "cpu"'))


def test_pilot_saves_completed_span_mode_at_time_limit(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(notebook_cache, "load_kaggle_documents", fixture_documents)
    simulated_seconds = 0

    def current_time():
        return simulated_seconds

    class TimedEncoder(FakeEncoder):
        def encode(self, texts):
            nonlocal simulated_seconds
            result = super().encode(texts)
            simulated_seconds += 1
            return result

    monkeypatch.setattr(notebook_cache, "monotonic", current_time)
    settings = {**config("pilot"), "time_limit_seconds": 8}
    report = notebook_cache.run(
        settings, dataset_root=tmp_path, output_root=tmp_path / "out",
        encoder_factory=TimedEncoder, runtime={"cuda_available": True},
    )
    assert report["status"] == "time_limit_reached"
    artifact = report["artifacts"][0]
    assert not artifact["complete"]
    assert artifact["pad"] is None
    assert [entry["mode"] for entry in artifact["cache_entries"]] == ["generic"]
    entry = artifact["cache_entries"][0]
    assert hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest() == entry["file_sha256"]
    assert json.loads(Path(report["report_path"]).read_text()) == report
