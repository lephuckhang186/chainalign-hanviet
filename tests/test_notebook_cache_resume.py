import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from encoders.document_cache import DocumentSpanCache
from paper_experiments import notebook_cache
from paper_experiments.datasets import load_kaggle_documents


CORPUS_IDS = {
    "textberg": ["001", "002"],
    "mac_test": ["001", "chapter-02"],
    "opus_books": ["de-en/Alice_in_wonderland", "en-es/Robinson_Crusoe"],
}


def write_snapshot(root: Path, corpus: str, *, invalid_empty_id: str | None = None):
    root.mkdir(parents=True, exist_ok=True)
    docs = []
    totals = {"documents": 0, "source_sentences": 0, "target_sentences": 0,
              "gold_pairs": 0, "gold_null": 0}
    for index, document_id in enumerate(CORPUS_IDS[corpus]):
        prefix = f"{corpus}/doc-{index}"
        source = [{"id": f"s{j}", "text": f"source {document_id} sentence {j}"} for j in range(3 + index)]
        target = [{"id": f"t{j}", "text": f"target {document_id} sentence {j}"} for j in range(2 + index)]
        if document_id == invalid_empty_id:
            gold = [{"source_ids": [], "target_ids": []}]
        else:
            gold = [{"source_ids": ["s0"], "target_ids": ["t0"]}]
        row = {"id": document_id}
        for name, records in (("source", source), ("target", target), ("gold", gold)):
            rel = f"{prefix}/{name}.jsonl"
            raw = "".join(json.dumps(value) + "\n" for value in records).encode()
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            row[f"{name}_path"] = rel
            row[f"{name}_sha256"] = hashlib.sha256(raw).hexdigest()
            row[f"{name}_rows"] = len(records)
        docs.append(row)
        totals["documents"] += 1
        totals["source_sentences"] += len(source)
        totals["target_sentences"] += len(target)
        totals["gold_null" if document_id == invalid_empty_id else "gold_pairs"] += 1
    lines = ["schema_version = 1", 'input_manifest_sha256 = "resume-fixture"', "",
             f"[{corpus}]"]
    lines.extend(f"{key} = {value}" for key, value in totals.items())
    lines.append("")
    for row in docs:
        lines.extend([f"[[{corpus}.document]]", f'id = {json.dumps(row["id"])}'])
        for name in ("source", "target", "gold"):
            lines.extend([f'{name}_path = {json.dumps(row[f"{name}_path"])}',
                          f'{name}_sha256 = "{row[f"{name}_sha256"]}"',
                          f'{name}_rows = {row[f"{name}_rows"]}'])
        lines.append("")
    (root / "manifest.toml").write_text("\n".join(lines), encoding="utf-8")
    return root


def resume_config(corpus, *, device="cpu", document_ids=None):
    result = {
        "dataset_ref": "nvtd1796/chainalign-paper-benchmarks", "dataset_version": 3,
        "dataset_root": "", "kaggle_kernel_slug": f"chainalign-labse-cache-{corpus.replace('_', '-')}-mvp",
        "private": True, "selection_order": "manifest", "corpus": corpus,
        "mode": "resume", "pilot_id": CORPUS_IDS[corpus][0],
        "pilot_sentence_limit": 10, "time_limit_seconds": 39600,
        "profiles": ["generic", "sentalign"], "max_span": 2,
        "output_root": "", "restore_root": "", "checkpoint_destination": "",
        "embedding": {"model_id": "sentence-transformers/LaBSE",
                      "revision": notebook_cache.LABSE_REVISION, "device": device,
                      "batch_size": 16, "max_sequence_length": 256, "truncation": "right"},
    }
    if document_ids is not None:
        result["document_ids"] = document_ids
    return result


class FakeEncoder:
    instances = []

    def __init__(self, alignment_config):
        self.device = alignment_config.embedding.device
        self.model = type("Model", (), {"device": "cpu:0" if self.device == "cpu" else "cuda:0"})()
        self.calls = []
        self.__class__.instances.append(self)

    def metadata(self):
        return {"model_id": "sentence-transformers/LaBSE", "revision": notebook_cache.LABSE_REVISION,
                "device": self.device, "batch_size": 16, "max_sequence_length": 256,
                "truncation": "right", "sentence-transformers": "fixture",
                "torch": "fixture", "transformers": "fixture"}

    def encode(self, texts):
        self.calls.append(tuple(texts))
        vectors = np.ones((len(texts), 768), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors


def fake_factory(config):
    return FakeEncoder(config)


def all_files(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("corpus", list(CORPUS_IDS))
def test_resume_full_corpus_for_each_mapping_and_reuse_hits(tmp_path, corpus):
    dataset = write_snapshot(tmp_path / corpus, corpus)
    output = tmp_path / "out" / corpus
    report = notebook_cache.run(
        resume_config(corpus), dataset_root=dataset, output_root=output,
        encoder_factory=fake_factory, runtime={"cuda_available": False},
    )
    assert report["status"] == "complete"
    assert [item["id"] for item in report["artifacts"]] == CORPUS_IDS[corpus]
    assert all(item["complete"] and item["checkpoint_complete"] for item in report["artifacts"])
    assert all(entry["checkpoint_status"] == "verified"
               for item in report["artifacts"] for entry in item["cache_entries"])
    assert report["cache_summary"]["documents_complete"] == 2
    assert report["profile_identity"]["artifact_scope"] == "full-document"
    assert report["profile_identity"]["actual_device"] == "cpu:0"
    assert report["encoder_calls"] > 0

    repeated = notebook_cache.run(
        resume_config(corpus), dataset_root=dataset, output_root=output,
        encoder_factory=fake_factory, runtime={"cuda_available": False},
    )
    assert repeated["cache_summary"]["hit"] == 4
    assert repeated["encoder_calls"] == 0
    assert all(item["complete"] for item in repeated["artifacts"])


@pytest.mark.parametrize("corpus", list(CORPUS_IDS))
def test_selected_ids_follow_manifest_order_and_cpu_gpu_profiles_are_distinct(tmp_path, corpus):
    dataset = write_snapshot(tmp_path / "data", corpus)
    ids = CORPUS_IDS[corpus]
    report = notebook_cache.run(
        resume_config(corpus, document_ids=list(reversed(ids))), dataset_root=dataset,
        output_root=tmp_path / "out", encoder_factory=fake_factory,
        runtime={"cuda_available": True},
    )
    assert report["selected_ids"] == ids
    cpu_profile = report["profile"]["profile_id"]
    if corpus == "textberg":
        gpu = notebook_cache.run(
            resume_config(corpus, device="cuda", document_ids=[ids[0]]), dataset_root=dataset,
            output_root=tmp_path / "out", encoder_factory=fake_factory,
            runtime={"cuda_available": True},
        )
        assert gpu["profile"]["profile_id"] != cpu_profile
        assert gpu["cache_summary"]["hit"] == 0
        assert gpu["profile_identity"]["actual_device"] == "cuda:0"


@pytest.mark.parametrize("corpus", CORPUS_IDS)
@pytest.mark.parametrize("use_dataset", [True, False])
def test_restore_reads_verified_entries_without_mutating_input(tmp_path, corpus, use_dataset):
    dataset = write_snapshot(tmp_path / "data", corpus)
    prior = tmp_path / "attached-prior-output"
    first = notebook_cache.run(
        resume_config(corpus), dataset_root=dataset, output_root=prior,
        encoder_factory=fake_factory, runtime={"cuda_available": False},
    )
    if use_dataset:
        shutil.copytree(prior, dataset, dirs_exist_ok=True)
    restore = dataset if use_dataset else prior
    prior_before = all_files(restore)
    current = tmp_path / "new-output"
    settings = resume_config(corpus, document_ids=[CORPUS_IDS[corpus][0]])
    if not use_dataset:
        settings["restore_root"] = str(prior)
    settings["dataset_version"] += 1
    second = notebook_cache.run(
        settings, dataset_root=dataset, output_root=current,
        encoder_factory=fake_factory, runtime={"cuda_available": False},
    )
    assert second["cache_summary"]["restored_hit"] == 2
    assert second["encoder_calls"] == 0
    assert second["restore_root"] == str(restore)
    assert all_files(restore) == prior_before
    assert all(entry["status"] == "restored_hit" for entry in second["artifacts"][0]["cache_entries"])
    assert first["pad"]["file_sha256"] == second["pad"]["file_sha256"]


def test_failed_checkpoint_copy_retries_from_local_hit_without_encoding(tmp_path, monkeypatch):
    corpus = "textberg"
    dataset = write_snapshot(tmp_path / "data", corpus)
    output = tmp_path / "output"
    checkpoint = tmp_path / "checkpoint"
    original_copy = shutil.copyfile
    failed = False

    def fail_first_copy(src, dst, *args, **kwargs):
        nonlocal failed
        if not failed and Path(src).suffix == ".npz" and "embedding_cache" in str(dst):
            failed = True
            Path(dst).write_bytes(Path(src).read_bytes()[:32])
            raise OSError("simulated checkpoint copy interruption")
        return original_copy(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", fail_first_copy)
    settings = resume_config(corpus, document_ids=["001"])
    settings["checkpoint_destination"] = str(checkpoint)
    interrupted = notebook_cache.run(
        settings, dataset_root=dataset, output_root=output,
        encoder_factory=fake_factory, runtime={"cuda_available": False},
    )
    assert interrupted["cache_summary"]["error"] == 1
    assert not interrupted["artifacts"][0]["checkpoint_complete"]

    monkeypatch.setattr(shutil, "copyfile", original_copy)
    resumed = notebook_cache.run(
        settings, dataset_root=dataset, output_root=output,
        encoder_factory=fake_factory, runtime={"cuda_available": False},
    )
    assert resumed["status"] == "complete"
    assert resumed["cache_summary"]["hit"] == 2
    assert resumed["encoder_calls"] == 0
    assert resumed["artifacts"][0]["checkpoint_complete"]
    assert all(Path(entry["checkpoint_path"]).is_file()
               for entry in resumed["artifacts"][0]["cache_entries"])


def test_opus_selected_valid_id_passes_while_full_snapshot_stays_strict(tmp_path):
    corpus = "opus_books"
    dataset = write_snapshot(
        tmp_path / "data", corpus, invalid_empty_id=CORPUS_IDS[corpus][1],
    )
    with pytest.raises(ValueError, match="invalid gold group"):
        notebook_cache.run(
            resume_config(corpus), dataset_root=dataset, output_root=tmp_path / "full",
            encoder_factory=fake_factory, runtime={"cuda_available": False},
        )
    selected = notebook_cache.run(
        resume_config(corpus, document_ids=[CORPUS_IDS[corpus][0]]),
        dataset_root=dataset, output_root=tmp_path / "selected",
        encoder_factory=fake_factory, runtime={"cuda_available": False},
    )
    assert selected["status"] == "complete"
    assert selected["selected_ids"] == [CORPUS_IDS[corpus][0]]
    assert selected["artifacts"][0]["complete"]


def test_partial_and_corrupt_entries_are_quarantined_and_recomputed(tmp_path):
    corpus = "textberg"
    dataset = write_snapshot(tmp_path / "data", corpus)
    output = tmp_path / "out"
    first = notebook_cache.run(
        resume_config(corpus, document_ids=["001"]), dataset_root=dataset,
        output_root=output, encoder_factory=fake_factory,
        runtime={"cuda_available": False},
    )
    generic = next(entry for entry in first["artifacts"][0]["cache_entries"] if entry["mode"] == "generic")
    Path(generic["path"]).with_suffix(".json").unlink()
    sentalign = next(entry for entry in first["artifacts"][0]["cache_entries"] if entry["mode"] == "sentalign")
    with open(sentalign["path"], "ab") as stream:
        stream.write(b"corrupt")
    second = notebook_cache.run(
        resume_config(corpus, document_ids=["001"]), dataset_root=dataset,
        output_root=output, encoder_factory=fake_factory,
        runtime={"cuda_available": False},
    )
    statuses = {entry["mode"]: entry["status"] for entry in second["artifacts"][0]["cache_entries"]}
    assert statuses == {"generic": "recomputed_after_error", "sentalign": "recomputed_after_error"}
    assert second["cache_summary"]["error"] == 0
    assert len(list(output.rglob("quarantine/*"))) >= 2
    assert all(Path(entry["path"]).is_file() for entry in second["artifacts"][0]["cache_entries"])


def test_failed_restore_copy_keeps_source_read_only_and_retries_with_encode(tmp_path, monkeypatch):
    source_cache = DocumentSpanCache(
        tmp_path / "source", manifest_sha256="m", corpus="textberg", document_id="001",
        source_texts=("a", "b"), target_texts=("x",),
        encoder={"model": "labse", "device": "cpu"},
    )
    source_arrays = {1: np.ones((2, 768), dtype=np.float64), 2: np.ones((1, 768), dtype=np.float64)}
    target_arrays = {1: np.ones((1, 768), dtype=np.float64)}
    stored = source_cache.store("generic", 2, ("a", "b"), ("x",), source_arrays, target_arrays)
    original_hash = all_files(tmp_path / "source")
    target_cache = DocumentSpanCache(
        tmp_path / "target", manifest_sha256="m", corpus="textberg", document_id="001",
        source_texts=("a", "b"), target_texts=("x",),
        encoder={"model": "labse", "device": "cpu"},
    )
    original_copy = shutil.copyfile

    def partial_then_fail(src, dst, *args, **kwargs):
        if Path(src) == Path(stored["path"]):
            Path(dst).write_bytes(Path(src).read_bytes()[:20])
            raise OSError("simulated interrupted transfer")
        return original_copy(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", partial_then_fail)
    with pytest.raises(OSError, match="interrupted transfer"):
        target_cache.import_entry("generic", 2, ("a", "b"), ("x",), stored["path"])
    assert target_cache.load("generic", 2, ("a", "b"), ("x",)) is None
    assert all_files(tmp_path / "source") == original_hash

    monkeypatch.setattr(shutil, "copyfile", original_copy)
    imported = target_cache.import_entry("generic", 2, ("a", "b"), ("x",), stored["path"])
    assert imported["file_sha256"] == stored["file_sha256"]


def test_soft_time_limit_keeps_verified_document_entries_for_next_resume(tmp_path, monkeypatch):
    corpus = "textberg"
    dataset = write_snapshot(tmp_path / "data", corpus)
    output = tmp_path / "out"
    seconds = 0

    def fake_time():
        return seconds

    class TimedEncoder(FakeEncoder):
        def encode(self, texts):
            nonlocal seconds
            result = super().encode(texts)
            seconds += 3
            return result

    monkeypatch.setattr(notebook_cache, "monotonic", fake_time)
    settings = resume_config(corpus, document_ids=["001", "002"])
    settings["time_limit_seconds"] = 15
    partial = notebook_cache.run(
        settings, dataset_root=dataset, output_root=output,
        encoder_factory=TimedEncoder, runtime={"cuda_available": False}, started_at=0,
    )
    assert partial["status"] == "time_limit_reached"
    assert partial["artifacts"]
    assert any(entry.get("checkpoint_status") == "verified"
               for item in partial["artifacts"] for entry in item["cache_entries"])
    monkeypatch.setattr(notebook_cache, "monotonic", lambda: 100)
    resumed = notebook_cache.run(
        settings, dataset_root=dataset, output_root=output,
        encoder_factory=FakeEncoder, runtime={"cuda_available": False}, started_at=100,
    )
    assert resumed["status"] == "complete"
    assert all(item["complete"] for item in resumed["artifacts"])
    assert resumed["cache_summary"]["hit"] > 0
