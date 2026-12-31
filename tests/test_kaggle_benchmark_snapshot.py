import hashlib
import json
from pathlib import Path

import pytest

from paper_experiments.datasets import load_kaggle_documents


def write_snapshot(root: Path, *, documents=None):
    root.mkdir(parents=True, exist_ok=True)
    documents = documents or [
        {"id": "001", "prefix": "textberg/001", "source": ["s1", "s2"],
         "target": ["t1", "t2"], "gold": [{"source_ids": ["s2"], "target_ids": ["t1"]}]}
    ]
    rows = []
    file_manifest = []
    source_total = target_total = gold_total = 0
    for doc in documents:
        row = {"id": doc["id"]}
        for field in ("source", "target", "gold"):
            records = doc[field]
            if field in {"source", "target"}:
                records = [{"id": f"{field[0]}{i + 1}", "text": text}
                           for i, text in enumerate(records)]
            rel = f"{doc['prefix']}/{field}.jsonl"
            raw = "".join(json.dumps(item) + "\n" for item in records).encode()
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            row[f"{field}_path"] = rel
            row[f"{field}_sha256"] = hashlib.sha256(raw).hexdigest()
            row[f"{field}_rows"] = len(records)
            file_manifest.append((rel, row[f"{field}_sha256"], len(records)))
        source_total += row["source_rows"]
        target_total += row["target_rows"]
        gold_total += row["gold_rows"]
        rows.append(row)
    lines = [
        "schema_version = 1", 'input_manifest_sha256 = "original-snapshot-hash"',
        "", "[textberg]", f"documents = {len(rows)}",
        f"source_sentences = {source_total}", f"target_sentences = {target_total}",
        f"gold_pairs = {gold_total}", "gold_null = 0", "",
    ]
    for row in rows:
        lines.extend(["[[textberg.document]]", f'id = "{row["id"]}"'])
        for field in ("source", "target", "gold"):
            lines.append(f'{field}_path = "{row[field + "_path"]}"')
            lines.append(f'{field}_sha256 = "{row[field + "_sha256"]}"')
            lines.append(f'{field}_rows = {row[field + "_rows"]}')
        lines.append("")
    (root / "manifest.toml").write_text("\n".join(lines), encoding="utf-8")
    return root


def test_jsonl_ids_gold_order_and_distribution_checksum(tmp_path):
    root = write_snapshot(tmp_path / "snapshot")
    documents, snapshot = load_kaggle_documents(root, "textberg")
    assert documents[0].source_ids == ("s1", "s2")
    assert documents[0].gold == (((1,), (0,)),)
    assert snapshot["distribution_sha256"] == hashlib.sha256((root / "manifest.toml").read_bytes()).hexdigest()
    assert snapshot["snapshot_sha256"] == "original-snapshot-hash"


def test_checksum_mismatch_is_rejected(tmp_path):
    root = write_snapshot(tmp_path / "snapshot")
    path = root / "textberg/001/source.jsonl"
    path.write_text('{"id":"s1","text":"changed"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_kaggle_documents(root, "textberg")


def test_duplicate_sentence_id_is_rejected(tmp_path):
    root = write_snapshot(tmp_path / "snapshot")
    path = root / "textberg/001/source.jsonl"
    rows = [{"id": "same", "text": "one"}, {"id": "same", "text": "two"}]
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.write_bytes(raw)
    manifest = (root / "manifest.toml").read_text(encoding="utf-8")
    old_hash = hashlib.sha256(b'{"id": "s1", "text": "s1"}\n{"id": "s2", "text": "s2"}\n').hexdigest()
    manifest = manifest.replace(old_hash, hashlib.sha256(raw).hexdigest())
    (root / "manifest.toml").write_text(manifest, encoding="utf-8")
    with pytest.raises(ValueError, match="invalid or duplicate sentence ID"):
        load_kaggle_documents(root, "textberg")


def test_unknown_gold_sentence_and_empty_group_are_rejected(tmp_path):
    unknown = write_snapshot(tmp_path / "unknown", documents=[
        {"id": "001", "prefix": "textberg/001", "source": ["s1"], "target": ["t1"],
         "gold": [{"source_ids": ["missing"], "target_ids": ["t1"]}]}
    ])
    with pytest.raises(ValueError, match="unknown sentence"):
        load_kaggle_documents(unknown, "textberg")
    empty = write_snapshot(tmp_path / "empty", documents=[
        {"id": "001", "prefix": "textberg/001", "source": ["s1"], "target": ["t1"],
         "gold": [{"source_ids": [], "target_ids": []}]}
    ])
    with pytest.raises(ValueError, match="invalid gold group"):
        load_kaggle_documents(empty, "textberg")


def test_opus_book_title_is_distinct_across_language_pairs(tmp_path):
    from paper_experiments.datasets import load_kaggle_documents as load

    root = tmp_path / "opus"
    root.mkdir()
    # The production loader preserves pair-qualified IDs; this fixture focuses on identity.
    # Text+Berg JSONL format is used for a compact duplicate-title manifest.
    docs = [
        {"id": "de-en/Alice_in_wonderland", "prefix": "textberg/de-en-Alice",
         "source": ["de"], "target": ["en"], "gold": [{"source_ids": ["s1"], "target_ids": ["t1"]}]},
        {"id": "en-es/Alice_in_wonderland", "prefix": "textberg/en-es-Alice",
         "source": ["en"], "target": ["es"], "gold": [{"source_ids": ["s1"], "target_ids": ["t1"]}]},
    ]
    write_snapshot(root, documents=docs)
    # Re-label fixture corpus as OPUS by changing the manifest table and call parameter.
    manifest = (root / "manifest.toml").read_text(encoding="utf-8")
    manifest = manifest.replace("[textberg]", "[opus_books]").replace("[[textberg.document]]", "[[opus_books.document]]")
    manifest = manifest.replace("textberg/", "opus_books/")
    (root / "manifest.toml").write_text(manifest, encoding="utf-8")
    for path in (root / "textberg").rglob("*"):
        if path.is_file():
            new = root / "opus_books" / path.relative_to(root / "textberg")
            new.parent.mkdir(parents=True, exist_ok=True)
            new.write_bytes(path.read_bytes())
    # Update paths in manifest and retain each pair-qualified document ID.
    manifest = (root / "manifest.toml").read_text(encoding="utf-8").replace("textberg/", "opus_books/")
    (root / "manifest.toml").write_text(manifest, encoding="utf-8")
    documents, _ = load(root, "opus_books")
    assert [document.id for document in documents] == ["de-en/Alice_in_wonderland", "en-es/Alice_in_wonderland"]
