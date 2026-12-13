import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from chainalign_encoder import cli
from chainalign_encoder.datasets import (
    OPUS_SELECTION, load_han_viet, load_mac, load_opus_books, load_textberg,
)
from chainalign_encoder.pipeline import encode_document
from chainalign_encoder.storage import load_artifact, validate_matrix
from test_encoder_properties import FixtureEncoder, make_document


def put(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def textberg(root):
    put(root / "de/001", "Grüße  \nGleich.\nGleich.")
    put(root / "fr/001", "Bonjour.\nÉgal.")
    put(root / "gold/001", "[0]:[0]\n[1, 2]:[1]")
    return load_textberg(root)


def mac(root):
    path = root / "test/intertext"
    put(path / "test-anno.001_zh.xml", '<text><p id="1"><s id="1:1">他敲門。</s></p></text>')
    put(path / "test-anno.001_en.xml", '<text><p id="2"><s id="2:1">He knocked.</s>'
        '<s id="2:2">Then he waited.</s></p></text>')
    put(path / "test-anno.001_zh.001_en.xml",
        '<linkGrp fromDoc="test-anno.001_zh.xml" toDoc="test-anno.001_en.xml">'
        '<link xtargets="2:1 2:2;1:1"/>'
        '<link xtargets="2:1;missing"/></linkGrp>')
    return load_mac(root)


def opus(root):
    for pair, books in OPUS_SELECTION.items():
        source, target = pair.split("-")
        groups = []
        for book in books:
            src = f"{source}/{book}.xml"
            tgt = f"{target}/{book}.xml"
            for filename in (src, tgt):
                put(root / "Books/xml" / filename,
                    '<text><s id="s2"><chunk><w>Hi</w></chunk><w>!</w></s>'
                    '<s id="s9"><w>Second.</w></s></text>')
            groups.append(f'<linkGrp fromDoc="{src}.gz" toDoc="{tgt}.gz">'
                          '<link xtargets="s2;s2"/><link xtargets="s9;s9"/></linkGrp>')
        with gzip.open(root / f"{pair}.xml.gz", "wt", encoding="utf-8") as stream:
            stream.write("<cesAlign>" + "".join(groups) + "</cesAlign>")
    return load_opus_books(root)


def han_viet(root):
    return load_han_viet(put(root / "han.txt", "天地玄黃。\n重複。\n重複。"),
                         put(root / "viet.txt", "Trời đất huyền hoàng.\nLặp lại."))


@pytest.mark.parametrize(
    ("adapter", "first_text", "first_id", "count"),
    [(textberg, "Grüße  ", "1", 1), (mac, "他敲門。", "1:1", 1),
     (opus, "Hi !", "s2", 7), (han_viet, "天地玄黃。", "1", 1)],
)
def test_adapter_to_downstream(tmp_path, adapter, first_text, first_id, count):
    tmp_path.mkdir(exist_ok=True)
    dataset = adapter(tmp_path)
    assert len(dataset.documents) == count
    doc = dataset.documents[0]
    assert doc.source_sentences[0].text == first_text
    assert doc.source_sentences[0].original_id == first_id
    if adapter is mac:
        assert dataset.gold[doc.document_id].alignments[0].source == (0,)
        assert dataset.gold[doc.document_id].alignments[0].target == (0, 1)
        assert len(dataset.gold[doc.document_id].unmapped) == 1
    result = encode_document(doc, FixtureEncoder(), tmp_path / "artifacts", provenance=dataset.provenance)
    artifact = load_artifact(result.path)
    assert artifact.document == doc
    for k in range(1, 5):
        assert artifact.source[k].shape == (max(0, len(doc.source_sentences) - k + 1), 4)
    assert artifact.metadata["provenance"]["dataset_sha256"] == dataset.provenance["dataset_sha256"]


def test_gold_does_not_change_inference(tmp_path):
    gold = tmp_path / "gold/001"
    dataset = textberg(tmp_path)
    before = load_textberg(tmp_path, include_gold=False)
    put(gold, "[0]:[1]\n[1, 2]:[0]")
    changed = load_textberg(tmp_path)
    assert dataset.gold != changed.gold
    assert dataset.documents == before.documents == changed.documents
    artifacts = [load_artifact(encode_document(data.documents[0], FixtureEncoder(), tmp_path / str(i)).path)
                 for i, data in enumerate((dataset, before, changed))]
    for artifact in artifacts[1:]:
        for k in range(1, 5):
            np.testing.assert_array_equal(artifacts[0].source[k], artifact.source[k])
            np.testing.assert_array_equal(artifacts[0].target[k], artifact.target[k])


@pytest.mark.parametrize("values", [[float("nan"), 1], [float("inf"), 0], [0, 0], [1, 1]])
def test_invalid_values(values):
    with pytest.raises(ValueError):
        validate_matrix(np.array([values], dtype=np.float32), 1, 2)
    with pytest.raises(ValueError):
        validate_matrix(np.array([[1, 0]], dtype=np.float64), 1, 2)


def test_long_spans(tmp_path):
    encoder = FixtureEncoder()
    encoder.max_length = 5
    document = make_document(("four words here now", "next"), ("một",))
    with pytest.raises(ValueError, match="sample source k1.*maximum 6"):
        encode_document(document, encoder, tmp_path)
    result = encode_document(document, encoder, tmp_path, policy="truncate")
    assert result.token_stats["source"]["k2"] == {
        "span_count": 1, "max_observed_tokens": 7, "overlength_spans": 1, "truncated_spans": 1,
    }


@pytest.fixture
def cli_encoder(monkeypatch):
    class CLIEncoder(FixtureEncoder):
        def __init__(self, **kwargs):
            super().__init__()

        def synchronize(self):
            pass

        def reset_peak_memory(self):
            pass

        def peak_gpu_bytes(self):
            return None

    monkeypatch.setattr(cli, "LaBSEEncoder", CLIEncoder)


def test_cli_prepare_and_artifact_validation(tmp_path, cli_encoder):
    root = tmp_path / "inputs"
    textberg(root)
    out = tmp_path / "prepared"
    args = ["--dataset", "textberg", "--root", str(root)]
    assert cli.main(["prepare", *args, "--output", str(out)]) == 0
    assert json.loads((out / "textberg/001/gold.json").read_bytes())["alignments"][0]["source"] == [0]
    assert "alignments" not in json.loads((out / "textberg/001/document.json").read_bytes())

    output = tmp_path / "embeddings"
    report = tmp_path / "run.json"
    for expected in ("cold", "warm"):
        assert cli.main(["benchmark", *args, "--output", str(output), "--report", str(report)]) == 0
        assert json.loads(report.read_bytes())["mode"] == expected
    (out / "textberg/001/gold.json").write_text("invalid gold JSON")
    assert cli.main(["encode", "--dataset", "textberg", "--prepared", str(out),
                     "--output", str(output), "--report", str(report)]) == 0
    assert json.loads(report.read_bytes())["mode"] == "warm"
    document_path = out / "textberg/001/document.json"
    document_path.write_bytes(document_path.read_bytes().replace(b"Gleich", b"Anders", 1))
    assert cli.main(["encode", "--dataset", "textberg", "--prepared", str(out),
                     "--output", str(output)]) == 1
    assert cli.main(["validate-artifacts", "--dataset", "textberg", "--output", str(output)]) == 0
    assert cli.main(["validate-artifacts", "--dataset", "mac", "--output", str(output)]) == 1


def test_cli_partial_report_preserves_successful_document(tmp_path, cli_encoder):
    root = tmp_path / "inputs"
    textberg(root)
    put(root / "de/002", "lang " * 120)
    put(root / "fr/002", "longue")
    output = tmp_path / "embeddings"
    report = tmp_path / "run.json"
    assert cli.main(["benchmark", "--dataset", "textberg", "--root", str(root),
                     "--output", str(output), "--report", str(report)]) == 1
    results = json.loads(report.read_bytes())
    assert results["status"] == "partial"
    assert results["overlength_spans"] == 1
    assert results["failures"][0]["document_id"] == "002"
    assert load_artifact(Path(results["documents"][0]["path"])).document.document_id == "001"
