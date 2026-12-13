from concurrent.futures import ThreadPoolExecutor
import hashlib
import numpy as np
import pytest

from chainalign_encoder.model import Document, Sentence, spans
from chainalign_encoder.pipeline import encode_document
from chainalign_encoder.storage import load_artifact


class FixtureEncoder:
    dimension = 4
    max_length = 100

    def __init__(self, revision="fixture-1"):
        self.revision = revision
        self.calls = 0

    def metadata(self):
        return {"model_id": "fixture", "model_revision": self.revision, "device": "cpu",
                "batch_size": 2, "max_sequence_length": self.max_length, "normalized": True,
                "embedding_dimension": self.dimension}

    def token_lengths(self, texts):
        return [len(text.split()) + 2 for text in texts]

    @staticmethod
    def vector(text):
        values = np.array(list(hashlib.sha256(text.encode()).digest()[:4]), dtype=np.float32)
        return values / np.linalg.norm(values)

    def encode(self, texts):
        self.calls += 1
        return np.stack([self.vector(text) for text in texts])


def make_document(source=("天地", "玄黃", "宇宙", "洪荒"), target=("Trời đất", "Trời đất")):
    def sentences(values):
        return tuple(Sentence(i, f"id{i + 1}", text) for i, text in enumerate(values))

    return Document("han_viet", "sample", "han", "vi", sentences(source), sentences(target))


@pytest.mark.parametrize("size", range(1, 5))
def test_span_properties(size):
    document = make_document(tuple("甲乙丙丁"[:size]), ("Tiếng Việt",))
    for k in range(1, 5):
        rows = spans(document.source_sentences, k)
        assert len(rows) == max(0, size - k + 1)
        for i, span in enumerate(rows):
            assert (span.start, span.end) == (i, i + k)
            assert span.original_ids == tuple(f"id{j+1}" for j in range(i, i+k))
            assert span.text == " ".join("甲乙丙丁"[i:i+k])
    assert not spans(document.target_sentences, 2)


def test_invalid_documents():
    for source in [(), (" ",), ("",)]:
        with pytest.raises(ValueError):
            make_document(source)
    with pytest.raises(ValueError, match="ID"):
        Document("han_viet", "doc", "han", "vi",
                 (Sentence(0, "a", "甲"), Sentence(1, "a", "乙")),
                 (Sentence(0, "b", "Một"),))


def test_publish_resume_and_recover(tmp_path):
    backend = FixtureEncoder()
    document = make_document()
    abandoned = tmp_path / "han_viet" / "sample" / ".stage-abandoned"
    abandoned.mkdir(parents=True)
    (abandoned / "source_embeddings.npz").touch()
    first = encode_document(document, backend, tmp_path)
    artifact = load_artifact(first.path)
    assert artifact.document == document
    for k in range(1, 5):
        expected = spans(document.source_sentences, k)
        np.testing.assert_allclose(artifact.source[k], [backend.vector(span.text) for span in expected])
        assert artifact.target[k].shape == (max(0, 2 - k + 1), backend.dimension)
        assert artifact.target[k].dtype == np.float32
    calls = backend.calls
    assert encode_document(document, backend, tmp_path).cache_hit
    assert backend.calls == calls
    assert not encode_document(document, FixtureEncoder("updated"), tmp_path).cache_hit
    assert not encode_document(make_document(("新",)), backend, tmp_path).cache_hit
    assert not encode_document(document, backend, tmp_path, policy="truncate").cache_hit
    (first.path / "source_embeddings.npz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        load_artifact(first.path)
    assert not encode_document(document, backend, tmp_path).cache_hit
    assert load_artifact(first.path).document == document


def test_concurrent_publication(tmp_path):
    document = make_document()
    backend = FixtureEncoder()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: encode_document(document, backend, tmp_path), range(2)))
    assert sorted(result.cache_hit for result in results) == [False, True]
    assert results[0].path == results[1].path
    assert load_artifact(results[0].path).document == document
