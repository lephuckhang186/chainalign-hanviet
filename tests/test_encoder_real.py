"""Opt-in checkpoint smoke tests. CPU and CUDA are reported separately."""

import os

import numpy as np
import pytest

from chainalign_encoder.backend import LABSE_DIMENSION, LaBSEEncoder
from chainalign_encoder.pipeline import encode_document
from chainalign_encoder.storage import load_artifact
from test_encoder_properties import make_document


pytestmark = pytest.mark.skipif(os.environ.get("CHAINALIGN_REAL_LABSE") != "1", reason="requires LaBSE weights")


@pytest.fixture(scope="module")
def cpu_encoder():
    return LaBSEEncoder(device="cpu", batch_size=4)


def test_real_labse_cpu(cpu_encoder, tmp_path):
    texts = ["他走进房间。", "He entered the room.", "天地玄黃。", "Trời đất huyền hoàng."]
    matrix = cpu_encoder.encode(texts)
    assert matrix.shape == (4, LABSE_DIMENSION) and matrix.dtype == np.float32
    assert np.isfinite(matrix).all()
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4)
    np.testing.assert_allclose(matrix, np.vstack([cpu_encoder.encode([text]) for text in texts]),
                               atol=2e-5, rtol=2e-4)
    document = make_document()
    result = encode_document(document, cpu_encoder, tmp_path)
    artifact = load_artifact(result.path)
    for k in range(1, 5):
        text = " ".join(s.text for s in document.source_sentences[:k])
        np.testing.assert_allclose(artifact.source[k][0], cpu_encoder.encode([text])[0],
                                   atol=2e-5, rtol=2e-4)


def test_real_labse_cuda(cpu_encoder):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("PyTorch cannot access CUDA")
    gpu = LaBSEEncoder(device="cuda", batch_size=2)
    texts = ["天地玄黃。", "He entered the room.", "Trời đất huyền hoàng."]
    cpu_vectors = cpu_encoder.encode(texts)
    gpu_vectors = gpu.encode(texts)
    gpu.synchronize()
    np.testing.assert_allclose(gpu_vectors, cpu_vectors, atol=1e-4, rtol=1e-3)
    assert gpu.peak_gpu_bytes() > 0
