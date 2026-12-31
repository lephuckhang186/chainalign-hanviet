"""Encode contiguous spans through the LASER embedding CLI."""

import sys
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def prepare_spans(texts, *, laser_root, checkpoint, tokenizer, max_span, dimension=1024,
                  checkpoint_sha256=None, tokenizer_sha256=None, backend="official", python_executable=None,
                  tokenizer_python=None):
    if max_span < 1 or dimension < 1:
        raise ValueError("max_span and dimension must be positive")
    if not texts:
        return {}
    for path, expected in ((checkpoint, checkpoint_sha256), (tokenizer, tokenizer_sha256)):
        if expected is not None:
            digest = hashlib.sha256()
            with Path(path).open('rb') as model_file:
                for chunk in iter(lambda: model_file.read(1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f'LASER checksum mismatch: {path}')
    script = Path(laser_root).resolve() / "source/embed.py"
    lengths = range(1, min(len(texts), max_span) + 1)
    spans = [
        " ".join(texts[start:start + length]).replace("\n", " ")
        for length in lengths for start in range(len(texts) - length + 1)
    ]
    with TemporaryDirectory() as folder:
        inputs = Path(folder) / "spans.txt"
        outputs = Path(folder) / "spans.emb"
        inputs.write_text("\n".join(spans) + "\n", encoding="utf-8")
        if backend == "official":
            command = [sys.executable, str(script), "--cpu", "--input", str(inputs),
                       "--output", str(outputs), "--encoder", str(checkpoint), "--spm-model", str(tokenizer)]
        elif backend == "laserembeddings":
            if not tokenizer_python or not python_executable:
                raise ValueError("tokenizer_python and python_executable are required for separate LASER environments")
            tokens = Path(folder) / "tokens.txt"
            token_process = subprocess.run(
                [tokenizer_python, "-m", "encoders.laser_worker", "tokenize",
                 str(inputs), str(tokens), str(tokenizer)], capture_output=True, text=True,
            )
            if token_process.returncode:
                raise RuntimeError(token_process.stderr.strip() or token_process.stdout.strip())
            command = [python_executable or sys.executable, "-m", "encoders.laser_worker",
                       "encode", str(tokens), str(outputs), str(checkpoint)]
        else:
            raise ValueError(f"unknown LASER backend: {backend}")
        process = subprocess.run(
            command,
            capture_output=True, text=True,
        )
        if process.returncode:
            raise RuntimeError(process.stderr.strip() or process.stdout.strip())
        vectors = np.fromfile(outputs, dtype="<f4")
    if vectors.size != len(spans) * dimension or not np.isfinite(vectors).all():
        raise ValueError("LASER returned invalid span embeddings")
    vectors = vectors.reshape(-1, dimension)
    result = {}
    offset = 0
    for length in lengths:
        count = len(texts) - length + 1
        result[length] = vectors[offset:offset + count]
        offset += count
    return result
