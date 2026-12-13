"""LaBSE loading, token measurement and batched inference."""

from importlib.metadata import version
import math
from pathlib import Path
import re
from typing import Protocol, Sequence

import numpy as np

from .model import digest


MODEL_ID = "sentence-transformers/LaBSE"
MODEL_REVISION = "836121a0533e5664b21c7aacc5d22951f2b8b25b"
LABSE_DIMENSION = 768


class SentenceEncoder(Protocol):
    dimension: int
    max_length: int

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...
    def token_lengths(self, texts: Sequence[str]) -> list[int]: ...
    def metadata(self) -> dict: ...


class LaBSEEncoder:
    def __init__(
        self,
        *,
        revision: str = MODEL_REVISION,
        device: str = "auto",
        batch_size: int = 32,
        max_length: int | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Model revision must be a full Hugging Face commit SHA")
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError("Install the optional LaBSE dependencies (uv sync --extra labse)") from error

        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        elif device == "cuda":
            device = "cuda:0"
        if device != "cpu":
            if not re.fullmatch(r"cuda:[0-9]+", device):
                raise ValueError("Device must be auto, cpu, cuda or cuda:N")
            if not torch.cuda.is_available() or int(device.split(":")[1]) >= torch.cuda.device_count():
                raise ValueError(f"CUDA device {device} is unavailable in this PyTorch environment")
        self.torch = torch
        self.batch_size = batch_size
        self.device = device
        self.revision = revision
        self.model = SentenceTransformer(
            MODEL_ID,
            revision=revision,
            device=device,
            cache_folder=str(cache_dir) if cache_dir else None,
            token=False,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
        self.model.float().eval()
        self.tokenizer = self.model.tokenizer
        limits = [
            self.model.max_seq_length,
            self.tokenizer.model_max_length,
            self.model[0].auto_model.config.max_position_embeddings,
        ]
        self.max_length = int(min(n for n in limits if n is not None and math.isfinite(n) and n > 0))
        if max_length is not None:
            minimum = self.tokenizer.num_special_tokens_to_add() + 1
            if not minimum <= max_length <= self.max_length:
                raise ValueError(f"Model sequence length must be in [{minimum}, {self.max_length}]")
            self.max_length = max_length
        self.model.max_seq_length = self.max_length
        dimension_lookup = getattr(self.model, "get_embedding_dimension", None)
        self.dimension = (dimension_lookup() if dimension_lookup else self.model.get_sentence_embedding_dimension())
        if self.dimension != LABSE_DIMENSION:
            raise ValueError(f"LaBSE returned dimension {self.dimension}, expected {LABSE_DIMENSION}")
        self._tokenizer_identity = digest({
            "configuration": self.tokenizer.backend_tokenizer.to_str(),
            "truncation_side": self.tokenizer.truncation_side,
            "model_max_length": self.tokenizer.model_max_length,
        })

    def token_lengths(self, texts: Sequence[str]) -> list[int]:
        lengths = []
        for start in range(0, len(texts), self.batch_size):
            batch = [text.strip() for text in texts[start:start + self.batch_size]]
            if getattr(self.model[0], "do_lower_case", False):
                batch = [text.lower() for text in batch]
            lengths.extend(self.tokenizer(
                batch, add_special_tokens=True, truncation=False, padding=False, return_length=True,
                return_attention_mask=False, return_token_type_ids=False, verbose=False,
            )["length"])
        return lengths

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        with self.torch.inference_mode():
            return self.model.encode(
                list(texts),
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                precision="float32",
                show_progress_bar=False,
            )

    def metadata(self) -> dict:
        versions = {name: version(name) for name in (
            "numpy", "torch", "transformers", "sentence-transformers", "tokenizers", "huggingface-hub",
        )}
        return {
            "model_id": MODEL_ID,
            "model_revision": self.revision,
            "tokenizer_hash": self._tokenizer_identity,
            "tokenizer_truncation_side": self.tokenizer.truncation_side,
            "embedding_dimension": self.dimension,
            "device": self.device,
            "batch_size": self.batch_size,
            "max_sequence_length": self.max_length,
            "inference_precision": "float32",
            "normalized": True,
            "dependency_versions": versions,
            "cuda_version": self.torch.version.cuda,
            "hardware": self.torch.cuda.get_device_name(self.device) if self.device != "cpu" else None,
            "torch_threads": self.torch.get_num_threads(),
        }

    def synchronize(self) -> None:
        if self.device != "cpu":
            self.torch.cuda.synchronize(self.device)

    def reset_peak_memory(self) -> None:
        if self.device != "cpu":
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def peak_gpu_bytes(self) -> int | None:
        if self.device != "cpu":
            return self.torch.cuda.max_memory_allocated(self.device)
        return None
