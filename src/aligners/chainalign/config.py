"""ChainAlign parameters and their validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass(frozen=True)
class EmbeddingConfig:
    model_id: str
    revision: str
    device: str
    batch_size: int
    max_sequence_length: int
    truncation: str


@dataclass(frozen=True)
class SeedConfig:
    max_total_sentences: int = 5
    resolutions: tuple[tuple[int, int], ...] | None = None
    threshold_enabled: bool = True
    cosine_threshold: float = 0.3
    band_enabled: bool = True
    band_fraction: float = 0.15
    top_k_enabled: bool = True
    top_k: int = 10
    cosine_exponent: float = 2.0
    use_length_prior: bool = True
    length_exponent: float = 0.5


@dataclass(frozen=True)
class ChainConfig:
    mode: str = "single"
    max_gap: int = 3
    predecessor_limit: int = 200
    min_anchors: int = 1


@dataclass(frozen=True)
class ExtendConfig:
    skip_cost: float = -0.5


@dataclass(frozen=True)
class AlignmentConfig:
    embedding: EmbeddingConfig
    seed: SeedConfig
    chain: ChainConfig
    extend: ExtendConfig


def validate_config(config: AlignmentConfig) -> None:
    embedding = config.embedding
    if not isinstance(embedding.model_id, str) or not embedding.model_id:
        raise ValueError("embedding.model_id must be a non-empty string")
    if not isinstance(embedding.revision, str) or not embedding.revision:
        raise ValueError("embedding.revision must be a non-empty string")
    if not isinstance(embedding.device, str) or not embedding.device:
        raise ValueError("embedding.device must be a non-empty string")
    _positive_int("embedding.batch_size", embedding.batch_size)
    _positive_int("embedding.max_sequence_length", embedding.max_sequence_length)
    if embedding.max_sequence_length < 2:
        raise ValueError("embedding.max_sequence_length must leave room for special tokens")
    if embedding.model_id == "sentence-transformers/LaBSE" and embedding.max_sequence_length > 256:
        raise ValueError("embedding.max_sequence_length exceeds the LaBSE limit of 256")
    if embedding.truncation not in {"left", "right"}:
        raise ValueError("embedding.truncation must be 'left' or 'right'")

    seed = config.seed
    _positive_int("seed.max_total_sentences", seed.max_total_sentences)
    if seed.max_total_sentences < 2:
        raise ValueError("seed.max_total_sentences must be at least 2")
    if seed.resolutions is not None:
        if len(set(seed.resolutions)) != len(seed.resolutions):
            raise ValueError("seed.resolutions must not contain duplicates")
        for source_length, target_length in seed.resolutions:
            _positive_int("seed.resolutions source length", source_length)
            _positive_int("seed.resolutions target length", target_length)
            if source_length + target_length > seed.max_total_sentences:
                raise ValueError("seed.resolutions entries must fit max_total_sentences")
    if not isinstance(seed.threshold_enabled, bool):
        raise ValueError("seed.threshold_enabled must be a boolean")
    _finite_float("seed.cosine_threshold", seed.cosine_threshold)
    if not -1 <= seed.cosine_threshold <= 1:
        raise ValueError("seed.cosine_threshold must be between -1 and 1")
    if not isinstance(seed.band_enabled, bool):
        raise ValueError("seed.band_enabled must be a boolean")
    _finite_float("seed.band_fraction", seed.band_fraction)
    if not 0 < seed.band_fraction <= 1:
        raise ValueError("seed.band_fraction must be in (0, 1]")
    if not isinstance(seed.top_k_enabled, bool):
        raise ValueError("seed.top_k_enabled must be a boolean")
    _positive_int("seed.top_k", seed.top_k)
    _finite_float("seed.cosine_exponent", seed.cosine_exponent)
    if seed.cosine_exponent <= 0:
        raise ValueError("seed.cosine_exponent must be positive")
    if not isinstance(seed.use_length_prior, bool):
        raise ValueError("seed.use_length_prior must be a boolean")
    _finite_float("seed.length_exponent", seed.length_exponent)
    if seed.length_exponent < 0:
        raise ValueError("seed.length_exponent must be non-negative")

    chain = config.chain
    if chain.mode not in {"single", "multi"}:
        raise ValueError("chain.mode must be 'single' or 'multi'")
    _non_negative_int("chain.max_gap", chain.max_gap)
    _positive_int("chain.predecessor_limit", chain.predecessor_limit)
    _positive_int("chain.min_anchors", chain.min_anchors)

    _finite_float("extend.skip_cost", config.extend.skip_cost)
    if config.extend.skip_cost > 0:
        raise ValueError("extend.skip_cost must be non-positive")


def _positive_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _non_negative_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _finite_float(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def effective_config_dict(config: AlignmentConfig) -> dict[str, Any]:
    values = asdict(config)
    values["seed"]["resolutions"] = (
        [list(item) for item in values["seed"]["resolutions"]]
        if values["seed"]["resolutions"] is not None
        else None
    )
    return values
