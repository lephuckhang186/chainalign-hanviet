"""Read and write ChainAlign TOML configuration files."""

from dataclasses import asdict
from pathlib import Path
import tomllib
from typing import Any

from aligners.chainalign.config import (
    AlignmentConfig, ChainConfig, EmbeddingConfig, ExtendConfig, SeedConfig, validate_config,
)


_SECTION_FIELDS: dict[str, set[str]] = {
    "embedding": set(EmbeddingConfig.__dataclass_fields__),
    "seed": set(SeedConfig.__dataclass_fields__),
    "chain": set(ChainConfig.__dataclass_fields__),
    "extend": set(ExtendConfig.__dataclass_fields__),
}
_REQUIRED_EMBEDDING_FIELDS = {"model_id", "revision"}


def load_config(path: Path) -> AlignmentConfig:
    """Load a configuration file and reject unknown or out-of-range values."""
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"cannot read config {path}: {error}") from error

    unknown_sections = set(raw) - set(_SECTION_FIELDS)
    if unknown_sections:
        field = sorted(unknown_sections)[0]
        raise ValueError(f"unknown config section: {field}")

    for section, fields in raw.items():
        if not isinstance(fields, dict):
            raise ValueError(f"{section} must be a TOML table")
        unknown_fields = set(fields) - _SECTION_FIELDS[section]
        if unknown_fields:
            raise ValueError(f"unknown config field {section}.{sorted(unknown_fields)[0]}")

    embedding_values = raw.get("embedding", {})
    missing_embedding = _REQUIRED_EMBEDDING_FIELDS - set(embedding_values)
    if missing_embedding:
        raise ValueError(f"missing config field embedding.{sorted(missing_embedding)[0]}")

    embedding = EmbeddingConfig(
        model_id=embedding_values["model_id"],
        revision=embedding_values["revision"],
        device=embedding_values.get("device", "cpu"),
        batch_size=embedding_values.get("batch_size", 16),
        max_sequence_length=embedding_values.get("max_sequence_length", 256),
        truncation=embedding_values.get("truncation", "right"),
    )
    seed_values = dict(raw.get("seed", {}))
    if "resolutions" in seed_values:
        values = seed_values["resolutions"]
        if not isinstance(values, list) or any(
            not isinstance(item, list) or len(item) != 2 for item in values
        ):
            raise ValueError("seed.resolutions must be an array of [source, target] pairs")
        seed_values["resolutions"] = tuple(tuple(item) for item in values)
    seed = SeedConfig(**seed_values)
    chain = ChainConfig(**raw.get("chain", {}))
    extend = ExtendConfig(**raw.get("extend", {}))
    config = AlignmentConfig(embedding, seed, chain, extend)
    validate_config(config)
    return config


def write_effective_config(config: AlignmentConfig, path: Path) -> None:
    """Write a fully expanded TOML configuration for exact replay."""
    values = asdict(config)
    if values["seed"]["resolutions"] is not None:
        values["seed"]["resolutions"] = [
            list(resolution) for resolution in values["seed"]["resolutions"]
        ]
    else:
        del values["seed"]["resolutions"]
    sections = []
    for section, fields in values.items():
        rows = [f"[{section}]"]
        for name, value in fields.items():
            rows.append(f"{name} = {_toml_value(value)}")
        sections.append("\n".join(rows))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if value is None:
        raise ValueError("TOML does not support null values")
    raise TypeError(f"unsupported TOML value: {type(value).__name__}")
