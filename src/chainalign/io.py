"""Strict JSONL input and replayable result serialization."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any

from .config import AlignmentConfig, write_effective_config
from .models import AlignmentResult, Sentence


def read_sentences(path: Path) -> tuple[tuple[Sentence, ...], str]:
    try:
        content = path.read_bytes()
        text = content.decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"cannot read UTF-8 input {path}: {error}") from error

    sentences: list[Sentence] = []
    sentence_ids: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            raise ValueError(f"{path}:{line_number}: blank lines are not valid JSONL records")
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number}: each JSONL record must be an object")
        unknown = set(record) - {"text", "sentence_id", "segment_id", "raw_locator"}
        if unknown:
            raise ValueError(f"{path}:{line_number}: unknown field {sorted(unknown)[0]}")
        if "text" not in record or not isinstance(record["text"], str) or not record["text"].strip():
            raise ValueError(f"{path}:{line_number}: text must be a non-empty string")
        for field in ("sentence_id", "segment_id", "raw_locator"):
            if field in record and record[field] is not None and not isinstance(record[field], str):
                raise ValueError(f"{path}:{line_number}: {field} must be a string")
        sentence_id = record.get("sentence_id")
        if sentence_id is not None:
            if sentence_id in sentence_ids:
                raise ValueError(f"{path}:{line_number}: duplicate sentence_id {sentence_id!r}")
            sentence_ids.add(sentence_id)
        sentences.append(
            Sentence(
                text=record["text"],
                position=len(sentences),
                sentence_id=sentence_id,
                segment_id=record.get("segment_id"),
                raw_locator=record.get("raw_locator"),
            )
        )
    return tuple(sentences), hashlib.sha256(content).hexdigest()


def write_run_outputs(
    output_dir: Path,
    result: AlignmentResult,
    config: AlignmentConfig,
    run_metadata: dict[str, Any],
) -> None:
    if output_dir.exists():
        raise ValueError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir()

    try:
        effective_config = output_dir / "config.effective.toml"
        write_effective_config(config, effective_config)
        report = {
            "schema_version": 1,
            "sentences": {
                "source": [_sentence_to_dict(sentence) for sentence in result.source_sentences],
                "target": [_sentence_to_dict(sentence) for sentence in result.target_sentences],
            },
            "pairs": [
                {
                    "source": [pair.source.start, pair.source.end],
                    "target": [pair.target.start, pair.target.end],
                    "origin": pair.origin,
                    "chain_id": pair.chain_id,
                }
                for pair in result.pairs
            ],
            "unaligned": {
                "source": list(result.unaligned_source),
                "target": list(result.unaligned_target),
            },
            "run": run_metadata,
        }
        (output_dir / "alignment.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except Exception:
        for path in output_dir.iterdir():
            path.unlink()
        output_dir.rmdir()
        raise


def _sentence_to_dict(sentence: Sentence) -> dict[str, Any]:
    return {
        "position": sentence.position,
        "text": sentence.text,
        "sentence_id": sentence.sentence_id,
        "segment_id": sentence.segment_id,
        "raw_locator": sentence.raw_locator,
    }


def effective_config_dict(config: AlignmentConfig) -> dict[str, Any]:
    values = asdict(config)
    values["seed"]["resolutions"] = (
        [list(item) for item in values["seed"]["resolutions"]]
        if values["seed"]["resolutions"] is not None
        else None
    )
    return values
