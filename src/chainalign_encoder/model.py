"""Sentence records and deterministic multi-resolution spans."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
from typing import Sequence


SCHEMA_VERSION = "1.0"
RESOLUTIONS = (1, 2, 3, 4)
SEPARATOR = " "


def json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def digest(value: object) -> str:
    return sha256(json_bytes(value)).hexdigest()


def validate_identifier(value: str) -> None:
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", value)
        or value.endswith(".")
        or re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", value.split(".")[0], re.I)
    ):
        raise ValueError(f"Invalid artifact identifier: {value!r}")


@dataclass(frozen=True)
class Sentence:
    index: int
    original_id: str
    text: str


@dataclass(frozen=True)
class Document:
    dataset_id: str
    document_id: str
    source_language: str
    target_language: str
    source_sentences: tuple[Sentence, ...]
    target_sentences: tuple[Sentence, ...]

    def __post_init__(self) -> None:
        validate_identifier(self.dataset_id)
        validate_identifier(self.document_id)
        for language in (self.source_language, self.target_language):
            if not isinstance(language, str) or not language.strip():
                raise ValueError("Both document languages are required")
        for label, sentences in (("source", self.source_sentences), ("target", self.target_sentences)):
            prefix = f"{self.dataset_id}/{self.document_id} {label}"
            if not sentences:
                raise ValueError(f"{prefix}: empty document side")
            ids = set()
            for index, sentence in enumerate(sentences):
                if type(sentence.index) is not int or sentence.index != index:
                    raise ValueError(f"{prefix}: noncontiguous index at {index}")
                item_id = sentence.original_id
                if not isinstance(item_id, str) or not item_id.strip() or item_id in ids:
                    raise ValueError(f"{prefix}: missing or duplicate sentence ID at {index}")
                if not isinstance(sentence.text, str) or not sentence.text.strip():
                    raise ValueError(f"{prefix}: empty sentence at {index} (ID {item_id!r})")
                ids.add(item_id)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, payload: dict) -> "Document":
        values = dict(payload)
        if values.pop("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported document schema")
        for side in ("source_sentences", "target_sentences"):
            values[side] = tuple(Sentence(**row) for row in values[side])
        return cls(**values)


@dataclass(frozen=True)
class Link:
    source: tuple[int, ...]
    target: tuple[int, ...]


@dataclass(frozen=True)
class UnmappedLink:
    source_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class GoldAlignment:
    document_id: str
    alignments: tuple[Link, ...]
    unmapped: tuple[UnmappedLink, ...] = ()

    def validate(self, document: Document) -> None:
        if self.document_id != document.document_id:
            raise ValueError("Gold document ID differs from the sentence document")
        for link in self.alignments:
            if not link.source and not link.target:
                raise ValueError(f"{self.document_id}: empty gold link")
            for indices, count in (
                (link.source, len(document.source_sentences)),
                (link.target, len(document.target_sentences)),
            ):
                if len(indices) != len(set(indices)) or any(
                    type(index) is not int or not 0 <= index < count for index in indices
                ):
                    raise ValueError(f"{self.document_id}: invalid zero-based gold indices {indices}")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    original_ids: tuple[str, ...]
    text: str


def spans(sentences: Sequence[Sentence], width: int) -> list[Span]:
    if width not in RESOLUTIONS:
        raise ValueError(f"Unsupported span width: {width}")
    result = []
    for start in range(len(sentences) - width + 1):
        stop = start + width
        window = sentences[start:stop]
        result.append(Span(start, stop, tuple(row.original_id for row in window),
                           SEPARATOR.join(row.text for row in window)))
    return result
