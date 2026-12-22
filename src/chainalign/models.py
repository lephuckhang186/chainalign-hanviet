"""Typed data structures shared by ChainAlign pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Sentence:
    text: str
    position: int
    sentence_id: str | None = None
    segment_id: str | None = None
    raw_locator: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("sentence text must be a non-empty string")
        if isinstance(self.position, bool) or not isinstance(self.position, int) or self.position < 0:
            raise ValueError("sentence position must be a non-negative integer")


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.start, bool)
            or isinstance(self.end, bool)
            or not isinstance(self.start, int)
            or not isinstance(self.end, int)
            or self.start < 0
            or self.end <= self.start
        ):
            raise ValueError("span must satisfy 0 <= start < end")

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True, order=True)
class Resolution:
    source_length: int
    target_length: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.source_length, bool)
            or isinstance(self.target_length, bool)
            or not isinstance(self.source_length, int)
            or not isinstance(self.target_length, int)
            or min(self.source_length, self.target_length) < 1
        ):
            raise ValueError("resolution lengths must be positive integers")


@dataclass(frozen=True)
class Edge:
    source: Span
    target: Span
    cosine: float
    weight: float

    def __post_init__(self) -> None:
        if self.source.length < 1 or self.target.length < 1:
            raise ValueError("edge spans must be non-empty")
        if not all(map(_is_finite, (self.cosine, self.weight))):
            raise ValueError("edge scores must be finite")

    @property
    def stable_key(self) -> tuple[int, int, int, int]:
        return (self.source.start, self.target.start, self.source.end, self.target.end)


@dataclass(frozen=True)
class Chain:
    anchors: tuple[Edge, ...]
    score: float

    def __post_init__(self) -> None:
        if not _is_finite(self.score):
            raise ValueError("chain score must be finite")


@dataclass(frozen=True)
class Gap:
    source: Span | None
    target: Span | None


@dataclass(frozen=True)
class AlignmentPair:
    source: Span
    target: Span
    origin: Literal["anchor", "extend"]
    chain_id: int = 0


@dataclass(frozen=True)
class AlignmentResult:
    source_sentences: tuple[Sentence, ...]
    target_sentences: tuple[Sentence, ...]
    pairs: tuple[AlignmentPair, ...]
    unaligned_source: tuple[int, ...]
    unaligned_target: tuple[int, ...]


def _is_finite(value: float) -> bool:
    return isinstance(value, (int, float)) and value == value and abs(value) != float("inf")
