"""Phần dùng chung cho chấm điểm: chuẩn hóa cặp, số đếm cộng được và Precision/Recall/F1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

# Một cặp dóng hàng: (các chỉ số câu nguồn, các chỉ số câu đích), tuple đã sắp xếp.
Pair = tuple[tuple[int, ...], tuple[int, ...]]

# TODO(TV1): định dạng file gold thật (và cách chia dev/test) do TV1 quyết định. Module này
# chỉ nhận danh sách cặp trong bộ nhớ; cần một hàm đọc gold khi TV1 chốt định dạng.


def pairs_from_alignment_dict(result: Mapping[str, Any]) -> list[tuple[list[int], list[int]]]:
    """Lấy các cặp từ dict dạng AlignmentResult của kế hoạch nhóm (FR-010)."""
    return [(a["source_ids"], a["target_ids"]) for a in result["alignments"]]


def _normalize_side(ids: Iterable[int], label: str) -> tuple[int, ...]:
    side = []
    for i in ids:
        if isinstance(i, bool) or not isinstance(i, int):
            raise ValueError(f"{label}: chỉ số câu phải là số nguyên, nhận {i!r}")
        if i < 0:
            raise ValueError(f"{label}: chỉ số câu không được âm, nhận {i}")
        side.append(i)
    return tuple(sorted(set(side)))  # một phía là tập câu: thứ tự và chỉ số lặp không có nghĩa


def normalize_pairs(pairs: Iterable[Any] | Mapping[str, Any], label: str = "pairs") -> list[Pair]:
    """Chuẩn hóa và kiểm tra một danh sách cặp; bỏ cặp null (một phía rỗng).

    Nhận danh sách ``(source_ids, target_ids)`` hoặc dict dạng AlignmentResult.
    Từ chối chỉ số âm hoặc không nguyên, và cặp giống hệt nhau trong cùng danh sách
    (kể cả cặp null), vì đó là dữ liệu sai chứ không phải một cách chấm khác (FR-007).
    Cặp null bị bỏ theo Table 5 của paper; đây cũng áp dụng cho cặp dự đoán (FR-005).
    """
    if isinstance(pairs, Mapping):
        pairs = pairs_from_alignment_dict(pairs)
    seen: set[Pair] = set()
    scored: list[Pair] = []
    for index, pair in enumerate(pairs):
        source_ids, target_ids = pair
        normalized: Pair = (
            _normalize_side(source_ids, f"{label}[{index}] nguồn"),
            _normalize_side(target_ids, f"{label}[{index}] đích"),
        )
        if normalized in seen:
            raise ValueError(f"{label}[{index}]: cặp trùng hệt một cặp trước đó: {normalized}")
        seen.add(normalized)
        if normalized[0] and normalized[1]:
            scored.append(normalized)
    return scored


@dataclass(frozen=True)
class Scores:
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class MatchCounts:
    """Số đếm đi kèm mọi kết quả chấm; cộng được để gộp nhiều tài liệu (micro).

    - ``gold_scored``: số cặp gold được chấm (đã bỏ cặp null).
    - ``predicted_scored``: số cặp dự đoán được chấm (đã bỏ cặp null).
    - ``predicted_correct``: số cặp dự đoán đúng, tử số của Precision.
    - ``gold_found``: số cặp gold được tìm thấy, tử số của Recall.
    """

    gold_scored: int
    predicted_scored: int
    predicted_correct: int
    gold_found: int

    def __add__(self, other: MatchCounts) -> MatchCounts:
        if not isinstance(other, MatchCounts):
            return NotImplemented
        return MatchCounts(
            self.gold_scored + other.gold_scored,
            self.predicted_scored + other.predicted_scored,
            self.predicted_correct + other.predicted_correct,
            self.gold_found + other.gold_found,
        )

    def scores(self) -> Scores:
        """Mẫu số bằng 0 cho điểm 0; số đếm vẫn có để phân biệt với điểm thấp thật (FR-006)."""
        precision = self.predicted_correct / self.predicted_scored if self.predicted_scored else 0.0
        recall = self.gold_found / self.gold_scored if self.gold_scored else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return Scores(precision, recall, f1)
