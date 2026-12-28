"""Alignment coverage: tỷ lệ câu mỗi phía nằm trong ít nhất một cặp dự đoán (FR-008)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .common import normalize_pairs


@dataclass(frozen=True)
class Coverage:
    source: float
    target: float


def coverage(
    predicted: Iterable[Any] | Mapping[str, Any], num_source: int, num_target: int
) -> Coverage:
    """Cặp null không được tính là phủ vì nó đánh dấu câu chưa dóng hàng (FR-005).

    Số câu mỗi phía do người gọi cung cấp; số câu bằng 0 cho tỷ lệ 0.
    """
    pairs = normalize_pairs(predicted, "predicted")
    covered_source = {i for source_ids, _ in pairs for i in source_ids}
    covered_target = {j for _, target_ids in pairs for j in target_ids}
    if any(i >= num_source for i in covered_source) or any(j >= num_target for j in covered_target):
        raise ValueError("Chỉ số câu vượt quá số câu của văn bản")
    return Coverage(
        source=len(covered_source) / num_source if num_source else 0.0,
        target=len(covered_target) / num_target if num_target else 0.0,
    )
