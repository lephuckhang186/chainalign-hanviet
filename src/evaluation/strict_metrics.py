"""Chấm Strict (paper §4.2): cặp dự đoán đúng chỉ khi trùng chính xác một cặp gold."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from .common import MatchCounts, Scores, normalize_pairs


def strict_counts(
    gold: Iterable[Any] | Mapping[str, Any], predicted: Iterable[Any] | Mapping[str, Any]
) -> MatchCounts:
    gold_pairs = normalize_pairs(gold, "gold")
    predicted_pairs = normalize_pairs(predicted, "predicted")
    # Không có cặp trùng trong mỗi danh sách, nên giao hai tập cho số cặp khớp ở cả hai hướng.
    matched = len(set(gold_pairs) & set(predicted_pairs))
    return MatchCounts(len(gold_pairs), len(predicted_pairs), matched, matched)


def strict_scores(
    gold: Iterable[Any] | Mapping[str, Any], predicted: Iterable[Any] | Mapping[str, Any]
) -> Scores:
    return strict_counts(gold, predicted).scores()
