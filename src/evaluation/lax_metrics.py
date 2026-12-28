"""Chấm Lax (paper §4.2): cặp dự đoán đúng khi giao một cặp gold ở cả hai phía."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

from .common import MatchCounts, Pair, Scores, normalize_pairs


def _count_overlapping(queries: Sequence[Pair], references: Sequence[Pair]) -> int:
    """Đếm các cặp trong ``queries`` giao với CÙNG MỘT cặp trong ``references`` ở cả hai phía.

    Lập chỉ mục từ chỉ số câu sang các cặp tham chiếu chứa nó, nên không phải so từng cặp
    với từng cặp (xem research.md R4).
    """
    by_source: dict[int, list[int]] = defaultdict(list)
    by_target: dict[int, list[int]] = defaultdict(list)
    for ref_index, (source_ids, target_ids) in enumerate(references):
        for i in source_ids:
            by_source[i].append(ref_index)
        for j in target_ids:
            by_target[j].append(ref_index)

    count = 0
    for source_ids, target_ids in queries:
        source_hits = {r for i in source_ids for r in by_source.get(i, ())}
        if not source_hits:
            continue
        target_hits = {r for j in target_ids for r in by_target.get(j, ())}
        if source_hits & target_hits:
            count += 1
    return count


def lax_counts(
    gold: Iterable[Any] | Mapping[str, Any], predicted: Iterable[Any] | Mapping[str, Any]
) -> MatchCounts:
    """Precision đếm cặp dự đoán giao với gold; Recall đếm cặp gold bị cặp dự đoán giao."""
    gold_pairs = normalize_pairs(gold, "gold")
    predicted_pairs = normalize_pairs(predicted, "predicted")
    return MatchCounts(
        gold_scored=len(gold_pairs),
        predicted_scored=len(predicted_pairs),
        predicted_correct=_count_overlapping(predicted_pairs, gold_pairs),
        gold_found=_count_overlapping(gold_pairs, predicted_pairs),
    )


def lax_scores(
    gold: Iterable[Any] | Mapping[str, Any], predicted: Iterable[Any] | Mapping[str, Any]
) -> Scores:
    return lax_counts(gold, predicted).scores()
