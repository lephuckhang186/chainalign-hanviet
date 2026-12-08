"""Chấm điểm dóng hàng (TV04): Strict/Lax Precision, Recall, F1 và coverage.

Tham chiếu paper: §4.2 (trang 7) và chú thích Table 5 về cặp null.
"""

from .common import MatchCounts, Scores, normalize_pairs, pairs_from_alignment_dict
from .coverage import Coverage, coverage
from .lax_metrics import lax_counts, lax_scores
from .strict_metrics import strict_counts, strict_scores

__all__ = [
    "Coverage",
    "MatchCounts",
    "Scores",
    "coverage",
    "lax_counts",
    "lax_scores",
    "normalize_pairs",
    "pairs_from_alignment_dict",
    "strict_counts",
    "strict_scores",
]
