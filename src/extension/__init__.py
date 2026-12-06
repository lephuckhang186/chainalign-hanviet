"""Giai đoạn Extend của ChainAlign (TV04): dóng hàng các khoảng trống giữa anchor.

Tham chiếu paper: §3.3, công thức (2)-(3), Algorithm 4.
"""

from .gap_detection import Anchor, Gap, Span, find_gaps, validate_anchors
from .gap_extension import ExtensionResult, Pair, extend
from .local_dtw import (
    DEFAULT_SKIP_PENALTY,
    MAX_GROUP_SIZE,
    LocalAlignment,
    align_gap,
    make_margin_scorer,
)

__all__ = [
    "Anchor",
    "DEFAULT_SKIP_PENALTY",
    "ExtensionResult",
    "Gap",
    "LocalAlignment",
    "MAX_GROUP_SIZE",
    "Pair",
    "Span",
    "align_gap",
    "extend",
    "find_gaps",
    "make_margin_scorer",
    "validate_anchors",
]
