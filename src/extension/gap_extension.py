"""Hợp nhất anchor và các cặp bổ sung từ Local DTW thành kết quả dóng hàng (Algorithm 4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .gap_detection import Anchor, Span, find_gaps, validate_anchors
from .local_dtw import DEFAULT_SKIP_PENALTY, Scorer, align_gap

# TODO(TV3): định dạng đầu ra của Chain (CandidateAnchor/Chain[]) chưa chốt; cần hàm đổi
# sang ``Anchor`` ở bước tích hợp. Multi-chain (paper §4.6: Extend chạy riêng từng chain,
# bỏ cặp xung đột với chain khác) nằm ngoài spec 001 và chưa được hỗ trợ.


@dataclass(frozen=True)
class Pair:
    """Một cặp dóng hàng. ``from_anchor`` phân biệt anchor của Chain với cặp do Extend thêm."""

    source: Span
    target: Span
    from_anchor: bool


@dataclass(frozen=True)
class ExtensionResult:
    """Các cặp theo thứ tự nguồn và chỉ số câu chưa dóng hàng của mỗi phía."""

    pairs: tuple[Pair, ...]
    unaligned_source: tuple[int, ...]
    unaligned_target: tuple[int, ...]

    def to_dict(self, document_id: str | None = None) -> dict[str, Any]:
        """Dạng AlignmentResult trong docs/plan.md (source_ids, target_ids, unaligned_*_ids).

        TODO(TV1/TV2/TV3): xác nhận định dạng trao đổi này (và nơi đặt document_id) ở bước
        tích hợp; evaluation sẽ đọc trực tiếp định dạng này.
        """
        result: dict[str, Any] = {
            "alignments": [
                {
                    "source_ids": list(pair.source.indices()),
                    "target_ids": list(pair.target.indices()),
                }
                for pair in self.pairs
            ],
            "unaligned_source_ids": list(self.unaligned_source),
            "unaligned_target_ids": list(self.unaligned_target),
        }
        if document_id is not None:
            result["document_id"] = document_id
        return result


def extend(
    source_sentences: Sequence[str],
    target_sentences: Sequence[str],
    anchors: Sequence[Anchor],
    scorer: Scorer,
    skip_penalty: float = DEFAULT_SKIP_PENALTY,
) -> ExtensionResult:
    """Giữ nguyên anchor, dóng hàng bổ sung trong các gap hai phía, liệt kê câu còn lại.

    Chỉ độ dài hai danh sách được dùng; nội dung câu do ``scorer`` quyết định.
    Chuỗi anchor rỗng: trả 0 cặp và mọi câu là chưa dóng hàng, không gọi scorer (FR-006).
    """
    num_source, num_target = len(source_sentences), len(target_sentences)
    validate_anchors(anchors, num_source, num_target)

    pairs = [Pair(a.source, a.target, from_anchor=True) for a in anchors]
    if anchors:
        for gap in find_gaps(anchors, num_source, num_target):
            if not gap.is_two_sided:
                continue
            for source, target in align_gap(gap, scorer, skip_penalty).matches:
                pairs.append(Pair(source, target, from_anchor=False))
    pairs.sort(key=lambda p: (p.source.start, p.target.start))

    used_source = {i for p in pairs for i in p.source.indices()}
    used_target = {j for p in pairs for j in p.target.indices()}
    return ExtensionResult(
        pairs=tuple(pairs),
        unaligned_source=tuple(i for i in range(num_source) if i not in used_source),
        unaligned_target=tuple(j for j in range(num_target) if j not in used_target),
    )
