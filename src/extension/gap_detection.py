"""Kiểu dữ liệu span/anchor/gap và việc tách gap giữa các anchor (Algorithm 4, dòng 1-8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

# TODO(TV1/TV2/TV3): quy ước tọa độ dưới đây (chỉ số tuyệt đối từ 0, khoảng nửa mở
# [start, end)) mới là đề xuất trong docs/plan.md. Cần cả nhóm xác nhận ở bước tích hợp.


@dataclass(frozen=True)
class Span:
    """Khoảng câu liền nhau [start, end), chỉ số tuyệt đối từ 0. Cho phép rỗng."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"Span không hợp lệ: [{self.start}, {self.end})")

    def __len__(self) -> int:
        return self.end - self.start

    def indices(self) -> range:
        return range(self.start, self.end)


@dataclass(frozen=True)
class Anchor:
    """Một cặp nhóm câu nguồn-đích do Chain chọn. Cả hai phía phải khác rỗng."""

    source: Span
    target: Span

    def __post_init__(self) -> None:
        if len(self.source) == 0 or len(self.target) == 0:
            raise ValueError("Anchor phải có ít nhất một câu ở mỗi phía")


@dataclass(frozen=True)
class Gap:
    """Vùng chưa dóng hàng: một đoạn nguồn và một đoạn đích, có thể rỗng ở một phía."""

    source: Span
    target: Span

    @property
    def is_two_sided(self) -> bool:
        """Chỉ gap có câu ở cả hai phía mới đi vào DTW."""
        return len(self.source) > 0 and len(self.target) > 0


def validate_anchors(anchors: Sequence[Anchor], num_source: int, num_target: int) -> None:
    """Kiểm tra chuỗi anchor: nằm trong văn bản, đúng thứ tự, không giao nhau ở cả hai phía."""
    prev: Anchor | None = None
    for anchor in anchors:
        if anchor.source.end > num_source or anchor.target.end > num_target:
            raise ValueError(f"Anchor vượt ngoài văn bản: {anchor}")
        if prev is not None and (
            anchor.source.start < prev.source.end or anchor.target.start < prev.target.end
        ):
            raise ValueError(f"Anchor không theo thứ tự hoặc bị giao nhau: {prev} -> {anchor}")
        prev = anchor


def find_gaps(anchors: Sequence[Anchor], num_source: int, num_target: int) -> list[Gap]:
    """Trả mọi vùng còn lại theo thứ tự: trước anchor đầu, giữa các anchor, sau anchor cuối.

    Gap rỗng ở cả hai phía bị bỏ. Gap một phía vẫn được trả (``is_two_sided`` là False);
    các câu trong đó sẽ thành câu chưa dóng hàng.

    Chuỗi rỗng không thuộc hàm này: ``extend`` xử lý riêng theo FR-006 (quyết định của
    TV04, Algorithm 4 không nêu rõ vì dùng anchor đầu và cuối).
    """
    if not anchors:
        raise ValueError("find_gaps cần ít nhất một anchor; chuỗi rỗng do extend() xử lý (FR-006)")
    validate_anchors(anchors, num_source, num_target)

    boundaries = (
        [(0, 0)]
        + [(a.source.end, a.target.end) for a in anchors]
    )
    next_starts = [(a.source.start, a.target.start) for a in anchors] + [(num_source, num_target)]

    gaps: list[Gap] = []
    for (src_from, tgt_from), (src_to, tgt_to) in zip(boundaries, next_starts):
        gap = Gap(Span(src_from, src_to), Span(tgt_from, tgt_to))
        if len(gap.source) > 0 or len(gap.target) > 0:
            gaps.append(gap)
    return gaps
