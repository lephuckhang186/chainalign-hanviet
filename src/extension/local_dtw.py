"""DTW cục bộ trong một gap (paper §3.3, công thức (2)-(3), Algorithm 4 dòng 9-25)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from .gap_detection import Gap, Span

MAX_GROUP_SIZE = 5  # k + l <= 5, giống pha Seed của paper
DEFAULT_SKIP_PENALTY = -0.5  # δ mặc định của paper; thí nghiệm chèn nội dung dùng -0.1

# Điểm ghép d^(k,l) cho (gap, nhóm nguồn, nhóm đích). Tọa độ tuyệt đối, nửa mở.
Scorer = Callable[[Gap, Span, Span], float]
# Cosine giữa embedding của một nhóm nguồn và một nhóm đích.
CosineSource = Callable[[Span, Span], float]

_TRANSITIONS = tuple(
    (k, l) for k in range(1, MAX_GROUP_SIZE) for l in range(1, MAX_GROUP_SIZE - k + 1)
)  # 10 kiểu ghép khi k + l <= 5


@dataclass(frozen=True)
class LocalAlignment:
    """Kết quả DTW trong một gap: tổng điểm tối ưu và các cặp ghép (tọa độ tuyệt đối)."""

    score: float
    matches: tuple[tuple[Span, Span], ...]


def align_gap(
    gap: Gap, scorer: Scorer, skip_penalty: float = DEFAULT_SKIP_PENALTY
) -> LocalAlignment:
    """Tìm đường dóng hàng có tổng điểm cao nhất trong gap hai phía.

    F(i,j) là điểm tốt nhất khi đã xử lý i câu nguồn và j câu đích đầu tiên của gap
    (công thức (3)). Mỗi bước cuối là ghép k:l (cộng điểm công thức (2)), bỏ một câu nguồn
    hoặc bỏ một câu đích (cộng δ). Khi hòa điểm, ưu tiên ghép (theo thứ tự k, l tăng dần)
    trước, rồi bỏ câu nguồn, rồi bỏ câu đích; mọi nghiệm tối ưu đều hợp lệ theo spec.
    """
    if not gap.is_two_sided:
        raise ValueError("align_gap chỉ nhận gap có câu ở cả hai phía")
    if not math.isfinite(skip_penalty):
        raise ValueError("skip_penalty phải là số hữu hạn")

    g, h = len(gap.source), len(gap.target)
    s0, t0 = gap.source.start, gap.target.start

    neg_inf = float("-inf")
    best = [[neg_inf] * (h + 1) for _ in range(g + 1)]
    # Bước đã chọn tại mỗi ô: (k, l) = ghép; "skip_source"/"skip_target" = bỏ câu.
    step: list[list[tuple[int, int] | str | None]] = [[None] * (h + 1) for _ in range(g + 1)]
    best[0][0] = 0.0

    for i in range(g + 1):
        for j in range(h + 1):
            if (i, j) == (0, 0):
                continue
            cell = neg_inf
            chosen: tuple[int, int] | str | None = None
            for k, l in _TRANSITIONS:
                if i - k < 0 or j - l < 0:
                    continue
                src = Span(s0 + i - k, s0 + i)
                tgt = Span(t0 + j - l, t0 + j)
                score = scorer(gap, src, tgt)
                if not math.isfinite(score):
                    raise ValueError(f"Điểm ghép không hữu hạn cho {src} - {tgt}: {score}")
                candidate = best[i - k][j - l] + score
                if candidate > cell:
                    cell, chosen = candidate, (k, l)
            if i >= 1 and best[i - 1][j] + skip_penalty > cell:
                cell, chosen = best[i - 1][j] + skip_penalty, "skip_source"
            if j >= 1 and best[i][j - 1] + skip_penalty > cell:
                cell, chosen = best[i][j - 1] + skip_penalty, "skip_target"
            best[i][j], step[i][j] = cell, chosen

    matches: list[tuple[Span, Span]] = []
    i, j = g, h
    while (i, j) != (0, 0):
        chosen = step[i][j]
        if chosen == "skip_source":
            i -= 1
        elif chosen == "skip_target":
            j -= 1
        else:
            assert isinstance(chosen, tuple)
            k, l = chosen
            matches.append((Span(s0 + i - k, s0 + i), Span(t0 + j - l, t0 + j)))
            i, j = i - k, j - l
    matches.reverse()
    return LocalAlignment(score=best[g][h], matches=tuple(matches))


def make_margin_scorer(cosine: CosineSource) -> Scorer:
    """Tạo scorer theo công thức (2) từ một nguồn cosine.

    Với mỗi (gap, k, l), dựng ma trận cosine C giữa mọi nhóm nguồn k câu và mọi nhóm đích
    l câu nằm trọn trong gap (Algorithm 4, dòng 12). Điểm ghép là
    C[i][j] - (trung bình hàng i + trung bình cột j) / 2, trên ma trận của đúng gap đó.

    TODO(TV2): ``cosine`` hiện là callable giả định. Khi TV2 chốt giao diện embedding
    (vector của span nhiều câu, nối văn bản rồi qua LaBSE theo paper), cần nối vào đây và
    xác nhận cách lấy cosine cho các span trong gap.
    """
    cache: dict[tuple[Gap, int, int], tuple[list[list[float]], list[float], list[float]]] = {}

    def margin_matrix(gap: Gap, k: int, l: int):
        key = (gap, k, l)
        if key not in cache:
            rows = len(gap.source) - k + 1
            cols = len(gap.target) - l + 1
            matrix = [
                [
                    cosine(
                        Span(gap.source.start + i, gap.source.start + i + k),
                        Span(gap.target.start + j, gap.target.start + j + l),
                    )
                    for j in range(cols)
                ]
                for i in range(rows)
            ]
            row_means = [sum(row) / cols for row in matrix]
            col_means = [sum(matrix[i][j] for i in range(rows)) / rows for j in range(cols)]
            cache[key] = (matrix, row_means, col_means)
        return cache[key]

    def scorer(gap: Gap, source: Span, target: Span) -> float:
        k, l = len(source), len(target)
        if k < 1 or l < 1 or k + l > MAX_GROUP_SIZE:
            raise ValueError(f"Kiểu ghép {k}:{l} không hợp lệ (cần k,l >= 1 và k+l <= {MAX_GROUP_SIZE})")
        inside = (
            gap.source.start <= source.start and source.end <= gap.source.end
            and gap.target.start <= target.start and target.end <= gap.target.end
        )
        if not inside:
            raise ValueError(f"Span nằm ngoài gap: {source} - {target}")
        matrix, row_means, col_means = margin_matrix(gap, k, l)
        i = source.start - gap.source.start
        j = target.start - gap.target.start
        return matrix[i][j] - 0.5 * (row_means[i] + col_means[j])

    return scorer
