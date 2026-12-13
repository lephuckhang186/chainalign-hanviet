"""Kiểm chứng Local Extend bằng ví dụ tính tay và đối chiếu vét cạn (spec 001).

Chạy từ thư mục gốc repo:
    $env:PYTHONPATH = (Resolve-Path -LiteralPath .\\src).Path
    python -m unittest discover -s tests -p test_local_extend.py -v
"""

import math
import random
import unittest

from extension import (
    Anchor,
    Gap,
    Span,
    align_gap,
    extend,
    find_gaps,
    make_margin_scorer,
)
from extension.local_dtw import MAX_GROUP_SIZE

DELTA = -0.5


def sp(start, end):
    return Span(start, end)


class TableScorer:
    """Điểm giả lập theo (nguồn, đích) tuyệt đối [start, end); ô không khai báo dùng ``default``."""

    def __init__(self, table=None, default=-2.0):
        self.table = {((s0, s1), (t0, t1)): v for (s0, s1, t0, t1), v in (table or {}).items()}
        self.default = default
        self.calls = []

    def __call__(self, gap, source, target):
        self.calls.append((source, target))
        return self.table.get(
            ((source.start, source.end), (target.start, target.end)), self.default
        )


def _brute_force(g, h, score):
    """Vét cạn điểm tối ưu trên gap g x h (cục bộ, tọa độ từ 0) để làm chuẩn đối chiếu."""

    def best(i, j):
        if i == g and j == h:
            return 0.0
        options = []
        if i < g:
            options.append(DELTA + best(i + 1, j))
        if j < h:
            options.append(DELTA + best(i, j + 1))
        for k in range(1, MAX_GROUP_SIZE):
            for l in range(1, MAX_GROUP_SIZE - k + 1):
                if i + k <= g and j + l <= h:
                    options.append(score(i, i + k, j, j + l) + best(i + k, j + l))
        return max(options)

    return best(0, 0)


class AlignGapTests(unittest.TestCase):
    def test_main_example_two_sentences_three_sentences(self):
        # Gap chứa H3,H4 (nguồn 2..4) và V3,V4,V5 (đích 2..5). Tính tay:
        # H3-V3 (0.8) + bỏ V4 (-0.5) + H4-V5 (0.7) = 1.0, mọi phương án khác thấp hơn.
        gap = Gap(sp(2, 4), sp(2, 5))
        scorer = TableScorer({(2, 3, 2, 3): 0.8, (3, 4, 4, 5): 0.7})
        result = align_gap(gap, scorer, DELTA)
        self.assertEqual(result.matches, ((sp(2, 3), sp(2, 3)), (sp(3, 4), sp(4, 5))))
        self.assertAlmostEqual(result.score, 1.0)

    def test_group_one_to_two(self):
        gap = Gap(sp(0, 1), sp(0, 2))
        result = align_gap(gap, TableScorer({(0, 1, 0, 2): 1.0}), DELTA)
        self.assertEqual(result.matches, ((sp(0, 1), sp(0, 2)),))

    def test_group_two_to_one(self):
        gap = Gap(sp(4, 6), sp(7, 8))
        result = align_gap(gap, TableScorer({(4, 6, 7, 8): 1.0}), DELTA)
        self.assertEqual(result.matches, ((sp(4, 6), sp(7, 8)),))

    def test_two_to_three_is_considered(self):
        gap = Gap(sp(0, 2), sp(0, 3))
        result = align_gap(gap, TableScorer({(0, 2, 0, 3): 5.0}), DELTA)
        self.assertEqual(result.matches, ((sp(0, 2), sp(0, 3)),))

    def test_three_to_three_is_never_scored(self):
        gap = Gap(sp(0, 3), sp(0, 3))
        scorer = TableScorer({(0, 3, 0, 3): 100.0}, default=-10.0)
        result = align_gap(gap, scorer, DELTA)
        self.assertTrue(all(len(s) + len(t) <= MAX_GROUP_SIZE for s, t in scorer.calls))
        self.assertEqual(result.matches, ())  # bỏ hết (-3.0) tốt hơn mọi cách ghép (-10)
        self.assertAlmostEqual(result.score, -3.0)

    def test_skip_everything_when_matches_are_worse(self):
        gap = Gap(sp(0, 2), sp(0, 2))
        result = align_gap(gap, TableScorer(default=-3.0), DELTA)
        self.assertEqual(result.matches, ())
        self.assertAlmostEqual(result.score, -2.0)

    def test_matches_use_absolute_coordinates_inside_gap(self):
        gap = Gap(sp(10, 12), sp(30, 33))
        result = align_gap(gap, TableScorer({(10, 11, 30, 31): 0.9, (11, 12, 32, 33): 0.9}), DELTA)
        for source, target in result.matches:
            self.assertTrue(10 <= source.start and source.end <= 12)
            self.assertTrue(30 <= target.start and target.end <= 33)

    def test_matches_brute_force_on_random_small_gaps(self):
        rng = random.Random(0)
        for _ in range(60):
            g, h = rng.randint(1, 4), rng.randint(1, 4)
            cache = {}

            def score(a, b, c, d):
                return cache.setdefault((a, b, c, d), round(rng.uniform(-1.0, 1.0), 3))

            scorer = lambda gap, s, t: score(s.start, s.end, t.start, t.end)
            result = align_gap(Gap(sp(0, g), sp(0, h)), scorer, DELTA)
            self.assertAlmostEqual(result.score, _brute_force(g, h, score))
            # Đường trả về hợp lệ: đúng thứ tự, không dùng lại câu, điểm khớp tổng điểm.
            last_s = last_t = 0
            total = DELTA * (g + h)
            for s, t in result.matches:
                self.assertGreaterEqual(s.start, last_s)
                self.assertGreaterEqual(t.start, last_t)
                last_s, last_t = s.end, t.end
                total += score(s.start, s.end, t.start, t.end) - DELTA * (len(s) + len(t))
            self.assertAlmostEqual(total, result.score)

    def test_rejects_one_sided_gap_and_bad_scores(self):
        with self.assertRaises(ValueError):
            align_gap(Gap(sp(0, 2), sp(3, 3)), TableScorer(), DELTA)
        with self.assertRaises(ValueError):
            align_gap(Gap(sp(0, 1), sp(0, 1)), lambda g, s, t: math.nan, DELTA)
        with self.assertRaises(ValueError):
            align_gap(Gap(sp(0, 1), sp(0, 1)), TableScorer(), math.inf)


class MarginScorerTests(unittest.TestCase):
    def test_margin_matches_hand_calculation_from_explain(self):
        # Bảng cosine 1:1 trong explain.md: hàng H3,H4; cột V3,V4,V5.
        cosines = {(2, 2): 0.80, (2, 3): 0.30, (2, 4): 0.10, (3, 2): 0.40, (3, 3): 0.20, (3, 4): 0.90}
        scorer = make_margin_scorer(lambda s, t: cosines[(s.start, t.start)])
        gap = Gap(sp(2, 4), sp(2, 5))
        # Trung bình hàng H3 = 0.4, cột V3 = 0.6 -> 0.80 - 0.5 = 0.30.
        self.assertAlmostEqual(scorer(gap, sp(2, 3), sp(2, 3)), 0.30)
        # Trung bình hàng H4 = 0.5, cột V5 = 0.5 -> 0.90 - 0.5 = 0.40.
        self.assertAlmostEqual(scorer(gap, sp(3, 4), sp(4, 5)), 0.40)

    def test_margin_uses_only_spans_fully_inside_gap(self):
        seen = []

        def cosine(s, t):
            seen.append((s, t))
            return 0.5

        scorer = make_margin_scorer(cosine)
        gap = Gap(sp(5, 7), sp(8, 11))
        scorer(gap, sp(5, 7), sp(8, 10))  # 2:2 -> ma trận 1 x 2
        self.assertEqual(len(seen), 2)
        for s, t in seen:
            self.assertTrue(5 <= s.start and s.end <= 7 and 8 <= t.start and t.end <= 11)

    def test_margin_scorer_rejects_invalid_requests(self):
        scorer = make_margin_scorer(lambda s, t: 0.5)
        gap = Gap(sp(0, 3), sp(0, 3))
        with self.assertRaises(ValueError):
            scorer(gap, sp(0, 3), sp(0, 3))  # 3:3 vượt k + l <= 5
        with self.assertRaises(ValueError):
            scorer(gap, sp(2, 4), sp(0, 1))  # ra ngoài gap


class FindGapsTests(unittest.TestCase):
    def test_leading_internal_trailing(self):
        anchors = [Anchor(sp(1, 2), sp(1, 2)), Anchor(sp(4, 5), sp(5, 6))]
        gaps = find_gaps(anchors, 7, 8)
        self.assertEqual(
            gaps,
            [
                Gap(sp(0, 1), sp(0, 1)),
                Gap(sp(2, 4), sp(2, 5)),
                Gap(sp(5, 7), sp(6, 8)),
            ],
        )
        self.assertTrue(all(gap.is_two_sided for gap in gaps))

    def test_adjacent_anchors_and_full_coverage_have_no_gaps(self):
        anchors = [Anchor(sp(0, 1), sp(0, 1)), Anchor(sp(1, 2), sp(1, 2))]
        self.assertEqual(find_gaps(anchors, 2, 2), [])

    def test_one_sided_gap_is_reported_but_not_two_sided(self):
        anchors = [Anchor(sp(0, 1), sp(0, 1)), Anchor(sp(3, 4), sp(1, 2))]
        (gap,) = find_gaps(anchors, 4, 2)
        self.assertEqual(gap, Gap(sp(1, 3), sp(1, 1)))
        self.assertFalse(gap.is_two_sided)

    def test_invalid_anchor_chains_are_rejected(self):
        with self.assertRaises(ValueError):  # giao nhau
            find_gaps([Anchor(sp(0, 2), sp(0, 2)), Anchor(sp(1, 3), sp(2, 3))], 4, 4)
        with self.assertRaises(ValueError):  # cắt nhau ở phía đích
            find_gaps([Anchor(sp(0, 1), sp(2, 3)), Anchor(sp(1, 2), sp(0, 1))], 3, 3)
        with self.assertRaises(ValueError):  # vượt văn bản
            find_gaps([Anchor(sp(0, 1), sp(0, 5))], 3, 3)
        with self.assertRaises(ValueError):  # anchor rỗng một phía
            Anchor(sp(0, 0), sp(0, 1))
        with self.assertRaises(ValueError):  # chuỗi rỗng không thuộc find_gaps
            find_gaps([], 2, 2)


class ExtendTests(unittest.TestCase):
    def assert_each_sentence_once(self, result, num_source, num_target):
        """SC-003: mỗi câu xuất hiện đúng một lần, trong một cặp hoặc trong danh sách chưa dóng hàng."""
        source_ids = [i for p in result.pairs for i in p.source.indices()] + list(result.unaligned_source)
        target_ids = [j for p in result.pairs for j in p.target.indices()] + list(result.unaligned_target)
        self.assertEqual(sorted(source_ids), list(range(num_source)))
        self.assertEqual(sorted(target_ids), list(range(num_target)))

    def test_main_example_end_to_end(self):
        # H1..H5, V1..V6; anchor H2-V2 và H5-V6; gap đầu H1-V1; gap giữa H3,H4 / V3,V4,V5.
        source = [f"H{n}" for n in range(1, 6)]
        target = [f"V{n}" for n in range(1, 7)]
        anchors = [Anchor(sp(1, 2), sp(1, 2)), Anchor(sp(4, 5), sp(5, 6))]
        scorer = TableScorer({(0, 1, 0, 1): 0.5, (2, 3, 2, 3): 0.8, (3, 4, 4, 5): 0.7})
        result = extend(source, target, anchors, scorer, DELTA)

        self.assertEqual(
            [(p.source, p.target, p.from_anchor) for p in result.pairs],
            [
                (sp(0, 1), sp(0, 1), False),
                (sp(1, 2), sp(1, 2), True),
                (sp(2, 3), sp(2, 3), False),
                (sp(3, 4), sp(4, 5), False),
                (sp(4, 5), sp(5, 6), True),
            ],
        )
        self.assertEqual(result.unaligned_source, ())
        self.assertEqual(result.unaligned_target, (3,))  # V4
        self.assert_each_sentence_once(result, 5, 6)

    def test_anchors_are_preserved_even_when_scores_disagree(self):
        anchors = [Anchor(sp(0, 1), sp(0, 1))]
        result = extend(["H1", "H2"], ["V1", "V2"], anchors, TableScorer({(1, 2, 1, 2): 1.0}), DELTA)
        self.assertEqual(result.pairs[0], result.pairs[0].__class__(sp(0, 1), sp(0, 1), True))
        self.assert_each_sentence_once(result, 2, 2)

    def test_leading_and_trailing_two_sided_gaps(self):
        scorer = TableScorer({(0, 1, 0, 1): 0.9, (2, 3, 2, 4): 0.9})
        anchors = [Anchor(sp(1, 2), sp(1, 2))]
        result = extend(["a", "b", "c"], ["x", "y", "z", "w"], anchors, scorer, DELTA)
        self.assertEqual(
            [(p.source, p.target) for p in result.pairs],
            [(sp(0, 1), sp(0, 1)), (sp(1, 2), sp(1, 2)), (sp(2, 3), sp(2, 4))],
        )
        self.assertEqual((result.unaligned_source, result.unaligned_target), ((), ()))

    def test_one_sided_gap_is_listed_as_unaligned_without_scoring(self):
        scorer = TableScorer()
        anchors = [Anchor(sp(0, 1), sp(0, 1)), Anchor(sp(3, 4), sp(1, 2))]
        result = extend(["a", "b", "c", "d"], ["x", "y"], anchors, scorer, DELTA)
        self.assertEqual(result.unaligned_source, (1, 2))
        self.assertEqual(result.unaligned_target, ())
        self.assertEqual(scorer.calls, [])
        self.assert_each_sentence_once(result, 4, 2)

    def test_empty_gap_adds_no_pairs(self):
        anchors = [Anchor(sp(0, 1), sp(0, 1)), Anchor(sp(1, 2), sp(1, 2))]
        result = extend(["a", "b"], ["x", "y"], anchors, TableScorer(), DELTA)
        self.assertEqual(len(result.pairs), 2)
        self.assertTrue(all(p.from_anchor for p in result.pairs))

    def test_all_sentences_in_gap_can_be_skipped(self):
        anchors = [Anchor(sp(0, 1), sp(0, 1)), Anchor(sp(3, 4), sp(3, 4))]
        result = extend(list("abcd"), list("wxyz"), anchors, TableScorer(default=-3.0), DELTA)
        self.assertEqual(len(result.pairs), 2)
        self.assertEqual(result.unaligned_source, (1, 2))
        self.assertEqual(result.unaligned_target, (1, 2))

    def test_empty_chain_returns_everything_unaligned_without_scoring(self):
        def must_not_be_called(gap, source, target):
            raise AssertionError("scorer không được gọi khi chuỗi anchor rỗng")

        result = extend(["H1", "H2"], ["V1"], [], must_not_be_called)
        self.assertEqual(result.pairs, ())
        self.assertEqual(result.unaligned_source, (0, 1))
        self.assertEqual(result.unaligned_target, (0,))

    def test_empty_chain_with_empty_documents(self):
        result = extend([], [], [], TableScorer())
        self.assertEqual((result.pairs, result.unaligned_source, result.unaligned_target), ((), (), ()))

    def test_to_dict_matches_group_alignment_result_shape(self):
        anchors = [Anchor(sp(0, 2), sp(0, 1))]
        result = extend(["a", "b", "c"], ["x", "y"], anchors, TableScorer(), DELTA)
        self.assertEqual(
            result.to_dict("DVSKTT_001"),
            {
                "alignments": [{"source_ids": [0, 1], "target_ids": [0]}],
                "unaligned_source_ids": [2],
                "unaligned_target_ids": [1],
                "document_id": "DVSKTT_001",
            },
        )

    def test_random_documents_keep_partition_invariant(self):
        rng = random.Random(1)
        for _ in range(40):
            n, m = rng.randint(0, 8), rng.randint(0, 8)
            anchors, si, ti = [], 0, 0
            while si < n and ti < m and rng.random() < 0.7:
                s0, t0 = rng.randint(si, n - 1), rng.randint(ti, m - 1)
                s1, t1 = rng.randint(s0 + 1, min(n, s0 + 2)), rng.randint(t0 + 1, min(m, t0 + 2))
                anchors.append(Anchor(sp(s0, s1), sp(t0, t1)))
                si, ti = s1, t1
            scorer = lambda gap, s, t: rng.uniform(-1.0, 1.0)
            result = extend(["s"] * n, ["t"] * m, anchors, scorer, DELTA)
            self.assert_each_sentence_once(result, n, m)
            kept = [p for p in result.pairs if p.from_anchor]
            self.assertEqual([(p.source, p.target) for p in kept], [(a.source, a.target) for a in anchors])


if __name__ == "__main__":
    unittest.main()
