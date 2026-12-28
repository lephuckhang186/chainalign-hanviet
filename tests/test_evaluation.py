"""Kiểm chứng chấm điểm Strict/Lax và coverage bằng ví dụ tính tay (spec 002).

Chạy từ thư mục gốc repo:
    $env:PYTHONPATH = (Resolve-Path -LiteralPath .\\src).Path
    python -m unittest discover -s tests -p test_evaluation.py -v
"""

import random
import time
import unittest

from evaluation import (
    MatchCounts,
    coverage,
    lax_counts,
    lax_scores,
    normalize_pairs,
    strict_counts,
    strict_scores,
)
from extension import Anchor, Span, extend

# Ví dụ bốn cặp (tính tay trong quickstart): chỉ số tuyệt đối từ 0.
GOLD_4 = [([0], [0]), ([1], [1]), ([2, 3], [2]), ([4], [3, 4])]
PRED_4 = [([0], [0]), ([1], [2]), ([2], [2]), ([4], [3, 4])]


def assert_scores(test, scores, precision, recall, f1):
    test.assertAlmostEqual(scores.precision, precision)
    test.assertAlmostEqual(scores.recall, recall)
    test.assertAlmostEqual(scores.f1, f1)


def naive_lax(gold, predicted):
    """Chuẩn đối chiếu vét cạn: so từng cặp dự đoán với từng cặp gold."""
    g, p = normalize_pairs(gold), normalize_pairs(predicted)

    def overlap(a, b):
        return bool(set(a[0]) & set(b[0])) and bool(set(a[1]) & set(b[1]))

    return (
        sum(any(overlap(x, y) for y in g) for x in p),
        sum(any(overlap(y, x) for x in p) for y in g),
    )


class StrictTests(unittest.TestCase):
    def test_identical_pairs_score_one(self):
        assert_scores(self, strict_scores(GOLD_4, GOLD_4), 1, 1, 1)

    def test_two_to_two_split_into_two_one_to_one_is_all_wrong(self):
        gold = [([0, 1], [0, 1])]
        predicted = [([0], [0]), ([1], [1])]
        assert_scores(self, strict_scores(gold, predicted), 0, 0, 0)

    def test_four_pair_example(self):
        counts = strict_counts(GOLD_4, PRED_4)
        self.assertEqual(counts, MatchCounts(4, 4, 2, 2))
        assert_scores(self, counts.scores(), 0.5, 0.5, 0.5)

    def test_order_inside_a_pair_does_not_matter(self):
        assert_scores(self, strict_scores([([1, 0], [3, 2])], [([0, 1], [2, 3])]), 1, 1, 1)

    def test_empty_prediction_scores_zero_with_counts(self):
        counts = strict_counts(GOLD_4, [])
        self.assertEqual(counts, MatchCounts(4, 0, 0, 0))
        assert_scores(self, counts.scores(), 0, 0, 0)

    def test_empty_gold_and_prediction(self):
        counts = strict_counts([], [])
        self.assertEqual(counts, MatchCounts(0, 0, 0, 0))
        assert_scores(self, counts.scores(), 0, 0, 0)

    def test_precision_and_recall_can_differ(self):
        # 1 cặp đúng trong 2 cặp dự đoán; gold có 4 cặp.
        counts = strict_counts(GOLD_4, [([0], [0]), ([9], [9])])
        assert_scores(self, counts.scores(), 0.5, 0.25, 1 / 3)


class LaxTests(unittest.TestCase):
    def test_two_to_two_split_into_two_one_to_one_is_all_right(self):
        gold = [([0, 1], [0, 1])]
        predicted = [([0], [0]), ([1], [1])]
        counts = lax_counts(gold, predicted)
        self.assertEqual(counts, MatchCounts(1, 2, 2, 1))
        assert_scores(self, counts.scores(), 1, 1, 1)

    def test_four_pair_example(self):
        counts = lax_counts(GOLD_4, PRED_4)
        self.assertEqual(counts, MatchCounts(4, 4, 3, 3))
        assert_scores(self, counts.scores(), 0.75, 0.75, 0.75)

    def test_overlap_on_one_side_only_is_wrong(self):
        assert_scores(self, lax_scores([([0], [0])], [([0], [5])]), 0, 0, 0)

    def test_overlap_must_be_with_the_same_gold_pair(self):
        # Nguồn giao gold thứ nhất, đích giao gold thứ hai: không phải cùng một cặp.
        gold = [([0], [0]), ([1], [1])]
        assert_scores(self, lax_scores(gold, [([0], [1])]), 0, 0, 0)

    def test_one_prediction_overlapping_two_gold_pairs_counts_once(self):
        gold = [([0], [0]), ([1], [1])]
        counts = lax_counts(gold, [([0, 1], [0, 1])])
        self.assertEqual(counts, MatchCounts(2, 1, 1, 2))
        assert_scores(self, counts.scores(), 1, 1, 1)

    def test_matches_exhaustive_reference_on_random_inputs(self):
        rng = random.Random(0)

        def random_pairs(n_pairs, size):
            pairs, seen = [], set()
            while len(pairs) < n_pairs:
                src = tuple(sorted(rng.sample(range(size), rng.randint(1, 3))))
                tgt = tuple(sorted(rng.sample(range(size), rng.randint(1, 3))))
                if (src, tgt) not in seen:
                    seen.add((src, tgt))
                    pairs.append((list(src), list(tgt)))
            return pairs

        for _ in range(200):
            gold, predicted = random_pairs(rng.randint(0, 8), 10), random_pairs(rng.randint(0, 8), 10)
            counts = lax_counts(gold, predicted)
            expected_pred, expected_gold = naive_lax(gold, predicted)
            self.assertEqual((counts.predicted_correct, counts.gold_found), (expected_pred, expected_gold))

    def test_large_document_is_scored_quickly(self):
        gold = [([i], [i]) for i in range(15000)]
        predicted = [([i], [i + (i % 7 == 0)]) for i in range(15000)]
        start = time.perf_counter()
        counts = lax_counts(gold, predicted)
        self.assertLess(time.perf_counter() - start, 5.0)
        self.assertEqual(counts.gold_scored, 15000)
        self.assertEqual(counts.predicted_correct, 15000 - 2143)  # i % 7 == 0 -> 2143 cặp lệch đích


class NullPairsTests(unittest.TestCase):
    def test_null_gold_pair_is_not_in_denominators(self):
        with_null = GOLD_4 + [([5], [])]
        self.assertEqual(strict_counts(with_null, PRED_4), strict_counts(GOLD_4, PRED_4))
        self.assertEqual(lax_counts(with_null, PRED_4), lax_counts(GOLD_4, PRED_4))

    def test_null_predicted_pair_is_ignored(self):
        with_null = PRED_4 + [([], [7])]
        self.assertEqual(strict_counts(GOLD_4, with_null), strict_counts(GOLD_4, PRED_4))
        self.assertEqual(lax_counts(GOLD_4, with_null), lax_counts(GOLD_4, PRED_4))


class InputValidationTests(unittest.TestCase):
    def test_rejects_negative_and_non_integer_ids(self):
        for bad in ([([-1], [0])], [([0.5], [0])], [(["0"], [0])], [([True], [0])]):
            with self.assertRaises(ValueError, msg=str(bad)):
                strict_scores(GOLD_4, bad)

    def test_rejects_duplicate_pairs_in_either_list(self):
        with self.assertRaises(ValueError):
            strict_scores(GOLD_4, [([0], [0]), ([0], [0])])
        with self.assertRaises(ValueError):
            lax_scores([([1], [1]), ([1], [1])], PRED_4)
        with self.assertRaises(ValueError):  # trùng sau khi sắp xếp lại chỉ số
            strict_scores(GOLD_4, [([0, 1], [0]), ([1, 0], [0])])

    def test_accepts_alignment_result_dict(self):
        result = {
            "alignments": [{"source_ids": [0], "target_ids": [0]}],
            "unaligned_source_ids": [],
            "unaligned_target_ids": [],
        }
        assert_scores(self, strict_scores({"alignments": [{"source_ids": [0], "target_ids": [0]}]}, result), 1, 1, 1)


class CoverageTests(unittest.TestCase):
    def test_hand_example(self):
        # 5 câu nguồn, 6 câu đích; phủ 4 nguồn (0,1,2,4) và 5 đích (0,1,2,4,5).
        predicted = [([0], [0]), ([1], [1]), ([2], [2, 4]), ([4], [5])]
        result = coverage(predicted, 5, 6)
        self.assertAlmostEqual(result.source, 0.8)
        self.assertAlmostEqual(result.target, 5 / 6)

    def test_null_pairs_do_not_count_as_covered(self):
        result = coverage([([0], [0]), ([1], [])], 2, 1)
        self.assertAlmostEqual(result.source, 0.5)
        self.assertAlmostEqual(result.target, 1.0)

    def test_empty_documents_and_out_of_range(self):
        result = coverage([], 0, 0)
        self.assertEqual((result.source, result.target), (0.0, 0.0))
        with self.assertRaises(ValueError):
            coverage([([5], [0])], 3, 3)


class AggregationTests(unittest.TestCase):
    def test_micro_aggregation_sums_counts_not_scores(self):
        doc_a = strict_counts([([0], [0])], [([0], [0])])  # 1/1
        doc_b = strict_counts([([i], [i]) for i in range(9)], [([0], [1])] + [([i], [i]) for i in range(1, 5)])
        total = doc_a + doc_b
        self.assertEqual(total, MatchCounts(10, 6, 5, 5))
        assert_scores(self, total.scores(), 5 / 6, 0.5, 2 * (5 / 6) * 0.5 / (5 / 6 + 0.5))
        # Trung bình hai điểm sẽ cho Recall (1 + 4/9) / 2, khác điểm gộp.
        self.assertNotAlmostEqual(total.scores().recall, (1 + 4 / 9) / 2)


class ExtendIntegrationTests(unittest.TestCase):
    def test_extension_output_can_be_scored_directly(self):
        # Ví dụ chính của spec 001: Extend cho (0|0),(1|1),(2|2),(3|4),(4|5), V4 chưa dóng hàng.
        class Scores:
            table = {(0, 1, 0, 1): 0.5, (2, 3, 2, 3): 0.8, (3, 4, 4, 5): 0.7}

            def __call__(self, gap, source, target):
                return self.table.get((source.start, source.end, target.start, target.end), -2.0)

        anchors = [Anchor(Span(1, 2), Span(1, 2)), Anchor(Span(4, 5), Span(5, 6))]
        result = extend(list("12345"), list("123456"), anchors, Scores())
        predicted = result.to_dict("DOC")

        gold = [([0], [0]), ([1], [1]), ([2], [2]), ([3], [3, 4]), ([4], [5])]  # H4 ghép V4,V5
        assert_scores(self, strict_scores(gold, predicted), 0.8, 0.8, 0.8)  # H4-V5 không khớp chính xác
        assert_scores(self, lax_scores(gold, predicted), 1, 1, 1)  # nhưng giao ở cả hai phía
        cov = coverage(predicted, 5, 6)
        self.assertAlmostEqual(cov.source, 1.0)
        self.assertAlmostEqual(cov.target, 5 / 6)  # V4 chưa dóng hàng


if __name__ == "__main__":
    unittest.main()
