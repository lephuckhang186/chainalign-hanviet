import unittest
from paper_experiments.scoring import count, micro, macro_f1


class ScoringTests(unittest.TestCase):
    def test_split_prediction(self):
        gold = [((0, 1), (0, 1)), ((2,), (2,))]
        pred = [((0,), (0,)), ((1,), (1,))]
        self.assertEqual(count(gold, pred).metrics()["f1"], 0)
        self.assertAlmostEqual(count(gold, pred, lax=True).metrics()["f1"], 2 / 3)

    def test_null_and_empty(self):
        gold = [((0,), ()), ((1,), (1,))]
        for lax in (False, True):
            scores = count(gold, [((0,), ())], lax=lax)
            self.assertEqual(scores.predicted, 0)
            self.assertEqual(scores.metrics(), {"precision": 0, "recall": 0, "f1": 0})
        self.assertEqual(count([], []).metrics()["f1"], 0)
        self.assertEqual(micro([]).gold, 0)
        self.assertEqual(macro_f1([]), 0)

    def test_precision_excludes_matching_and_unmatched_null_predictions(self):
        gold = [((0,), (0,)), ((1,), (1,)), ((2,), ())]
        predictions = [((0,), (0,)), ((2,), ()), ((), (3,))]
        for lax in (False, True):
            scores = count(gold, predictions, lax=lax)
            self.assertEqual((scores.precision_match, scores.predicted), (1, 1))
            self.assertEqual((scores.recall_match, scores.gold), (1, 2))
            self.assertAlmostEqual(scores.metrics()["f1"], 2 / 3)

    def test_micro_and_macro_weight_documents_differently(self):
        first_gold = [((0,), (0,))]
        second_gold = [((i,), (i,)) for i in range(3)]
        first = count(first_gold, first_gold)
        second = count(second_gold, [])

        combined = micro([first, second])
        self.assertEqual((combined.precision_match, combined.predicted), (1, 1))
        self.assertEqual((combined.recall_match, combined.gold), (1, 4))
        self.assertAlmostEqual(combined.metrics()["f1"], 0.4)
        self.assertAlmostEqual(macro_f1([first, second]), 0.5)

        lax_first = count(first_gold, first_gold, lax=True)
        lax_second = count(second_gold, [], lax=True)
        self.assertEqual(micro([lax_first, lax_second]), combined)
        self.assertEqual(combined.metrics()["precision"], 1)
        self.assertEqual(combined.metrics()["recall"], 0.25)
        self.assertAlmostEqual(micro([lax_first, lax_second]).metrics()["f1"], 0.4)
        self.assertAlmostEqual(macro_f1([lax_first, lax_second]), 0.5)
