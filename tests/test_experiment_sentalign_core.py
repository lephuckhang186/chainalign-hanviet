import unittest
import numpy as np
from aligners.sentalign.core import search


class SentalignSearchTests(unittest.TestCase):
    def test_score_cutoff_rejects_below_and_keeps_equal_candidate(self):
        below = search(['one'], ['uno'], {(1,1): np.array([[.399]], dtype=np.float32)},
                       max_concatenations=1, score_cutoff=.4)
        equal = search(['one'], ['uno'], {(1,1): np.array([[.4]], dtype=np.float32)},
                       max_concatenations=1, score_cutoff=.4)
        self.assertEqual(below.pairs, (((0,), ()), ((), (0,))))
        self.assertAlmostEqual(below.score, .8, places=6)
        self.assertEqual(equal.pairs, (((0,), (0,)),))
        self.assertAlmostEqual(equal.score, .8, places=6)

    def test_match_and_skip_score_is_hand_calculated(self):
        # First match earns 2 * 0.9 = 1.8, then a source skip earns 0.4.
        scores = {(1,1): np.array([[.9], [.1]], dtype=np.float32),
                  (2,1): np.array([[.1]], dtype=np.float32)}
        result = search(['one', 'extra'], ['one'], scores, max_concatenations=2)
        self.assertEqual(result.pairs, (((0,), (0,)), ((1,), ())))
        self.assertAlmostEqual(result.score, 2.2, places=6)

    def test_two_to_one_reward(self):
        # 2:1 at 0.9 earns 3 * 0.9**2 = 2.43, exceeding 1:1 plus a skip.
        scores = {(1,1): np.array([[.1], [.1]], dtype=np.float32),
                  (2,1): np.array([[.9]], dtype=np.float32)}
        result = search(['one', 'two'], ['merged'], scores, max_concatenations=2)
        self.assertEqual(result.pairs, (((0,1), (0,)),))
        self.assertAlmostEqual(result.score, 2.43, places=6)
