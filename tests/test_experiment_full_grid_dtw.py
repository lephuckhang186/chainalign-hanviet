import unittest

from aligners.full_grid_dtw.aligner import full_grid_dtw


class FullGridTests(unittest.TestCase):
    def test_match_and_skip_path(self):
        def score(i, j, k, l):
            return 1.0 if (i, j, k, l) in {(0, 0, 1, 1), (2, 1, 1, 1)} else -10.0
        result = full_grid_dtw(3, 2, score, skip_cost=-0.5)
        self.assertEqual(result.score, 1.5)
        self.assertEqual(result.steps, ((0, 0, 1, 1), (1, 1, 1, 0), (2, 1, 1, 1)))

    def test_empty_and_many_to_one(self):
        self.assertEqual(full_grid_dtw(0, 0, lambda *args: 0).steps, ())
        result = full_grid_dtw(2, 1, lambda i, j, k, l: 2.0 if (k, l) == (2, 1) else 0.0)
        self.assertEqual(result.steps, ((0, 0, 2, 1),))
        self.assertEqual(result.score, 2.0)

    def test_exhaustive_small_paths_and_tie_break(self):
        moves = [(1, 1), (1, 2), (2, 1), (1, 0), (0, 1)]

        def paths(i, j):
            if (i, j) == (3, 2):
                yield ()
            for k, l in moves:
                if i + k <= 3 and j + l <= 2:
                    for tail in paths(i + k, j + l):
                        yield ((i, j, k, l), *tail)

        def match(i, j, k, l):
            return {(0, 0, 2, 1): 3, (2, 1, 1, 1): 2}.get((i, j, k, l), -1)

        def score(path):
            return sum(match(i, j, k, l) if k and l else -0.5 for i, j, k, l in path)

        result = full_grid_dtw(3, 2, match, max_total=3, skip_cost=-0.5)
        self.assertEqual(result.score, max(map(score, paths(0, 0))))
        self.assertEqual(result.steps, ((0, 0, 2, 1), (2, 1, 1, 1)))
        tied = full_grid_dtw(2, 1, lambda *_: 0.0, max_total=3, skip_cost=0.0)
        self.assertEqual(tied.steps, ((0, 0, 1, 0), (1, 0, 1, 1)))


class WeightTests(unittest.TestCase):
    def test_weight_matches_hand_calculation(self):
        import numpy as np
        from aligners.full_grid_dtw.aligner import span_weight
        f = span_weight(['aaaa'], ['bb'], {1: np.array([[1., 0.]])}, {1: np.array([[0.6, 0.8]])})
        self.assertAlmostEqual(f(0, 0, 1, 1), 0.36)
