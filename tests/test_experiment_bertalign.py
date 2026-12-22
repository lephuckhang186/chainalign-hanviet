"""Small independent checks of the two-pass Bertalign implementation."""
import unittest
import numpy as np
from aligners.bertalign.core import align


class BertalignTests(unittest.TestCase):
    def test_first_anchors_and_second_path(self):
        texts = ['a', 'b']
        vectors = {1: np.eye(2, dtype=np.float32)}
        pairs, trace = align(texts, texts, vectors, vectors, max_align=2,
                             margin=False, len_penalty=False, diagnostics=True)
        self.assertEqual(trace['indices'].tolist(), [[0, 1], [1, 0]])
        self.assertEqual(trace['anchors'], [(1, 1), (2, 2)])
        self.assertEqual(trace['second_bounds'], [(0, 2), (0, 2), (0, 2)])
        self.assertEqual(pairs, [((0,), (0,)), ((1,), (1,))])

    def test_skip_is_selected_when_rewarded(self):
        src = ['a']; tgt = ['b']; vectors = {1: np.array([[1., 0.]], dtype=np.float32)}
        pairs = align(src, tgt, vectors, vectors, max_align=2, skip=1.0,
                      margin=False, len_penalty=False)
        self.assertEqual(pairs, [((0,), ()), ((), (0,))])
