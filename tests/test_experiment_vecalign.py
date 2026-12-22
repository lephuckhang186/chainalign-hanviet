import unittest
from unittest.mock import patch
import numpy as np
from aligners.vecalign.aligner import align


class VecalignPaddingTests(unittest.TestCase):
    def test_pad_embedding_reaches_local_kernel(self):
        captured=[]
        def kernel(source, target, **kwargs):
            captured.append((source.copy(), target.copy()))
            return [((0,), (0,)), ((1,), (1,))]
        vectors={1:np.array([[1.,0.],[0.,1.]]), 2:np.array([[1.,1.]])}
        with patch('aligners.vecalign.core.align_packed', side_effect=kernel):
            align(['a','b'],['x','y'],vectors,vectors,alignment_max_size=2,
                  padding_embedding=np.array([.6,.8]))
        np.testing.assert_allclose(captured[0][0][1,0],[.6,.8])
        np.testing.assert_allclose(captured[0][1][1,0],[.6,.8])
