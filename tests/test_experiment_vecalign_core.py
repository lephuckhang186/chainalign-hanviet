import unittest
import numpy as np
from aligners.vecalign.core import dense_costs, dense_dp, traceback


class VecalignDenseTests(unittest.TestCase):
    def test_hand_cost_and_optimal_skip(self):
        left = np.eye(2, dtype='float32'); right = np.array([[1.,0.]], dtype='float32')
        costs = dense_costs(left,right,np.ones(2),np.ones(1))
        np.testing.assert_allclose(costs[:,0], [0., 2./2.000001], atol=1e-7)
        total, ptr = dense_dp(costs, .2)
        self.assertAlmostEqual(total[-1,-1], .2, places=6)
        self.assertEqual(traceback(ptr), [((0,),(0,)), ((1,),())])

    def test_zero_cost_tie_prefers_alignment(self):
        _, ptr = dense_dp(np.zeros((1,1)), 0.)
        self.assertEqual(traceback(ptr), [((0,),(0,))])

    def test_sparse_corridor_many_to_one(self):
        from aligners.vecalign.core import sparse_costs, sparse_dp, sparse_traceback
        left=np.ones((2,2,1),dtype='float32'); right=np.ones((2,1,1),dtype='float32')
        norm_left=np.ones((2,2),dtype='float32'); norm_right=np.ones((2,1),dtype='float32')
        path=[(0,0),(1,0),(1,1),(2,1)]
        types=[(1,1),(2,1)]
        features, offsets=sparse_costs(left,right,norm_left,norm_right,path,types,3)
        total,x,y,out=sparse_dp(features,offsets,types,.5,2,1)
        result=sparse_traceback(total,x,y,out,2,1)
        self.assertEqual(result,[((0,1),(0,))])
