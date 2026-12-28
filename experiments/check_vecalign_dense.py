"""Compare local dense Vecalign stages with the pinned compiled reference."""
import numpy as np
from vecalign.dp_core import make_dense_costs, dense_dp as reference_dp
from aligners.vecalign.core import dense_costs, dense_dp

for n,m in ((2,1), (4,4), (6,4), (4,6)):
    for seed in range(10):
        rng=np.random.default_rng(seed)
        a=rng.standard_normal((1,n,6)).astype('float32'); a/=np.linalg.norm(a,axis=2,keepdims=True)
        b=rng.standard_normal((1,m,6)).astype('float32'); b/=np.linalg.norm(b,axis=2,keepdims=True)
        na=rng.uniform(.5,1.5,(1,n)).astype('float32'); nb=rng.uniform(.5,1.5,(1,m)).astype('float32')
        expected=make_dense_costs(a,b,na,nb); actual=dense_costs(a[0],b[0],na[0],nb[0])
        np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-7)
        actual_sum,actual_ptr=dense_dp(actual,.5); expected_sum,expected_ptr=reference_dp(expected,.5)
        np.testing.assert_allclose(actual_sum,expected_sum,rtol=1e-6,atol=1e-7)
        np.testing.assert_array_equal(actual_ptr,expected_ptr)
print('40 cases passed: normalized costs and dense DP pointers')
