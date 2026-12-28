"""Compare independent Vecalign corridor cost and DP against the pinned kernel."""
import numpy as np
from vecalign.dp_core import make_sparse_costs, sparse_dp as reference_dp
from aligners.vecalign.core import sparse_costs, sparse_dp

for n,m in ((3,2),(4,4),(6,4),(4,6)):
    for seed in range(10):
        rng=np.random.default_rng(seed)
        a=rng.standard_normal((4,n,6)).astype('float32'); a/=np.linalg.norm(a,axis=2,keepdims=True)
        b=rng.standard_normal((4,m,6)).astype('float32'); b/=np.linalg.norm(b,axis=2,keepdims=True)
        na=rng.uniform(.5,1.5,(4,n)).astype('float32'); nb=rng.uniform(.5,1.5,(4,m)).astype('float32')
        path=[(0,0)]; i=j=0
        while i<n or j<m:
            if i<n: i+=1; path.append((i,j))
            if j<m: j+=1; path.append((i,j))
        types=[(1,1),(1,2),(2,1),(1,3),(2,2),(3,1)]
        ef,eo=make_sparse_costs(a,b,na,nb,path,types,5)
        af,ao=sparse_costs(a,b,na,nb,path,types,5)
        np.testing.assert_array_equal(ao,eo)
        np.testing.assert_allclose(af,ef,rtol=1e-6,atol=2e-7)
        expected=reference_dp(ef,eo,types,.5,n,m)
        actual=sparse_dp(af,ao,types,.5,n,m)
        np.testing.assert_allclose(actual[0],expected[0],rtol=1e-6,atol=2e-7)
        for x,y in zip(actual[1:],expected[1:]): np.testing.assert_array_equal(x,y)
print('40 cases passed: sparse costs, pointers, cumulative costs')
