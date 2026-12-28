"""Compare local SentAlign search against pinned upstream Python kernel."""
import numpy as np
from sentalign.pathfinding._dp_python import DPKernelPython
from sentalign.pathfinding.sentalign_dp import trace_back
from aligners.sentalign.core import search

for n, m in ((2, 1), (4, 4), (6, 4), (4, 6)):
    for seed in range(10):
        rng = np.random.default_rng(seed)
        K = 4
        sims = {(a, b): rng.uniform(-.2, 1., (n-a+1, m-b+1)).astype('float32')
                for a in range(1, min(n,K)+1) for b in range(1, min(m,K)+1)}
        band = np.full((K,K,n+1,m+1), np.nan, dtype='float32')
        for (a,b), mat in sims.items(): band[a-1,b-1,a:,b:] = mat
        sw = np.zeros((K,n+1), dtype='int32'); tw = np.zeros((K,m+1), dtype='int32')
        for a in range(1,min(n,K)+1): sw[a-1,a:] = a
        for b in range(1,min(m,K)+1): tw[b-1,b:] = b
        kernel = DPKernelPython(n+1,m+1,K,.4,1,110,80,.01,2,True)
        kernel.run_band(0,n+1,band,sw,tw)
        local = search(['s']*n,['t']*m,sims,max_concatenations=K)
        np.testing.assert_array_equal(local.backpointers,kernel.bp_array)
        np.testing.assert_allclose(local.score,kernel.final_score(),rtol=1e-6,atol=1e-7)
        reference = []
        for kind,i,a,j,b in trace_back(kernel.bp_array,K):
            reference.append((tuple(range(i,i+a)),tuple(range(j,j+b))))
        assert local.pairs == tuple(reference), (n,m,seed,local.pairs,reference)
print('40 cases passed: scores, pointers, skip/link paths')
