"""Compare independent Vecalign pipeline to the pinned reference on small data."""
import numpy as np
from vecalign.dp_utils import vecalign, make_alignment_types
from aligners.vecalign.core import align_packed

for n,m in ((6,6),(6,4),(4,6),(8,4)):
    for limit in (300,3):
        for seed in range(3):
            rng=np.random.default_rng(seed)
            a=rng.standard_normal((4,n,6)).astype('float32')
            b=rng.standard_normal((4,m,6)).astype('float32')
            np.random.seed(42)
            reference=vecalign(a.copy(),b.copy(),make_alignment_types(4),.2,7,limit,20000,100)
            pairs,trace=align_packed(a,b,max_size_full_dp=limit,diagnostics=True)
            assert len(trace)==len(reference)
            for depth,layer in enumerate(trace):
                expected=reference[depth]
                np.testing.assert_allclose(layer['n0'],expected['n0'],rtol=1e-6,atol=1e-7)
                np.testing.assert_allclose(layer['n1'],expected['n1'],rtol=1e-6,atol=1e-7)
                np.testing.assert_allclose(layer['del_penalty'],expected['del_penalty'],rtol=2e-6,atol=2e-7)
            expected=[(tuple(x),tuple(y)) for x,y in reference[0]['final_alignments']]
            assert pairs==expected,(n,m,limit,seed,pairs,expected)
print('24 cases passed: norm, deletion penalty, full/coarse paths')
