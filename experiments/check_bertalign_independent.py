import sys, types, importlib.util
sys.modules['torch'] = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
import numpy as np
spec = importlib.util.spec_from_file_location("reference", sys.argv[1])
ref = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ref
spec.loader.exec_module(ref)
from aligners.bertalign import core as ours

def pack(texts, embs, max_align):
    vectors = np.zeros((max_align-1, len(texts), embs[1].shape[1]), dtype=np.float32)
    lengths = np.zeros(vectors.shape[:2], dtype=np.int64)
    for size, block in embs.items():
        vectors[size-1, size-1:] = block
        lengths[size-1, size-1:] = [len(' '.join(texts[x:x+size]).encode()) for x in range(len(texts)-size+1)]
    return vectors, lengths

def compare(n,m,seed,skip=-.1):
    rng = np.random.default_rng(seed)
    src=['left %s'%x for x in range(n)]; tgt=['right %s'%x for x in range(m)]
    def vectors(length):
        out={}
        for k in range(1, min(4,length)+1):
            x=rng.standard_normal((length-k+1,6)).astype('float32')
            out[k]=x/np.linalg.norm(x,axis=1,keepdims=True)
        return out
    a,b=vectors(n),vectors(m)
    actual,tr=ours.align(src,tgt,a,b,diagnostics=True,skip=skip)
    av,al=pack(src,a,5); bv,bl=pack(tgt,b,5)
    dist,idx=ref.find_top_k_sents(av[0],bv[0],k=min(3,m))
    np.testing.assert_allclose(tr['distances'],dist,rtol=1e-6,atol=1e-7)
    np.testing.assert_array_equal(tr['indices'],idx)
    w,p=ref.find_first_search_path(n,m); ty=ref.get_alignment_types(2)
    ptr=ref.first_pass_align(n,m,w,p,ty,dist,idx)
    for row,(lo,hi) in enumerate(tr['first_bounds']):
        np.testing.assert_array_equal(tr['first_pointers'][row,:hi-lo+1],ptr[row,:hi-lo+1])
    anch=ref.first_back_track(n,m,ptr,p,ty)
    assert tr['anchors']==anch,(tr['anchors'],anch)
    w,p2=ref.find_second_search_path(anch.copy(),5,n,m)
    assert tr['second_bounds']==p2.tolist() or tr['second_bounds']==[tuple(x) for x in p2.tolist()]
    ty2=ref.get_alignment_types(5)
    pt2=ref.second_pass_align(av,bv,al,bl,w,p2,ty2,al[0].sum()/bl[0].sum(),skip,margin=True,len_penalty=True)
    for row,(lo,hi) in enumerate(tr['second_bounds']):
        np.testing.assert_array_equal(tr['second_pointers'][row,:hi-lo+1],pt2[row,:hi-lo+1])
    expected=[(tuple(x),tuple(y)) for x,y in ref.second_back_track(n,m,pt2,p2,ty2)]
    assert actual==expected,(actual,expected)
    return actual

for n,m in [(6,6),(6,4),(4,6),(8,4)]:
    for seed in range(5):
        print(n,m,seed,compare(n,m,seed),flush=True)
print('20 cases passed')
