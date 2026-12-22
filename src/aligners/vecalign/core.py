"""Inspectable full-grid primitives for the Vecalign baseline."""
import numpy as np


def dense_costs(left, right, left_norm, right_norm, left_size=1, right_size=1):
    """Vecalign normalized span costs; vectors are expected L2 normalized."""
    dot = np.asarray(left, dtype=np.float32) @ np.asarray(right, dtype=np.float32).T
    denom = 1e-6 + np.asarray(left_norm)[:, None] + np.asarray(right_norm)[None, :]
    return np.asarray((2.0 * left_size * right_size) * (1.0 - dot) / denom, dtype=np.float32)


def dense_dp(costs, deletion):
    """Minimize 1:1 costs and deletions. Ties prefer match, target, source."""
    costs = np.asarray(costs, dtype=np.float32)
    n, m = costs.shape
    total = np.empty((n+1, m+1), dtype=np.float64)
    pointer = np.empty((n+1, m+1), dtype=np.int32)
    total[0, :] = np.arange(m+1) * deletion
    total[:, 0] = np.arange(n+1) * deletion
    pointer[0, :] = 1; pointer[:, 0] = 2; pointer[0,0] = 4
    for j in range(1,m+1):
        for i in range(1,n+1):
            best, code = total[i-1,j-1]+float(costs[i-1,j-1]), 0
            for candidate, alternate in ((total[i,j-1]+deletion,1), (total[i-1,j]+deletion,2)):
                if candidate < best:
                    best, code = candidate, alternate
            total[i,j], pointer[i,j] = best, code
    return total, pointer


def traceback(pointer):
    i,j = np.array(pointer.shape)-1
    path = []
    while i or j:
        code = pointer[i,j]
        if code == 0:
            path.append(((i-1,), (j-1,))); i-=1; j-=1
        elif code == 1:
            path.append(((), (j-1,))); j-=1
        elif code == 2:
            path.append(((i-1,), ())); i-=1
        else:
            raise ValueError(f'invalid traceback pointer {code}')
    return list(reversed(path))


def sparse_costs(left, right, left_norm, right_norm, path, alignment_types, half_width):
    """Build span costs in a diagonal corridor around a coarse path."""
    n, m = left.shape[1], right.shape[1]
    width = 2 * half_width
    features = np.full((len(alignment_types), len(path), width), np.inf, dtype=np.float32)
    offsets = np.empty(len(path), dtype=np.int32)
    for x, y in path:
        diagonal = x + y
        offsets[diagonal] = y - half_width
        for slot in range(width):
            yi = y - half_width + slot
            xi = diagonal - yi
            if not (0 <= xi < n and 0 <= yi < m):
                continue
            for index, (a, b) in enumerate(alignment_types):
                dot = np.dot(left[a-1,xi], right[b-1,yi])
                norm = 1e-6 + left_norm[a-1,xi] + right_norm[b-1,yi]
                features[index,diagonal,slot] = 2*a*b*(1-dot)/norm
    return features, offsets


def sparse_dp(features, offsets, alignment_types, deletion, n, m):
    """Minimize span cost and deletions in Vecalign's diagonal corridor."""
    diagonals, width = features.shape[1:]
    out_offsets = np.concatenate((np.array([offsets[0], offsets[0]], dtype=np.int32), offsets+1))
    shape = (diagonals+2, width)
    totals = np.full(shape, np.inf, dtype=np.float64)
    xs = np.full(shape, -42, dtype=np.int32); ys = xs.copy()
    moves = list(alignment_types) + [(0,1),(1,0)]
    for diagonal in range(shape[0]):
        for slot in range(width):
            y = int(out_offsets[diagonal]) + slot
            x = diagonal-y
            if x == 0 and 0 <= y <= m:
                totals[diagonal,slot] = y*deletion; xs[diagonal,slot] = 0; ys[diagonal,slot] = 1
                continue
            if y == 0 and 0 <= x <= n:
                totals[diagonal,slot] = x*deletion; xs[diagonal,slot] = 1; ys[diagonal,slot] = 0
                continue
            xi, yi = x-1, y-1
            if not (0 <= xi < n and 0 <= yi < m):
                continue
            feature_diag = xi+yi
            feature_slot = yi-int(offsets[feature_diag])
            if not 0 <= feature_slot < width:
                continue
            best, best_move = np.inf, (-42,-42)
            for index, (a,b) in enumerate(moves):
                px, py = x-a, y-b
                if not (0 <= px <= n and 0 <= py <= m):
                    continue
                pd = px+py
                if not 0 <= pd < shape[0]:
                    continue
                ps = py-int(out_offsets[pd])
                if not 0 <= ps < width:
                    continue
                step = deletion if not a or not b else float(features[index,feature_diag,feature_slot])
                value = totals[pd,ps] + step
                if value < best:
                    best,best_move = value,(a,b)
            totals[diagonal,slot] = best
            xs[diagonal,slot],ys[diagonal,slot] = best_move
    return totals,xs,ys,out_offsets


def sparse_traceback(totals, xs, ys, offsets, n, m):
    x,y=n,m; path=[]
    while x or y:
        diagonal=x+y; slot=y-int(offsets[diagonal])
        if not (0 <= diagonal < len(offsets) and 0 <= slot < totals.shape[1]):
            raise ValueError('end of Vecalign path is outside corridor')
        a,b=int(xs[diagonal,slot]),int(ys[diagonal,slot])
        if a < 0 or b < 0 or not (a or b):
            raise ValueError('unreachable Vecalign traceback')
        path.append((tuple(range(x-a,x)),tuple(range(y-b,y))))
        x-=a; y-=b
    return list(reversed(path))


def _normalize(vectors):
    vectors = np.asarray(vectors, dtype=np.float32).copy()
    vectors /= np.sqrt(np.square(vectors).sum(axis=2, keepdims=True)) + 1e-5
    return vectors


def _downsample(vectors):
    out = vectors[:, :vectors.shape[1]//2*2:2, :] + vectors[:, 1:vectors.shape[1]//2*2:2, :]
    out -= np.mean(out, axis=1, keepdims=True)
    return _normalize(out)


def _norms(left, right, samples, rng):
    from math import ceil
    overlaps, size, dim = right.shape
    count = ceil(samples / overlaps)
    if not size or not count:
        return np.ones(left.shape[:2], dtype=np.float32)
    random_vectors = np.empty((count*overlaps,dim), dtype=np.float32)
    for k in range(overlaps):
        indices = rng.choice(range(size), size=count, replace=True)
        random_vectors[k*count:(k+1)*count] = right[k,indices]
    return np.asarray([1.0-(row @ random_vectors.T).mean(axis=1) for row in left],dtype=np.float32)


def _deletion_penalty(left, right, norm_left, norm_right, sample_size, fraction, rng):
    n,m=len(left),len(right)
    if n and m and sample_size > 0:
        if n*m < sample_size:
            x=np.repeat(np.arange(n),m); y=np.tile(np.arange(m),n)
        else:
            x=rng.choice(range(n),size=sample_size,replace=True)
            y=rng.choice(range(m),size=sample_size,replace=True)
        dots=np.sum(left[x]*right[y],axis=1).astype(np.float32)
        scores=np.asarray(2*(1-dots)/(norm_left[x]+norm_right[y]),dtype=np.float32)
        upper=max(scores)
    else:
        scores=np.array([0.,.5,1.]); upper=1.
    if upper <= 0:
        upper=1e-4
    hist,bins=np.histogram(scores,bins=1000,range=[0,upper],density=True)
    cdf=np.cumsum(hist)*(bins[1]-bins[0])
    grid=np.linspace(0,1,29)[1:-1]
    values=[0.] + [np.searchsorted(cdf,p)/1000.0*upper for p in grid] + [upper]
    return float(np.interp(fraction, [0.,*grid,1.],values))


def _search_path(pairs):
    path=[(0,0)]; dx=dy=0
    def slant(a,b):
        count=a+b; x,y=path[-1]
        for step in range(1,count+1):
            xx=x+round(a*step/count); yy=y+round(b*step/count)
            delta=xx+yy-sum(path[-1])
            path.append((xx,yy) if delta==1 else (xx-1,yy) if delta==2 else (xx+1,yy))
    for left,right in pairs:
        if left and right:
            slant(dx,dy); dx=dy=0; slant(len(left),len(right))
        else:
            dx+=len(left); dy+=len(right)
    slant(dx,dy)
    return path


def _upsample(pairs,n,m):
    out=[]
    for left,right in pairs:
        a=tuple(range(min(left)*2,(max(left)+1)*2)) if left else ()
        b=tuple(range(min(right)*2,(max(right)+1)*2)) if right else ()
        if not a:
            out.extend(((),(y,)) for y in b)
        elif not b:
            out.extend(((x,),()) for x in a)
        else:
            out.append((a,b))
    xmax=max((x for a,b in out for x in a),default=0)
    ymax=max((y for a,b in out for y in b),default=0)
    ax=tuple(range(xmax+1,n+1)); by=tuple(range(ymax+1,m+1))
    if not ax:
        out.extend(((),(y,)) for y in by)
    elif not by:
        out.extend(((x,),()) for x in ax)
    else:
        out.append((ax,by))
    return out


def align_packed(left, right, *, alignment_max_size=4, del_percentile_frac=.2,
                 search_buffer_size=5, max_size_full_dp=300, costs_sample_size=20000,
                 num_samps_for_norm=100, random_seed=42, diagnostics=False):
    """Coarse-to-fine Vecalign with packed front-padded span embeddings."""
    from math import ceil
    rng=np.random.RandomState(random_seed)
    stack=[{'left':_normalize(left),'right':_normalize(right)}]
    n,m=left.shape[1],right.shape[1]
    while n*m > max_size_full_dp**2:
        n//=2; m//=2
        stack.append({'left':_downsample(stack[-1]['left']), 'right':_downsample(stack[-1]['right'])})
    for layer in stack:
        a,b=layer['left'],layer['right']
        layer['n0']=_norms(a,b,num_samps_for_norm,rng)
        layer['n1']=_norms(b,a,num_samps_for_norm,rng)
    for layer in stack:
        a,b=layer['left'],layer['right']
        layer['del_penalty']=_deletion_penalty(a[0],b[0],layer['n0'][0],layer['n1'][0],
                                                costs_sample_size,del_percentile_frac,rng)
    last=stack[-1]
    last['costs_1to1']=dense_costs(last['left'][0],last['right'][0],last['n0'][0],last['n1'][0])
    _, ptr=dense_dp(last['costs_1to1'],last['del_penalty'])
    last['alignments']=traceback(ptr)
    depths=[0] if len(stack)==1 else list(reversed(range(len(stack)-1)))
    for depth in depths:
        layer=stack[depth]; a,b=layer['left'],layer['right']; n,m=a.shape[1],b.shape[1]
        coarse=last['alignments'] if len(stack)==1 else _upsample(stack[depth+1]['alignments'],n,m)
        path=_search_path(coarse)
        types=([(x,y) for x in range(1,alignment_max_size) for y in range(1,alignment_max_size)
                if x+y<=alignment_max_size] if depth==0 else [(1,1)])
        features,offsets=sparse_costs(a,b,layer['n0'],layer['n1'],path,types,
                                     max(3,ceil(alignment_max_size/2)+search_buffer_size))
        sums,xs,ys,offsets=sparse_dp(features,offsets,types,layer['del_penalty'],n,m)
        layer['alignments']=sparse_traceback(sums,xs,ys,offsets,n,m)
    result=stack[0]['alignments']
    return (result,stack) if diagnostics else result
