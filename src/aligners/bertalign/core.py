"""Two-pass Bertalign search over prepared vectors, implemented with NumPy.

The reference is bfsujason/bertalign revision 681c84f27bb5de0708bb33035abfc0bcac6f5d66.
The same DP kernel runs with or without the optional Numba accelerator.
"""
import numpy as np

try:
    from numba import njit
except ImportError:
    njit = None


def _types(limit):
    return [(0, 1), (1, 0)] + [(a, b) for a in range(1, limit)
                                  for b in range(1, limit) if a + b <= limit]


def _search(n, m, bounds, types, score, score_args):
    """Fill ordered window rows; first maximum wins, as in the reference."""
    width = int(np.max(bounds[:, 1] - bounds[:, 0])) + 1
    costs = np.zeros((n + 1, width), dtype=np.float32)
    pointers = np.zeros((n + 1, width), dtype=np.uint8)
    for i in range(n + 1):
        lo, hi = bounds[i]
        for j in range(lo, hi + 1):
            if not (i or j):
                continue
            best, chosen = -np.inf, -1
            for t, (a, b) in enumerate(types):
                pi, pj = i - a, j - b
                if pi < 0 or pj < 0 or not bounds[pi][0] <= pj <= bounds[pi][1]:
                    continue
                value = np.float64(costs[pi, pj - bounds[pi][0]]) + score(i, j, a, b, *score_args)
                if value > best:
                    best, chosen = value, t
            if chosen < 0:
                raise ValueError(f'unreachable Bertalign cell {(i, j)}')
            costs[i, j - lo] = best
            pointers[i, j - lo] = chosen
    i, j = n, m
    reverse = []
    while i or j:
        a, b = types[pointers[i, j - bounds[i][0]]]
        reverse.append((i, j, a, b))
        i, j = i - a, j - b
    reverse.reverse()
    return reverse, pointers, costs


def _second_bounds(anchors, n, m, window):
    beads = list(anchors)
    if not beads:
        beads = [(n, m)]
    elif beads[-1] != (n, m):
        if beads[-1][0] == n or beads[-1][1] == m:
            beads.pop()
        beads.append((n, m))
    rows = []
    previous_i = previous_j = 0
    for i, j in beads:
        low, high = max(0, previous_j - window), min(m, j + window)
        rows.extend([(low, high)] * (i - previous_i))
        previous_i, previous_j = i, j
    return [rows[0]] + rows


def _neighbor(vector, size, end, singles):
    previous_index = end - size - 1
    previous = np.float64(np.dot(vector, singles[previous_index])) if previous_index >= 0 else 0.0
    following = np.float64(np.dot(vector, singles[end])) if end < len(singles) else 0.0
    return (previous + following) / (2 if previous and following else 1)


def _first_score(i, j, s, t, order, distances):
    if s and t:
        for k in range(order.shape[1]):
            if order[i - 1, k] == j - 1:
                return np.float64(distances[i - 1, k])
    return 0.0


def _second_score(i, j, s, t, a, b, src_lengths, tgt_lengths, ratio, skip, margin, len_penalty):
    if not s or not t:
        return skip
    va, vb = a[s - 1][i - s], b[t - 1][j - t]
    value = np.float64(np.dot(va, vb))
    if margin:
        value -= (_neighbor(va, t, j, b[0]) + _neighbor(vb, s, i, a[0])) / 2
    if len_penalty:
        x, y = src_lengths[s - 1][i - s], tgt_lengths[t - 1][j - t] * ratio
        value *= np.log2(1 + min(x, y) / max(x, y))
    return value


if njit is not None:
    _neighbor = njit(cache=True)(_neighbor)
    _first_score = njit(cache=True)(_first_score)
    _second_score = njit(cache=True)(_second_score)
    _search = njit(cache=True)(_search)


def align(source, target, source_embeddings, target_embeddings, *, max_align=5, top_k=3,
          win=5, skip=-0.1, margin=True, len_penalty=True, diagnostics=False):
    n, m = len(source), len(target)
    if not n or not m:
        pairs = [((i,), ()) for i in range(n)] + [((), (j,)) for j in range(m)]
        return (pairs, {}) if diagnostics else pairs
    a = {size: np.asarray(block, dtype=np.float32) for size, block in source_embeddings.items()}
    b = {size: np.asarray(block, dtype=np.float32) for size, block in target_embeddings.items()}
    sims = a[1] @ b[1].T
    k = min(top_k, m)
    # FAISS returns equal-scoring neighbours in descending index order.
    order = np.argsort(sims, axis=1, kind='stable')[:, ::-1][:, :k]
    distances = np.take_along_axis(sims, order, axis=1)
    w = max(250, int(max(n, m) * .06))
    bounds = [(max(0, int(m / n * i) - w), min(m, int(m / n * i) + w))
              for i in range(n + 1)]
    first_path, first_ptr, _ = _search(
        n, m, np.asarray(bounds), np.asarray(_types(2)), _first_score, (order, distances)
    )
    anchors = [(i, j) for i, j, s, t in first_path if s and t]
    bounds2 = _second_bounds(anchors, n, m, win)
    src_lengths = {k: [len(' '.join(source[i:i + k]).encode('utf-8'))
                       for i in range(n - k + 1)] for k in a}
    tgt_lengths = {k: [len(' '.join(target[i:i + k]).encode('utf-8'))
                       for i in range(m - k + 1)] for k in b}
    src_total, tgt_total = sum(src_lengths[1]), sum(tgt_lengths[1])
    if not src_total or not tgt_total:
        raise ValueError('Bertalign requires text on both sides')
    ratio = src_total / tgt_total
    # For short documents, transitions wider than the document cannot be visited.
    sizes = range(1, max(2, max_align))
    if any(k not in a for k in range(1, min(n + 1, max_align))):
        raise ValueError('Bertalign source embeddings are missing a span size')
    if any(k not in b for k in range(1, min(m + 1, max_align))):
        raise ValueError('Bertalign target embeddings are missing a span size')
    empty_vectors = np.empty((0, a[1].shape[1]), dtype=np.float32)
    args = (
        tuple(np.ascontiguousarray(a.get(k, empty_vectors)) for k in sizes),
        tuple(np.ascontiguousarray(b.get(k, empty_vectors)) for k in sizes),
        tuple(np.asarray(src_lengths.get(k, ()), dtype=np.int64) for k in sizes),
        tuple(np.asarray(tgt_lengths.get(k, ()), dtype=np.int64) for k in sizes),
        ratio, skip, margin, len_penalty,
    )
    path, ptr, _ = _search(n, m, np.asarray(bounds2), np.asarray(_types(max_align)), _second_score, args)
    pairs = [(tuple(range(i - s, i)), tuple(range(j - t, j))) for i, j, s, t in path]
    if diagnostics:
        return pairs, {'distances': distances, 'indices': order, 'anchors': anchors,
                       'first_bounds': bounds, 'first_pointers': first_ptr,
                       'second_bounds': bounds2, 'second_pointers': ptr}
    return pairs
