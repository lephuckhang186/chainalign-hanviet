"""Exhaustive global alignment with grouped matches and single-sentence skips."""
from dataclasses import dataclass
import math
from typing import Callable


@dataclass(frozen=True)
class GridPath:
    score: float
    steps: tuple[tuple[int, int, int, int], ...]


def full_grid_dtw(source_count: int, target_count: int, score: Callable[[int, int, int, int], float], *, max_total: int = 5, skip_cost: float = -0.5) -> GridPath:
    if source_count < 0 or target_count < 0 or max_total < 2 or not math.isfinite(skip_cost):
        raise ValueError('invalid grid dimensions or parameters')
    best = [[-math.inf] * (target_count + 1) for _ in range(source_count + 1)]
    parents = {}
    best[0][0] = 0.0
    for i in range(source_count + 1):
        for j in range(target_count + 1):
            if not i and not j:
                continue
            options = []
            for k in range(1, min(i, max_total - 1) + 1):
                for l in range(1, min(j, max_total - k) + 1):
                    weight = float(score(i-k, j-l, k, l))
                    if not math.isfinite(weight):
                        raise ValueError('match weight must be finite')
                    options.append((best[i-k][j-l] + weight, (i-k, j-l, k, l)))
            if i:
                options.append((best[i-1][j] + skip_cost, (i-1, j, 1, 0)))
            if j:
                options.append((best[i][j-1] + skip_cost, (i, j-1, 0, 1)))
            value, step = max(options, key=lambda candidate: candidate[0])
            best[i][j] = value
            parents[i, j] = step
    steps = []
    i, j = source_count, target_count
    while i or j:
        step = parents[i, j]
        steps.append(step)
        i, j = step[:2]
    return GridPath(best[source_count][target_count], tuple(reversed(steps)))


def span_weight(source_texts, target_texts, source_embeddings, target_embeddings, *, cosine_exponent=2.0, use_length_prior=True, length_exponent=0.5):
    """Build the paper's edge-weight function from normalized span embeddings."""
    import numpy as np

    source_total = sum(len(text) for text in source_texts)
    target_total = sum(len(text) for text in target_texts)
    if not source_total or not target_total:
        raise ValueError('both sides must contain nonempty text')
    ratio = source_total / target_total

    def weight(i, j, k, l):
        cosine = float(np.dot(source_embeddings[k][i], target_embeddings[l][j]))
        if cosine < 0 and not float(cosine_exponent).is_integer():
            raise ValueError('negative cosine requires an integer exponent')
        result = cosine ** cosine_exponent
        if use_length_prior:
            a = sum(len(text) for text in source_texts[i:i+k])
            b = sum(len(text) for text in target_texts[j:j+l]) * ratio
            result *= math.log2(1 + min(a, b) / max(a, b)) ** length_exponent
        return result

    return weight
