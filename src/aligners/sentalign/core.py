"""SentAlign paper-2023 anchor selection, path-search DP, and postprocessing."""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SearchResult:
    pairs: tuple
    score: float
    backpointers: np.ndarray


def search(source, target, similarities, *, max_concatenations=4, free_concatenations=2,
           score_cutoff=.4, minimum_length_words=1, maximum_length_words=110,
           penalty_after_words=80, penalty_per_word=.01, stop_node=None):
    """Maximize the cutoff skip reward and SentAlign multi-sentence reward.

    ``stop_node`` reproduces the pinned paper-2023 traceback fault: a chunk
    stops after visiting a node whose local coordinates match its absolute
    start coordinates.
    """
    n, m = len(source), len(target)
    k = max_concatenations
    if k < 1 or k > 15:
        raise ValueError('max_concatenations must be between 1 and 15')
    src_words = {a: [' '.join(source[i:i+a]).count(' ') + 1 for i in range(n-a+1)]
                 for a in range(1, min(k,n)+1)}
    tgt_words = {b: [' '.join(target[j:j+b]).count(' ') + 1 for j in range(m-b+1)]
                 for b in range(1, min(k,m)+1)}
    costs = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = np.zeros((n+1, m+1), dtype=np.uint8)
    for i in range(n+1):
        for j in range(m+1):
            if not (i or j):
                continue
            if i == 0:
                best, code = costs[i][j-1]+score_cutoff, 2
            elif j == 0:
                best, code = costs[i-1][j]+score_cutoff, 1
            elif costs[i][j-1] < costs[i-1][j]:
                best, code = costs[i-1][j]+score_cutoff, 1
            else:
                best, code = costs[i][j-1]+score_cutoff, 2
            for a in range(min(k,i), 0, -1):
                for b in range(min(k,j), 0, -1):
                    value = similarities[a,b][i-a,j-b]
                    sw, tw = src_words[a][i-a], tgt_words[b][j-b]
                    if (not minimum_length_words <= sw <= maximum_length_words or
                            not minimum_length_words <= tw <= maximum_length_words or
                            not np.isfinite(value) or value < score_cutoff):
                        candidate = 0
                    else:
                        penalty = (max(0, sw-penalty_after_words)+max(0, tw-penalty_after_words))*penalty_per_word
                        total = a+b
                        power = max(1, total-free_concatenations+1)
                        candidate = ((value-penalty)**power)*total + costs[i-a][j-b]
                    if candidate >= best:
                        best, code = candidate, 3+(a-1)*k+(b-1)
            costs[i][j], back[i,j] = best, code
    i,j=n,m
    path=[]
    while i or j:
        stop = stop_node is not None and (i, j) == tuple(stop_node)
        code = int(back[i,j])
        if code == 1:
            path.append(((i-1,), ())); i -= 1
        elif code == 2:
            path.append(((), (j-1,))); j -= 1
        else:
            a,b=(code-3)//k+1,(code-3)%k+1
            path.append((tuple(range(i-a,i)),tuple(range(j-b,j)))); i-=a; j-=b
        if stop:
            break
    return SearchResult(tuple(reversed(path)), float(costs[n][m]), back)


def _legacy_greedy_pick(similarities, minimum_score):
    """Port ``greedy_anchor_selection_large`` including its 1.0 index-offset fault."""
    source_length, target_length = similarities.shape
    start_source, start_target = int(0.2 * source_length), int(0.2 * target_length)
    max_difference = max(int(1.15 * abs(source_length - target_length)),
                         int(0.15 * ((source_length + target_length) / 2)))
    relative = np.argwhere(similarities[start_source:source_length - 1,
                                        start_target:target_length - 1] > minimum_score)
    best_score, best_anchor = 0.0, None
    for source_index, target_index in relative:
        source_index, target_index = int(source_index), int(target_index)
        if source_index <= start_source + 2 or source_index >= source_length - 2:
            continue
        low = max(start_target, min(source_index - max_difference, target_length))
        high = min(target_length, max(start_target, source_index + max_difference))
        if target_index > low + 2 and target_index < high - 2:
            score = similarities[source_index, target_index]
            if score > best_score:
                best_score, best_anchor = score, (source_index, target_index)
    return best_anchor


def _legacy_greedy_anchors(source, target, source_vectors, target_vectors, node_limit,
                           minimum_score=0.95, subtraction=0.05, cutoff_penalty=1.25):
    """Port the pinned paper-2023 large-document anchor loop over prepared 1:1 vectors."""
    def legacy_single_vectors(texts, vectors):
        prepared = [((text.strip() or 'BLANK_LINE')[:10000]) for text in texts]
        last_by_text = {}
        for text, vector in zip(prepared, vectors[1]):
            last_by_text[text] = vector
        return np.asarray([last_by_text[text] for text in prepared], dtype=np.float32)

    source_vectors = legacy_single_vectors(source, source_vectors)
    target_vectors = legacy_single_vectors(target, target_vectors)
    source_length, target_length = len(source_vectors), len(target_vectors)
    anchors = [(source_length, target_length)]
    threshold, score_floor = float(node_limit), float(minimum_score)
    max_nodes = float('inf')
    while max_nodes > threshold:
        next_anchors, max_nodes = [], 0
        start_source = start_target = 0
        for end_source, end_target in anchors:
            source_length = end_source - start_source
            target_length = end_target - start_target
            count = source_length * target_length
            max_nodes = max(max_nodes, count)
            if count > threshold:
                similarities = np.asarray(
                    source_vectors[start_source:end_source] @ target_vectors[start_target:end_target].T,
                    dtype=np.float64,
                )
                split = _legacy_greedy_pick(similarities, score_floor)
                if split is not None:
                    next_anchors.append((split[0] + start_source, split[1] + start_target))
            if (end_source, end_target) not in next_anchors:
                next_anchors.append((end_source, end_target))
            start_source, start_target = end_source, end_target
        anchors = next_anchors
        threshold *= cutoff_penalty
        score_floor -= subtraction
    return anchors[:-1]


def select_anchors(source, target, source_vectors, target_vectors, config):
    """Select anchors without calling SentAlign's ``Aligner.find_anchors``."""
    n, m = len(source), len(target)
    strategy = config.anchors
    report = {'strategy': strategy, 'node_limit': config.anchoring_delimiter, 'nodes': n * m}
    if strategy == 'auto':
        strategy = ('legacy-greedy' if n > config.maximum_length_gale_church
                    or m > config.maximum_length_gale_church else 'none')
        report['strategy'] = strategy
    if strategy == 'none' or (n * m <= config.anchoring_delimiter and not strategy.startswith('file:')):
        return [], report

    if strategy.startswith('file:'):
        path = Path(strategy[5:])
        anchors = []
        for line in path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if line and not line.startswith('#'):
                left, right = line.replace(',', '\t').split()[:2]
                anchors.append((int(left), int(right)))
        anchors = [anchor for anchor in sorted(set(anchors)) if anchor not in ((0, 0), (n, m))]
        report = {'strategy': 'file', 'file': str(path), 'used': len(anchors),
                  'node_limit': config.anchoring_delimiter, 'nodes': n * m}
    elif strategy == 'legacy-greedy':
        anchors = _legacy_greedy_anchors(
            source, target, source_vectors, target_vectors, config.anchoring_delimiter,
            config.minimum_labse_anchor, config.labse_subtraction, config.cutoff_penalty,
        )
        report['used'] = len(anchors)
    else:
        raise ValueError(f'unsupported paper-2023 anchor strategy: {strategy}')

    previous_source = previous_target = 0
    for i, j in anchors:
        if not (previous_source < i < n and previous_target < j < m):
            raise ValueError(f'invalid SentAlign anchor ({i}, {j}) in a {n} x {m} document')
        previous_source, previous_target = i, j
    points = [(0, 0)] + anchors + [(n, m)]
    report['largest_segment_nodes'] = max((i1 - i0 + 1) * (j1 - j0 + 1)
                                          for (i0, j0), (i1, j1) in zip(points, points[1:]))
    return anchors, report


def _combinations(items):
    return [list(subset) for size in range(1, len(items) + 1)
            for subset in combinations(items, size)]


def _score(source, target, source_embeddings, target_embeddings, source_text, target_text):
    left = ' '.join(source_text[int(position)] for position in source if position)
    right = ' '.join(target_text[int(position)] for position in target if position)
    try:
        return target_embeddings[right].dot(source_embeddings[left].transpose())
    except Exception:
        return 0


def _highest_scoring_pairs(source, target, source_embeddings, target_embeddings,
                           source_text, target_text, cutoff):
    best_score = 0
    best_pair = []
    for left in _combinations(source):
        left_text = ' '.join(source_text[int(position)] for position in left)
        try:
            left_vector = source_embeddings[left_text]
        except KeyError:
            continue
        for right in _combinations(target):
            right_text = ' '.join(target_text[int(position)] for position in right)
            try:
                score = target_embeddings[right_text].dot(left_vector.transpose())
            except KeyError:
                continue
            if score > best_score:
                best_score, best_pair = score, [left, right]

    if best_score < cutoff or not best_pair:
        return []
    result = [best_pair]
    if best_pair[0][0] > source[0] and best_pair[1][0] > target[0]:
        before = _highest_scoring_pairs(source[:source.index(best_pair[0][0])],
                                        target[:target.index(best_pair[1][0])],
                                        source_embeddings, target_embeddings, source_text, target_text, cutoff)
        result = before + result
    if best_pair[0][-1] < source[-1] and best_pair[1][-1] < target[-1]:
        after = _highest_scoring_pairs(source[source.index(best_pair[0][-1]) + 1:],
                                       target[target.index(best_pair[1][-1]) + 1:],
                                       source_embeddings, target_embeddings, source_text, target_text, cutoff)
        result += after
    return result


def _reevaluate_path(path, source_embeddings, target_embeddings, source_text, target_text, cutoff):
    source_nulls, target_nulls, rewritten, scores = [], [], '', {}
    for row in path.split('\n')[:-1]:
        source, target = row.strip('[]').split(':')
        left, right = source.split(','), target.split(',')
        if len(left) == len(right) == 1:
            rewritten += row + '\n'
        elif len(left) > 1 and len(right) > 1:
            pairs = _highest_scoring_pairs(left, right, source_embeddings, target_embeddings,
                                           source_text, target_text, cutoff)
            if pairs:
                used_source, used_target = [], []
                for paired_source, paired_target in pairs:
                    rewritten += '[' + ','.join(paired_source) + ':' + ','.join(paired_target) + ']\n'
                    used_source += paired_source
                    used_target += paired_target
                    target_nulls += list(set(right) - set(used_target))
                    source_nulls += list(set(left) - set(used_source))
        elif not source:
            target_nulls.extend(right)
        elif not target:
            source_nulls.extend(left)
        elif len(left) == 1 and len(right) > 1:
            best_score, best = 0, []
            for candidate in _combinations(right):
                try:
                    right_vector = target_embeddings[' '.join(target_text[int(i)] for i in candidate)]
                    left_vector = source_embeddings[source_text[int(left[0])]]
                    score = right_vector.dot(left_vector.transpose())
                    if score > best_score:
                        best_score, best = score, candidate
                except Exception:
                    pass
            target_nulls += list(set(right) - set(best))
            rewritten += '[' + left[0] + ':' + ','.join(best).strip(',') + ']\n'
            scores['[' + left[0] + ':' + ','.join(best).strip(',') + ']'] = best_score
        elif len(left) > 1 and len(right) == 1:
            best_score, best = 0, []
            for candidate in _combinations(left):
                try:
                    left_vector = source_embeddings[' '.join(source_text[int(i)] for i in candidate)]
                    right_vector = target_embeddings[target_text[int(right[0])]]
                    score = right_vector.dot(left_vector.transpose())
                    if score > best_score:
                        best_score, best = score, candidate
                except Exception:
                    pass
            source_nulls += list(set(left) - set(best))
            rewritten += '[' + ','.join(best).strip(',') + ':' + right[0] + ']\n'
            scores['[' + ','.join(best).strip(',') + ':' + right[0] + ']'] = best_score
    return source_nulls, target_nulls, rewritten, scores


def _check_for_nulls(path, source_nulls, target_nulls):
    retained = []
    for row in path.strip().split('\n'):
        source, target = row.strip('[]').split(':')
        if not source:
            target_nulls.append(target)
        elif not target:
            source_nulls.append(source)
        else:
            retained.append(row)
    return source_nulls, target_nulls, ''.join(row + '\n' for row in retained)


def _add_nulls(source_nulls, target_nulls, path, source_embeddings, target_embeddings,
               source_text, target_text):
    rows = path.splitlines()
    # Re-evaluation represents positions as strings and can report an
    # already linked position as null. Only unclaimed positions may be added.
    source_nulls = set(map(int, source_nulls))
    target_nulls = set(map(int, target_nulls))
    for row in rows:
        source, target = row.strip('[]').split(':')
        source_nulls.difference_update(map(int, source.split(',')))
        target_nulls.difference_update(map(int, target.split(',')))
    scores, output = {}, []
    for row in rows:
        best = row
        try:
            source, target = row.strip('[]').split(':')
            left, right = source.split(','), target.split(',')
            best_score = _score(left, right, source_embeddings, target_embeddings, source_text, target_text)
            scores[row] = best_score
            candidates = []
            if int(left[0]) - 1 in source_nulls:
                candidates.append((['%d' % (int(left[0]) - 1)] + left, right, True))
            if int(right[0]) - 1 in target_nulls:
                candidates.append((left, ['%d' % (int(right[0]) - 1)] + right, True))
            if int(left[-1]) + 1 in source_nulls:
                candidates.append((left + ['%d' % (int(left[-1]) + 1)], right, True))
            if int(right[-1]) + 1 in target_nulls:
                candidates.append((left, right + ['%d' % (int(right[-1]) + 1)], False))
            for candidate_source, candidate_target, update_best_score in candidates:
                candidate_score = _score(candidate_source, candidate_target, source_embeddings,
                                         target_embeddings, source_text, target_text)
                if candidate_score > best_score:
                    if update_best_score:
                        best_score = candidate_score
                    best = '[' + ','.join(candidate_source) + ':' + ','.join(candidate_target) + ']'
                    scores[best] = candidate_score if update_best_score else best_score
            # The next row must not absorb the same null sentence.
            chosen_source, chosen_target = best.strip('[]').split(':')
            source_nulls.difference_update(map(int, chosen_source.split(',')))
            target_nulls.difference_update(map(int, chosen_target.split(',')))
        except Exception:
            pass
        output.append(best)
    return '\n'.join(output), scores


def _fill_nulls(path, end_source, end_target):
    # SentAlign 1.0 starts at zero on every chunk, including chunks after anchors.
    output, last_source, last_target = [], -1, -1
    for row in path.split('\n'):
        if not row:
            continue
        source, target = row.strip('[]').split(':')
        left, right = source.split(','), target.split(',')
        if left[0] != str(last_source + 1):
            output.extend('[%d:]' % i for i in range(last_source + 1, int(left[0])))
        if right[0] != str(last_target + 1):
            output.extend('[:%d]' % j for j in range(last_target + 1, int(right[0])))
        last_source, last_target = int(left[-1]), int(right[-1])
        output.append(row)
    if last_source != end_source:
        output.extend('[%d:]' % i for i in range(last_source + 1, end_source))
    if last_target != end_target:
        output.extend('[:%d]' % j for j in range(last_target + 1, end_target))
    return ''.join(row + '\n' for row in output)


def postprocess_path(path, labse_dict, end_source, end_target, source_text, target_text,
                     source_embeddings, target_embeddings, score_cutoff):
    """Apply 2023 postprocessing with exclusive assignment of absorbed nulls."""
    source_nulls, target_nulls, path, scores = _reevaluate_path(
        path, source_embeddings, target_embeddings, source_text, target_text, score_cutoff)
    for row in path.split('\n'):
        labse_dict[row] = scores.get(row, 0)
    source_nulls, target_nulls, path = _check_for_nulls(path, source_nulls, target_nulls)
    new_path, added_scores = _add_nulls(source_nulls, target_nulls, path, source_embeddings,
                                        target_embeddings, source_text, target_text)
    labse_dict.update(added_scores)
    while new_path != path:
        path = new_path
        new_path, added_scores = _add_nulls(source_nulls, target_nulls, path, source_embeddings,
                                            target_embeddings, source_text, target_text)
        labse_dict.update(added_scores)
    new_path = _fill_nulls(new_path, end_source, end_target)
    score_text = ''.join(str(labse_dict.get(row, 0)) + '\n' for row in new_path.split('\n'))
    return new_path, score_text
