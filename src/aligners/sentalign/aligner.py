"""SentAlign scoring adapter using the upstream paper-2023 mode."""


def prepare_spans(texts, max_span, encoder):
    """Encode the length-major span list used by SentAlign's Side class."""
    import numpy as np
    if max_span < 1:
        raise ValueError('max_span must be positive')
    if not texts:
        return {}
    prepared = [text.strip() or 'BLANK_LINE' for text in texts]
    lengths = range(1, min(max_span, len(texts)) + 1)
    spans = [' '.join(prepared[start:start+size])[:10000]
             for size in lengths for start in range(len(texts)-size+1)]
    vectors = np.asarray(encoder.encode(spans), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(spans) or not vectors.shape[1] or not np.isfinite(vectors).all():
        raise ValueError('invalid SentAlign span embeddings')
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError('zero SentAlign span embedding')
    vectors = vectors / norm
    result, offset = {}, 0
    for size in lengths:
        count = len(texts)-size+1
        result[size] = vectors[offset:offset+count]
        offset += count
    return result


def normalize_chunk_nulls(pairs):
    """Remove duplicated null rows emitted before the start of later chunks.

    The pinned upstream 2023 postprocessor fills nulls from position zero for
    each chunk. Keep bilingual links unchanged, and preserve each remaining
    unaligned sentence once. Conflicting bilingual links are never repaired.
    """
    occupied_left, occupied_right = set(), set()
    for left, right in pairs:
        if left and right:
            if occupied_left.intersection(left) or occupied_right.intersection(right):
                raise ValueError('sentence reused by SentAlign bilingual links')
            occupied_left.update(left)
            occupied_right.update(right)
    seen_left, seen_right, output = set(), set(), []
    for left, right in pairs:
        if left and right:
            output.append((left, right))
        elif left:
            for position in left:
                if position not in occupied_left and position not in seen_left:
                    output.append(((position,), ()))
                    seen_left.add(position)
        elif right:
            for position in right:
                if position not in occupied_right and position not in seen_right:
                    output.append(((), (position,)))
                    seen_right.add(position)
    return output


def align(source, target, embedding, **options):
    from sentalign.api import SentAlign

    if not source or not target:
        return [((i,), ()) for i in range(len(source))] + [((), (j,)) for j in range(len(target))]
    engine = SentAlign(
        compat="paper-2023", device=embedding.device, model_name=embedding.model_id,
        model_revision=embedding.revision, max_tokens=embedding.max_sequence_length,
        batch_size=embedding.batch_size, **options,
    )
    return normalize_chunk_nulls([(link.src, link.trg) for link in engine.align(source, target).links])


def align_from_embeddings(source, target, source_embeddings, target_embeddings, *, diagnostics=False,
                          independent_path=True, **options):
    """Execute SentAlign paper-2023 behavior with precomputed span vectors.

    Each mapping is keyed by contiguous span length; its rows must follow
    SentAlign's length-major, start-position order. The default path uses the
    local DP, anchor selector, and 2023 post-processing port. Set
    ``independent_path=False`` only when collecting pinned-reference output.
    """
    import numpy as np
    from sentalign.aligner import Aligner
    from sentalign.api import parse_path
    from sentalign.config import AlignConfig
    from sentalign.scoring.embedding import EmbeddingScorer
    from sentalign.pathfinding.segments import PaperLookup

    if not source or not target:
        pairs = [((i,), ()) for i in range(len(source))] + [((), (j,)) for j in range(len(target))]
        return (pairs, {'anchors': [], 'anchoring': None}) if diagnostics else pairs
    # Match the text used by prepare_spans without changing sentence positions.
    source = tuple(text.strip() for text in source)
    target = tuple(text.strip() for text in target)
    config = AlignConfig(compat='paper-2023', proc_device='cpu', **options)
    if independent_path and config.path_backend == 'legacy':
        raise ValueError('independent_path cannot use legacy backend')
    engine = Aligner.for_memory(config)
    src_side, tgt_side = engine._make_sides(source, target)

    def pack(side, blocks):
        arrays = []
        width = None
        for size in range(1, min(side.max_k, len(side)) + 1):
            block = np.asarray(blocks[size], dtype=np.float32)
            if block.ndim != 2 or block.shape[0] != len(side) - size + 1:
                raise ValueError(f'invalid SentAlign embeddings for span size {size}')
            if not np.isfinite(block).all() or not block.shape[1]:
                raise ValueError('non-finite or empty SentAlign embeddings')
            if width is not None and block.shape[1] != width:
                raise ValueError('inconsistent SentAlign embedding dimensions')
            width = block.shape[1]
            arrays.append(block)
        return np.concatenate(arrays, axis=0)

    src_vectors = pack(src_side, source_embeddings)
    tgt_vectors = pack(tgt_side, target_embeddings)
    engine.scorer = EmbeddingScorer(None)
    if not independent_path:
        engine._prepared['precomputed'] = (src_side, tgt_side, src_vectors, tgt_vectors)
        path, scores = engine.align_document(dict(enumerate(source)), dict(enumerate(target)), 'precomputed')
        pairs = normalize_chunk_nulls([(link.src, link.trg) for link in parse_path(path, scores)])
        if diagnostics:
            return pairs, {'anchors': engine.info.anchors, 'anchoring': engine.anchor_report}
        return pairs

    from .core import postprocess_path, search, select_anchors

    engine.scorer.use_vectors(src_side, tgt_side, src_vectors, tgt_vectors)
    engine.sides = (src_side, tgt_side)
    anchors, anchoring = select_anchors(source, target, source_embeddings, target_embeddings, config)
    source_text = dict(enumerate(source))
    target_text = dict(enumerate(target))
    source_legacy = {text.strip(): src_vectors[index] for index, text in enumerate(src_side.texts)}
    target_legacy = {text.strip(): tgt_vectors[index] for index, text in enumerate(tgt_side.texts)}
    segment_ends = anchors + [(len(source), len(target))]
    start_anchor = (0, 0)
    paths, score_texts = [], []
    lookup = PaperLookup(engine.scorer)
    for end_i, end_j in segment_ends:
        start_i, start_j = start_anchor[0] - 1, start_anchor[1] - 1
        first_i, first_j = start_i + 1, start_j + 1
        n_src, n_trg = end_i - first_i, end_j - first_j
        segment = lookup.segment(first_i, n_src, first_j, n_trg)
        similarities = {
            (a, b): segment.score_block(a, b, 0, n_src - a + 1)
            for a in range(1, min(config.max_concatenations, n_src) + 1)
            for b in range(1, min(config.max_concatenations, n_trg) + 1)
        }
        result = search(
            source[first_i:end_i], target[first_j:end_j], similarities,
            max_concatenations=config.max_concatenations,
            free_concatenations=config.free_concatenations,
            score_cutoff=config.score_cutoff,
            minimum_length_words=config.minimum_length_words,
            maximum_length_words=config.maximum_length_words,
            penalty_after_words=config.penalty_after_words,
            penalty_per_word=config.penalty_per_word,
            stop_node=(start_i, start_j),
        )
        raw_path = ''.join(
            '[%s:%s]\n' % (','.join(str(first_i + i) for i in left),
                            ','.join(str(first_j + j) for j in right))
            for left, right in result.pairs
        )
        path, scores = postprocess_path(
            raw_path, {}, end_i, end_j, source_text, target_text,
            source_legacy, target_legacy, config.score_cutoff,
        )
        paths.append(path)
        score_texts.append(scores)
        start_anchor = (end_i, end_j)

    path, scores = ''.join(paths), ''.join(score_texts)
    pairs = normalize_chunk_nulls([(link.src, link.trg) for link in parse_path(path, scores)])
    if diagnostics:
        return pairs, {'anchors': [list(anchor) for anchor in anchors], 'anchoring': anchoring}
    return pairs
