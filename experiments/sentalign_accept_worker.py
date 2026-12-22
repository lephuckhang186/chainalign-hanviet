"""Compare local SentAlign behavior with the pinned reference on staged vectors."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np

from aligners.sentalign.aligner import align_from_embeddings, normalize_chunk_nulls


def _digest(spans):
    digest = hashlib.sha256()
    for size in sorted(spans):
        digest.update(str(size).encode())
        digest.update(np.ascontiguousarray(spans[size]).view(np.uint8))
    return digest.hexdigest()


def main(request_path, vectors_path, output_path):
    request = json.loads(Path(request_path).read_text(encoding='utf-8'))
    cases = []
    with np.load(vectors_path, allow_pickle=False) as archive:
        for index, definition in enumerate(request['cases']):
            source_spans = {int(size): archive[f'c{index}_source_{size}'].copy()
                            for size in definition['source_span_sizes']}
            target_spans = {int(size): archive[f'c{index}_target_{size}'].copy()
                            for size in definition['target_span_sizes']}
            with tempfile.TemporaryDirectory(prefix='sentalign-anchors-') as directory:
                options = dict(definition['options'])
                if definition.get('anchors_text') is not None:
                    anchor_file = Path(directory) / 'anchors.tsv'
                    anchor_file.write_text(definition['anchors_text'], encoding='utf-8')
                    options['anchors'] = f'file:{anchor_file}'
                arguments = dict(path_backend='python', num_proc=1, **options)
                local_pairs, local_trace = align_from_embeddings(
                    definition['source'], definition['target'], source_spans, target_spans,
                    diagnostics=True, **arguments)
                reference_pairs, reference_trace = align_from_embeddings(
                    definition['source'], definition['target'], source_spans, target_spans,
                    independent_path=False, diagnostics=True, **arguments)
            reference_anchors = reference_trace['anchors'][:-1]
            if local_trace['anchors'] != reference_anchors:
                raise AssertionError(f'{definition["name"]}: anchor disagreement')
            if local_pairs != reference_pairs:
                raise AssertionError(f'{definition["name"]}: final normalized pairs disagree')
            source_seen = [i for left, _ in local_pairs for i in left]
            target_seen = [i for _, right in local_pairs for i in right]
            if len(source_seen) != len(set(source_seen)) or len(target_seen) != len(set(target_seen)):
                raise AssertionError(f'{definition["name"]}: output reuses sentence indices')
            cases.append({
                'name': definition['name'],
                'source_count': len(definition['source']),
                'target_count': len(definition['target']),
                'source_span_sha256': _digest(source_spans),
                'target_span_sha256': _digest(target_spans),
                'anchors': local_trace['anchors'],
                'reference_anchors': reference_anchors,
                'anchor_report': local_trace['anchoring'],
                'pairs': [[list(left), list(right)] for left, right in local_pairs],
                'reference_pairs': [[list(left), list(right)] for left, right in reference_pairs],
                'matches_reference': True,
            })
    normalization_input = [((0,), (0,)), ((0,), ()), ((), (0,)),
                           ((1,), ()), ((1,), ()), ((2,), (1,))]
    normalization_output = normalize_chunk_nulls(normalization_input)
    if normalization_output != [((0,), (0,)), ((1,), ()), ((2,), (1,))]:
        raise AssertionError('intentional null normalization changed')
    distribution = importlib.metadata.distribution('sentalign')
    report = {
        'accepted': True,
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__,
                    'sentalign_direct_url': json.loads(distribution.read_text('direct_url.json'))},
        'same_prepared_vectors_passed_to_local_and_reference': True,
        'cases': cases,
        'null_normalization': {
            'policy': 'preserve bilingual links; retain each remaining one-sided sentence once',
            'reason': 'the pinned 2023 fill_null_aligns restarts at sentence -1 in every chunk',
            'raw_rows': [[list(left), list(right)] for left, right in normalization_input],
            'normalized_rows': [[list(left), list(right)] for left, right in normalization_output],
        },
        'unresolved_disagreements': [
            'Final normalized output intentionally differs from raw paper-2023 output when later chunks repeat null rows.'
        ],
    }
    Path(output_path).write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main(*sys.argv[1:])
