"""Prepare pinned LaBSE vectors in the runner env and send them to SentAlign."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from paper_experiments.config_io import load_config
from encoders.sentence import LabseEncoder
from aligners.sentalign.aligner import prepare_spans


def _case(name, source, target, encoder, options, anchors_text=None):
    source_spans = prepare_spans(source, 4, encoder)
    target_spans = prepare_spans(target, 4, encoder)
    return {
        'name': name,
        'source': source,
        'target': target,
        'options': options,
        'anchors_text': anchors_text,
        'source_spans': source_spans,
        'target_spans': target_spans,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = load_config(Path('configs/chainalign/parallel.toml'))
    encoder = LabseEncoder(config)
    base_source = [
        'A child found a small red kite beside the river.',
        'The wind carried it across the field.',
        'A neighbor returned it before sunset.',
        'They thanked her and walked home together.',
        'Rain began after they reached the house.',
        'The kite was dry and safe indoors.',
    ]
    base_target = [
        'Ein Kind fand einen kleinen roten Drachen am Fluss.',
        'Der Wind trug ihn über das Feld.',
        'Eine Nachbarin brachte ihn vor Sonnenuntergang zurück.',
        'Sie dankten ihr und gingen gemeinsam nach Hause.',
        'Nachdem sie das Haus erreicht hatten, begann es zu regnen.',
        'Der Drachen war drinnen trocken und sicher.',
    ]
    cases = [
        _case('auto-no-split-above-node-limit', base_source, base_target, encoder,
              {'anchoring_delimiter': 1}),
        _case('forced-internal-anchor', base_source, base_target, encoder, {}, '3\t3\n'),
        _case('test-threshold-legacy-greedy-split',
              ['The same sentence is repeated for an exact high-confidence anchor.'] * 50,
              ['The same sentence is repeated for an exact high-confidence anchor.'] * 50,
              encoder, {'anchoring_delimiter': 500, 'maximum_length_gale_church': 2}),
    ]
    definitions = []
    arrays = {}
    for index, case in enumerate(cases):
        definition = {key: value for key, value in case.items()
                      if key not in {'source_spans', 'target_spans'}}
        definition['source_span_sizes'] = sorted(case['source_spans'])
        definition['target_span_sizes'] = sorted(case['target_spans'])
        definitions.append(definition)
        arrays.update({f'c{index}_source_{size}': values for size, values in case['source_spans'].items()})
        arrays.update({f'c{index}_target_{size}': values for size, values in case['target_spans'].items()})

    with tempfile.TemporaryDirectory(prefix='sentalign-t013-vectors-') as directory:
        directory = Path(directory)
        request = directory / 'request.json'
        vectors = directory / 'prepared-spans.npz'
        result = directory / 'reference-result.json'
        request.write_text(json.dumps({'cases': definitions}, ensure_ascii=False), encoding='utf-8')
        np.savez_compressed(vectors, **arrays)
        reference_python = Path('experiments/cache/sentalign-reference-env/bin/python')
        environment = dict(os.environ)
        environment['PYTHONPATH'] = 'src'
        environment['OMP_NUM_THREADS'] = '1'
        environment['OPENBLAS_NUM_THREADS'] = '1'
        subprocess.run(
            [str(reference_python), str(Path(__file__).with_name('sentalign_accept_worker.py').resolve()),
             str(request), str(vectors), str(result)],
            check=True, env=environment,
        )
        reference_report = json.loads(result.read_text(encoding='utf-8'))

    try:
        import sentence_transformers
        st_version = sentence_transformers.__version__
    except Exception:
        st_version = 'unknown'
    report = {
        **reference_report,
        'runner_environment': {
            'python': sys.version,
            'numpy': np.__version__,
            'sentence_transformers': st_version,
            'encoder': {
                'model_id': config.embedding.model_id,
                'revision': config.embedding.revision,
                'device': config.embedding.device,
                'batch_size': config.embedding.batch_size,
                'max_sequence_length': config.embedding.max_sequence_length,
                'truncation': config.embedding.truncation,
            },
            'vectors_prepared_here_and_passed_to_reference_process': True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'accepted': True, 'cases': len(cases), 'output': str(args.output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
