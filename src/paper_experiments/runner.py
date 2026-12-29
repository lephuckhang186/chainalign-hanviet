"""Run a single TOML experiment condition and persist its results."""

import argparse
from functools import partial
import os
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from hashlib import sha256
import json
import math
from numbers import Integral
from pathlib import Path
import platform
import sys
import tomllib

from chainalign_cli.config_io import load_config
from encoders.labse import LabseEncoder, prepare_spans

from .datasets import Document, load_kaggle_documents, load_mac, load_opus, load_textberg
from aligners.full_grid_dtw.aligner import full_grid_dtw, span_weight
from .scoring import count
from .systems import PreparedResult, align_prepared
from .experiments.exp04 import apply_insertion
from .experiments.exp05 import apply_target_order
from .experiments.exp06 import run_timing


_DEFAULT_PARAMETERS = {
    'chainalign': {}, 'dtw': {},
    'bertalign': {'max_align': 5, 'top_k': 3, 'win': 5, 'skip': -0.1,
                  'margin': True, 'len_penalty': True},
    'vecalign': {'alignment_max_size': 4, 'del_percentile_frac': 0.2,
                 'search_buffer_size': 5, 'max_size_full_dp': 300,
                 'costs_sample_size': 20000, 'num_samps_for_norm': 100,
                 'random_seed': 42},
    'sentalign': {'max_concatenations': 4, 'free_concatenations': 2,
                  'score_cutoff': 0.4, 'minimum_length_words': 1,
                  'maximum_length_words': 110, 'penalty_after_words': 80,
                  'penalty_per_word': 0.01, 'anchoring_delimiter': 4000000,
                  'maximum_length_gale_church': 10000, 'num_proc': 1},
}


def read_effective(config_path):
    """Read and expand a condition without loading models or benchmark data."""
    config_path = Path(config_path)
    condition = tomllib.loads(config_path.read_text())
    allowed = {'experiment', 'system', 'corpus', 'alignment_config', 'documents',
               'parameters', 'encoder', 'bertalign_checkout', 'laser_root',
               'checkpoint', 'tokenizer', 'checkpoint_sha256', 'tokenizer_sha256',
               'laser_backend', 'laser_python', 'laser_tokenizer_python',
               'sentalign_python', 'insertion', 'target_order', 'runtime', 'input_prefix'}
    unknown = set(condition) - allowed
    if unknown:
        raise ValueError(f'unknown condition field: {sorted(unknown)[0]}')
    if condition.get('experiment') not in {'exp01', 'exp02', 'exp03', 'exp04', 'exp05', 'exp06'}:
        raise ValueError('expected an EXP-01 through EXP-06 condition')
    system = condition.get('system')
    if system not in _DEFAULT_PARAMETERS:
        raise ValueError('unavailable alignment system')
    if not isinstance(condition.get('corpus'), str):
        raise ValueError('corpus must be specified')
    if condition.get('encoder', 'labse') not in {'labse', 'laser'}:
        raise ValueError('encoder must be labse or laser')
    if condition.get('encoder') == 'laser' and system != 'vecalign':
        raise ValueError('laser is supported only with vecalign')
    if condition['experiment'] == 'exp06':
        if system == 'dtw' or condition.get('encoder') == 'laser':
            raise ValueError('EXP-06 requires a LaBSE alignment system')
        runtime = condition.get('runtime', {})
        defaults = {'preparation_timeout': 1800, 'sample_timeout': 600, 'threads': 1}
        if not isinstance(runtime, dict) or set(runtime) - set(defaults):
            raise ValueError('invalid runtime settings')
        for key, value in runtime.items():
            if (type(value) is not int or
                    (value < 0 if key in {'preparation_timeout', 'sample_timeout'} else value <= 0)):
                raise ValueError(f'invalid runtime setting {key}: {value!r}')
        condition['runtime'] = defaults | runtime
        prefix = condition.get('input_prefix')
        if prefix is not None and (not isinstance(prefix, list) or len(prefix) != 2
                                   or any(type(value) is not int or value < 1 for value in prefix)):
            raise ValueError('input_prefix must contain positive source and target counts')
    elif 'runtime' in condition or 'input_prefix' in condition:
        raise ValueError('runtime settings apply only to EXP-06')
    parameters = condition.get('parameters', {})
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a table')
    unknown = set(parameters) - set(_DEFAULT_PARAMETERS[system])
    if unknown:
        raise ValueError(f'unknown parameter: {sorted(unknown)[0]}')
    for key, value in parameters.items():
        default = _DEFAULT_PARAMETERS[system][key]
        if isinstance(default, bool):
            valid = isinstance(value, bool)
        elif isinstance(default, int):
            valid = isinstance(value, int) and not isinstance(value, bool) and (value >= 0 if key == 'random_seed' else value > 0)
        else:
            valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            if key == 'del_percentile_frac':
                valid = valid and 0 <= value <= 1
        if not valid:
            raise ValueError(f'invalid parameter {key}: {value!r}')
    if 'alignment_config' not in condition:
        raise ValueError('alignment_config must be specified')
    alignment = load_config(config_path.parent / condition.pop('alignment_config'))
    condition['parameters'] = {**_DEFAULT_PARAMETERS[system], **parameters}
    if system == 'bertalign' and condition['parameters']['max_align'] < 2:
        raise ValueError('max_align must be at least 2')
    if system == 'vecalign' and condition['parameters']['alignment_max_size'] < 2:
        raise ValueError('alignment_max_size must be at least 2')
    condition.setdefault('encoder', 'labse')
    condition['alignment'] = asdict(alignment)
    # Normalize tuples so comparison and persisted JSON have identical types.
    return json.loads(json.dumps(condition))


def compare_effective(left, right):
    """Report leaf values that differ, including missing keys."""
    differences = {}
    def visit(a, b, prefix):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                name = f'{prefix}.{key}' if prefix else key
                if key not in a or key not in b:
                    differences[name] = [a.get(key, '<missing>'), b.get(key, '<missing>')]
                else:
                    visit(a[key], b[key], name)
        elif a != b:
            differences[prefix] = [a, b]
    visit(left, right, '')
    return differences


def effective_toml(config):
    """Serialize the expanded configuration as TOML for inspection and audit."""
    from chainalign_cli.config_io import _toml_value
    lines = []
    def write_table(table, path=()):
        if path:
            lines.append('[' + '.'.join(path) + ']')
        for key, value in table.items():
            if value is not None and not isinstance(value, dict):
                lines.append(f'{key} = {_toml_value(value)}')
        lines.append('')
        for key, value in table.items():
            if isinstance(value, dict):
                write_table(value, (*path, key))
    write_table(config)
    return '\n'.join(lines)


def validate_predictions(predictions, source_count, target_count):
    """Reject malformed, overlapping or out-of-range sentence groups."""
    used_source, used_target = set(), set()
    for left, right in predictions:
        if not left and not right:
            raise ValueError('empty prediction')
        for group, count, used in ((left, source_count, used_source), (right, target_count, used_target)):
            if any(not isinstance(i, Integral) or isinstance(i, bool) or i < 0 or i >= count for i in group):
                raise ValueError('prediction index out of range')
            if tuple(group) != tuple(sorted(set(group))):
                raise ValueError('prediction indices must be unique and ordered')
            if used.intersection(group):
                raise ValueError('sentence index reused in predictions')
            used.update(group)


def load_documents(manifest, corpus):
    tables = tomllib.loads(manifest.read_text())
    if tables.get("schema_version") == 1 and "input_manifest_sha256" in tables:
        return load_kaggle_documents(manifest.parent, corpus)[0]
    table = tables[corpus]
    if "documents_inline" in table:
        return [
            Document(item["id"], tuple(item["source"]), tuple(item["target"]),
                     tuple((tuple(a), tuple(b)) for a, b in item["gold"]))
            for item in table["documents_inline"]
        ]
    loader = {"textberg": load_textberg, "mac_test": load_mac, "opus_books": load_opus}[corpus]
    return loader(Path(table["path"]))


def prepare_document(document, condition, config, encoder):
    source, target = document.source, document.target
    system = condition["system"]
    options = condition.get("parameters", {})
    if system == "sentalign":
        from aligners.sentalign.aligner import prepare_spans as prepare_sentalign
        left = prepare_sentalign(source, options['max_concatenations'], encoder)
        right = prepare_sentalign(target, options['max_concatenations'], encoder)
        return partial(align_prepared, system, source, target, config, left, right,
                       parameters=options, sentalign_python=condition.get('sentalign_python'))
    max_span = (
        options.get("alignment_max_size", 4) if system == "vecalign"
        else options.get("max_align", config.seed.max_total_sentences) - 1
    )
    if condition.get("encoder") == "laser":
        from encoders.laser import prepare_spans as prepare_laser
        laser = {key: condition[key] for key in ("laser_root", "checkpoint", "tokenizer")}
        for key in ("checkpoint_sha256", "tokenizer_sha256"):
            if key in condition:
                laser[key] = condition[key]
        laser["backend"] = condition.get("laser_backend", "official")
        if "laser_python" in condition:
            laser["python_executable"] = condition["laser_python"]
        if "laser_tokenizer_python" in condition:
            laser["tokenizer_python"] = condition["laser_tokenizer_python"]
        left = prepare_laser(source, max_span=max_span, **laser)
        right = prepare_laser(target, max_span=max_span, **laser)
    else:
        left = prepare_spans(source, config, max_span=max_span, encoder=encoder)
        right = prepare_spans(target, config, max_span=max_span, encoder=encoder)
    pad = None
    if system == "vecalign":
        if encoder is None:
            from encoders.laser import prepare_spans as prepare_laser
            pad = prepare_laser(["PAD"], max_span=1, **laser)[1][0]
        else:
            pad = encoder.encode(["PAD"])[0]
    if system == "dtw":
        return partial(run_dtw, source, target, config, left, right)
    return partial(align_prepared, system, source, target, config, left, right,
                   parameters=options, padding_embedding=pad)


def run_dtw(source, target, config, left, right):
    weight = span_weight(source, target, left, right,
                         cosine_exponent=config.seed.cosine_exponent,
                         use_length_prior=config.seed.use_length_prior,
                         length_exponent=config.seed.length_exponent)
    path = full_grid_dtw(len(source), len(target), weight,
                         max_total=config.seed.max_total_sentences,
                         skip_cost=config.extend.skip_cost)
    diagnostics = {'dtw': {'score': path.score, 'steps': [
        {'source_start': i, 'target_start': j, 'source_size': k, 'target_size': l,
         'score': weight(i, j, k, l) if k and l else config.extend.skip_cost}
        for i, j, k, l in path.steps]}}
    pairs = [(tuple(range(i, i + k)), tuple(range(j, j + l))) for i, j, k, l in path.steps]
    return PreparedResult(pairs, diagnostics)


def prepare_runtime(document, condition, config):
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=condition['runtime']['threads'])
    import torch
    torch.set_num_threads(condition['runtime']['threads'])
    # A timed call must use in-memory embeddings in the measurement process.
    condition = {**condition, 'sentalign_python': None}
    return prepare_document(document, condition, config, LabseEncoder(config))


def runtime_resources():
    """Record visible host resources and the inherited address-space limit."""
    import resource
    cpu = Path('/proc/cpuinfo').read_text().splitlines()
    model = next((line.partition(':')[2].strip() for line in cpu
                  if line.startswith('model name')), platform.processor())
    memory = Path('/proc/meminfo').read_text().splitlines()[0].split()
    address_space = resource.getrlimit(resource.RLIMIT_AS)[0]
    cgroup_limit = Path('/sys/fs/cgroup/memory.max')
    cgroup_memory = cgroup_limit.read_text().strip() if cgroup_limit.is_file() else 'max'
    return {
        'cpu_model': model,
        'cpu_count': os.cpu_count(),
        'available_cpu_count': len(os.sched_getaffinity(0)),
        'host_memory_bytes': int(memory[1]) * 1024,
        'address_space_limit_bytes': None if address_space == resource.RLIM_INFINITY else address_space,
        'cgroup_memory_limit_bytes': None if cgroup_memory == 'max' else int(cgroup_memory),
    }


def package_versions():
    packages = {}
    for name in ('numpy', 'sentence-transformers', 'transformers', 'torch'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return packages


def condition_inputs(condition, manifest):
    condition = condition.copy()
    from aligners.chainalign.config import AlignmentConfig, EmbeddingConfig, SeedConfig, ChainConfig, ExtendConfig
    sections = condition.pop('alignment')
    if sections['seed']['resolutions'] is not None:
        sections['seed']['resolutions'] = tuple(tuple(x) for x in sections['seed']['resolutions'])
    config = AlignmentConfig(EmbeddingConfig(**sections['embedding']), SeedConfig(**sections['seed']),
                             ChainConfig(**sections['chain']), ExtendConfig(**sections['extend']))
    docs = load_documents(manifest, condition["corpus"])
    by_id = {doc.id: doc for doc in docs}
    docs = [by_id[item] for item in condition.get("documents", list(by_id))]
    transformations = {}
    if "insertion" in condition:
        docs, transformations = apply_insertion(docs, by_id, condition)
    if "target_order" in condition:
        docs = apply_target_order(docs, condition["target_order"])
    return condition, config, docs, transformations


def run_condition(config_path, manifest, output, embedding_cache=None, *, prepared=None,
                  progress=None, disable_runtime_timeouts=False):
    effective = read_effective(config_path)
    if disable_runtime_timeouts:
        if effective['experiment'] != 'exp06':
            raise ValueError('--disable-runtime-timeouts applies only to EXP-06')
        effective['runtime'] = {
            **effective['runtime'], 'preparation_timeout': 0, 'sample_timeout': 0,
        }
    (output / 'effective.toml').write_text(effective_toml(effective), encoding='utf-8')
    condition, config, docs, transformations = condition_inputs(effective, manifest)
    if condition['experiment'] == 'exp06':
        if embedding_cache is not None or prepared is not None:
            raise ValueError('embedding cache is not supported by the EXP-06 timing protocol')
        return run_timing(docs, condition, config, manifest, output, prepare_runtime, runtime_resources)
    encoder = None if prepared is not None or condition.get("encoder") == "laser" else LabseEncoder(config)
    cache = None
    if embedding_cache is not None:
        if encoder is None:
            raise ValueError('embedding cache is supported only for LaBSE conditions')
        from encoders.cache import CachedSentenceEncoder
        cache = CachedSentenceEncoder(encoder, embedding_cache)
        encoder = cache
    records = []
    for index, doc in enumerate(docs, 1):
        if progress is not None:
            progress(index, len(docs), doc.id)
        align = (prepared(doc, condition, config) if prepared is not None
                 else prepare_document(doc, condition, config, encoder))
        result = align()
        predictions = result.pairs
        diagnostics = {key: value for key, value in result.metadata.items()
                       if key != "stage_seconds"}
        try:
            validate_predictions(predictions, len(doc.source), len(doc.target))
        except ValueError as err:
            raise ValueError(f'invalid prediction in {doc.id}: {err}') from err
        predictions = [(tuple(map(int, a)), tuple(map(int, b))) for a, b in predictions]
        strict = count(doc.gold, predictions)
        lax = count(doc.gold, predictions, lax=True)
        records.append({
            "document": doc.id, "pairs": predictions, "diagnostics": diagnostics,
            "gold": doc.gold, "source_ids": doc.source_ids, "target_ids": doc.target_ids,
            "transformation": transformations.get(doc.id),
            "pair_ids": [([doc.source_ids[i] for i in a], [doc.target_ids[j] for j in b])
                         for a, b in predictions],
            "strict": asdict(strict), "strict_metrics": strict.metrics(),
            "lax": asdict(lax), "lax_metrics": lax.metrics(),
        })
    (output / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
    status = {
        "status": "ok", "configuration": condition, "alignment": asdict(config),
        "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "packages": package_versions(),
    }
    if cache is not None:
        status['embedding_cache'] = cache.report()
        cache.close()
    return status


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "effective", "compare"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--embedding-cache", type=Path,
                        help="reuse deterministic LaBSE vectors from a SQLite cache")
    parser.add_argument("--disable-runtime-timeouts", action="store_true",
                        help="wait for EXP-06 worker responses or EOF without deadlines")
    parser.add_argument("--against", type=Path)
    parser.add_argument("--allow", action="append", default=[])
    args = parser.parse_args(argv)
    if args.command in {'effective', 'compare'}:
        try:
            config = read_effective(args.config)
            if args.command == 'effective':
                print(effective_toml(config), end='')
                return 0
            if args.against is None:
                raise ValueError('compare requires --against')
            differences = compare_effective(config, read_effective(args.against))
            rejected = {k: v for k, v in differences.items() if k not in args.allow}
            print(json.dumps({'differences': differences, 'outside_allowlist': rejected}, ensure_ascii=False, indent=2))
            return 2 if rejected else 0
        except (OSError, ValueError, tomllib.TOMLDecodeError) as err:
            print(err, file=sys.stderr)
            return 2
    if args.manifest is None or args.output_dir is None:
        parser.error('run requires --manifest and --output-dir')
    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except OSError as err:
        print(err, file=sys.stderr)
        return 2
    try:
        status = run_condition(args.config, args.manifest, args.output_dir,
                               embedding_cache=args.embedding_cache,
                               disable_runtime_timeouts=args.disable_runtime_timeouts)
    except Exception as err:
        status = {"status": "error", "type": type(err).__name__, "message": str(err)}
        print(err, file=sys.stderr)
    (args.output_dir / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    return 0 if status["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
