"""Check cached and uncached legacy ChainAlign predictions on the CPU fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chainalign.config import AlignmentConfig, ChainConfig, EmbeddingConfig, ExtendConfig, SeedConfig
from chainalign.embedding import LabseEncoder
from encoders.document_cache import DocumentSpanCache, sha256_file
from preproduce_experiment import runner


def make_config(condition):
    sections = condition["alignment"]
    if sections["seed"]["resolutions"] is not None:
        sections = {**sections, "seed": {
            **sections["seed"],
            "resolutions": tuple(tuple(item) for item in sections["seed"]["resolutions"]),
        }}
    return AlignmentConfig(
        EmbeddingConfig(**sections["embedding"]),
        SeedConfig(**sections["seed"]),
        ChainConfig(**sections["chain"]),
        ExtendConfig(**sections["extend"]),
    )


def result_metrics(document, pairs):
    strict = runner.count(document.gold, pairs)
    lax = runner.count(document.gold, pairs, lax=True)
    return {"strict": strict.metrics(), "strict_counts": strict.__dict__,
            "lax": lax.metrics(), "lax_counts": lax.__dict__}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("configs/experiments/p0/exp01/chainalign.toml"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("tests/fixtures/paper_experiments/manifest.toml"))
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    condition = runner.read_effective(args.config)
    config = make_config(condition)
    document = runner.load_documents(args.manifest, condition["corpus"])[0]
    encoder = LabseEncoder(config)
    manifest_sha = sha256_file(args.manifest)
    cache = DocumentSpanCache(
        args.cache_root,
        manifest_sha256=manifest_sha,
        corpus=condition["corpus"],
        document_id=document.id,
        source_texts=document.source,
        target_texts=document.target,
        encoder=encoder.metadata(),
    )

    uncached = runner.prepare_document(document, condition, config, encoder)()
    max_span = config.seed.max_total_sentences - 1
    stored = cache.load("generic", max_span, document.source, document.target)
    if stored is None:
        source = runner.prepare_spans(document.source, config, max_span=max_span, encoder=encoder)
        target = runner.prepare_spans(document.target, config, max_span=max_span, encoder=encoder)
        store_result = cache.store("generic", max_span, document.source, document.target,
                                   source, target)
        stored = cache.load("generic", max_span, document.source, document.target)
        if stored is None:
            raise SystemExit("cache entry was not readable after it was stored")
    else:
        store_result = {"status": "existing-hit", "cache_key": stored["cache_key"]}

    cached = runner.align_prepared(
        condition["system"], document.source, document.target, config,
        stored["source_embeddings"], stored["target_embeddings"],
        parameters=condition.get("parameters", {}),
    )
    uncached_metrics = result_metrics(document, uncached.pairs)
    cached_metrics = result_metrics(document, cached.pairs)
    accepted = uncached.pairs == cached.pairs and uncached_metrics == cached_metrics
    result = {
        "status": "accepted" if accepted else "rejected",
        "config": str(args.config),
        "effective_config": condition,
        "manifest": str(args.manifest),
        "manifest_sha256": manifest_sha,
        "document": document.id,
        "encoder": encoder.metadata(),
        "max_span": max_span,
        "uncached_pairs": uncached.pairs,
        "cached_pairs": cached.pairs,
        "uncached_metrics": uncached_metrics,
        "cached_metrics": cached_metrics,
        "pairs_exactly_equal": uncached.pairs == cached.pairs,
        "strict_lax_metrics_exactly_equal": uncached_metrics == cached_metrics,
        "cache_store": store_result,
        "cache_reload": {key: stored[key] for key in
                         ("status", "cache_key", "path", "entry_count", "file_sha256")},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=list) + "\n",
                           encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=list))
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
