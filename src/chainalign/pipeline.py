"""End-to-end Seed, Chain, and Extend orchestration."""

from __future__ import annotations

from dataclasses import dataclass
import platform
import time
from typing import Any, Sequence
from importlib.metadata import PackageNotFoundError, version

from .chaining import maximum_weight_chain
from .config import AlignmentConfig
from .embedding import SentenceEncoder, build_span_embeddings
from .extension import extend_chain
from .models import AlignmentPair, AlignmentResult, Sentence
from .seeding import generate_seed_edges


@dataclass(frozen=True)
class PipelineOutcome:
    result: AlignmentResult
    metadata: dict[str, Any]


def align_sentences(
    source_sentences: Sequence[Sentence],
    target_sentences: Sequence[Sentence],
    config: AlignmentConfig,
    encoder: SentenceEncoder | None,
    source_sha256: str,
    target_sha256: str,
    config_path: str,
) -> PipelineOutcome:
    stage_seconds: dict[str, float] = {}
    embedding_started = time.perf_counter()
    if source_sentences and target_sentences:
        if encoder is None:
            raise ValueError("an encoder is required when both input sides contain sentences")
        source_embeddings = build_span_embeddings(
            source_sentences, config.seed.max_total_sentences, encoder
        )
        target_embeddings = build_span_embeddings(
            target_sentences, config.seed.max_total_sentences, encoder
        )
    else:
        source_embeddings = {}
        target_embeddings = {}
    stage_seconds["embedding"] = time.perf_counter() - embedding_started

    return align_from_embeddings(
        source_sentences, target_sentences, config, source_embeddings, target_embeddings,
        source_sha256=source_sha256, target_sha256=target_sha256, config_path=config_path,
        embedding_metadata=encoder.metadata() if encoder else {"model_loaded": False},
        embedding_seconds=stage_seconds["embedding"],
    )


def align_from_embeddings(
    source_sentences: Sequence[Sentence],
    target_sentences: Sequence[Sentence],
    config: AlignmentConfig,
    source_embeddings: dict,
    target_embeddings: dict,
    *,
    source_sha256: str = "",
    target_sha256: str = "",
    config_path: str = "",
    embedding_metadata: dict[str, Any] | None = None,
    embedding_seconds: float = 0.0,
) -> PipelineOutcome:
    """Run the alignment stages with embeddings prepared by the caller."""
    stage_seconds = {"embedding": embedding_seconds}

    seed_started = time.perf_counter()
    edges = generate_seed_edges(
        source_sentences,
        target_sentences,
        source_embeddings,
        target_embeddings,
        config.seed,
    )
    stage_seconds["seed"] = time.perf_counter() - seed_started

    chain_started = time.perf_counter()
    chain = maximum_weight_chain(edges)
    selected_chains = (chain,)
    stage_seconds["chain"] = time.perf_counter() - chain_started

    extend_started = time.perf_counter()
    if config.chain.mode == "single":
        pairs = extend_chain(
            chain.anchors,
            source_sentences,
            target_sentences,
            source_embeddings,
            target_embeddings,
            config.seed.max_total_sentences,
            config.extend.skip_cost,
        )
    else:
        from .multichain import align_multiple_chains

        pairs, selected_chains = align_multiple_chains(
            edges,
            source_sentences,
            target_sentences,
            source_embeddings,
            target_embeddings,
            config,
        )
    stage_seconds["extend"] = time.perf_counter() - extend_started
    _validate_pairs(pairs, len(source_sentences), len(target_sentences))

    used_source = {
        position
        for pair in pairs
        for position in range(pair.source.start, pair.source.end)
    }
    used_target = {
        position
        for pair in pairs
        for position in range(pair.target.start, pair.target.end)
    }
    result = AlignmentResult(
        source_sentences=tuple(source_sentences),
        target_sentences=tuple(target_sentences),
        pairs=tuple(pairs),
        unaligned_source=tuple(
            position for position in range(len(source_sentences)) if position not in used_source
        ),
        unaligned_target=tuple(
            position for position in range(len(target_sentences)) if position not in used_target
        ),
    )
    stage_seconds["total"] = sum(stage_seconds.values())

    seed_counts: dict[str, int] = {}
    for edge in edges:
        key = f"{edge.source.length}:{edge.target.length}"
        seed_counts[key] = seed_counts.get(key, 0) + 1

    metadata: dict[str, Any] = {
        "config_file": config_path,
        "effective_config": _json_config(config),
        "input_sha256": {"source": source_sha256, "target": target_sha256},
        "algorithm_version": "0.1.0",
        "python_version": platform.python_version(),
        "libraries": _library_versions(),
        "embedding": embedding_metadata if embedding_metadata is not None else {"model_loaded": False},
        "counts": {
            "source_sentences": len(source_sentences),
            "target_sentences": len(target_sentences),
            "seed_edges": len(edges),
            "anchors": sum(len(selected.anchors) for selected in selected_chains),
            "pairs": len(pairs),
            "unaligned_source": len(result.unaligned_source),
            "unaligned_target": len(result.unaligned_target),
        },
        "seed_counts_by_resolution": seed_counts,
        "chain_count": sum(bool(chain.anchors) for chain in selected_chains),
        "pair_chain_ids": [pair.chain_id for pair in pairs],
        "chain_score": sum(selected.score for selected in selected_chains),
        "stage_seconds": stage_seconds,
    }
    return PipelineOutcome(result, metadata)


def _validate_pairs(
    pairs: Sequence[AlignmentPair],
    source_count: int,
    target_count: int,
) -> None:
    ordered = sorted(pairs, key=lambda pair: (pair.source.start, pair.target.start))
    if list(pairs) != ordered:
        raise ValueError("alignment pairs must be ordered by source and target position")
    used_source: set[int] = set()
    used_target: set[int] = set()
    for pair in ordered:
        if pair.source.end > source_count or pair.target.end > target_count:
            raise ValueError("alignment pair extends beyond the input sentence sequence")
        source_positions = set(range(pair.source.start, pair.source.end))
        target_positions = set(range(pair.target.start, pair.target.end))
        if used_source & source_positions or used_target & target_positions:
            raise ValueError("alignment pairs must not reuse sentence positions")
        used_source.update(source_positions)
        used_target.update(target_positions)


def _library_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    try:
        versions["numpy"] = version("numpy")
    except PackageNotFoundError:
        pass
    return versions


def _json_config(config: AlignmentConfig) -> dict[str, Any]:
    from .io import effective_config_dict

    return effective_config_dict(config)
