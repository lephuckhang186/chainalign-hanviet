"""Encode both sides, then run the shared ChainAlign aligner."""

from __future__ import annotations

import time
from typing import Sequence

from aligners.chainalign.aligner import PipelineOutcome, align_from_embeddings
from aligners.chainalign.config import AlignmentConfig
from aligners.chainalign.models import Sentence
from encoders.sentence import SentenceEncoder, build_span_embeddings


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
