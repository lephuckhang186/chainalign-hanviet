"""Prepare ordered, normalized LaBSE span embeddings for alignment."""

from collections.abc import Sequence

from aligners.chainalign.config import AlignmentConfig
from aligners.chainalign.models import Sentence

from .sentence import LabseEncoder, SentenceEncoder, build_span_embeddings


def prepare_spans(
    texts: Sequence[str],
    config: AlignmentConfig,
    *,
    max_span: int,
    encoder: SentenceEncoder | None = None,
):
    """Encode contiguous spans, keyed by span length and then starting index."""
    if max_span < 1:
        raise ValueError("max_span must be at least one")
    sentences = tuple(Sentence(text, index) for index, text in enumerate(texts))
    if not sentences:
        return {}
    if encoder is None:
        encoder = LabseEncoder(config)
    return build_span_embeddings(sentences, max_span + 1, encoder)
