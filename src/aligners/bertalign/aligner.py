"""Bertalign alignment using the local two-pass DP implementation."""
from .core import align as _align


def align(core, source, target, source_embeddings, target_embeddings, **options):
    """Align prepared embeddings. ``core`` remains for old callers and is ignored."""
    return _align(source, target, source_embeddings, target_embeddings, **options)
