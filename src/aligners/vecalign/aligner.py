"""Run local coarse-to-fine Vecalign on experiment span embeddings."""

import numpy as np


def align(source, target, source_embeddings, target_embeddings, *, alignment_max_size=4,
          del_percentile_frac=0.2, search_buffer_size=5, max_size_full_dp=300,
          costs_sample_size=20000, num_samps_for_norm=100, random_seed=42, padding_embedding=None):
    from .core import align_packed

    if not source or not target:
        return [(tuple([i]), ()) for i in range(len(source))] + [
            ((), tuple([j])) for j in range(len(target))
        ]

    def pack(embeddings, count):
        width = embeddings[1].shape[1]
        if padding_embedding is None:
            raise ValueError("Vecalign requires the encoder embedding for PAD")
        pad = np.asarray(padding_embedding, dtype=np.float32)
        if pad.shape != (width,) or not np.isfinite(pad).all():
            raise ValueError("invalid PAD embedding")
        packed = np.broadcast_to(pad, (alignment_max_size, count, width)).copy()
        for length in range(1, alignment_max_size + 1):
            if length in embeddings:
                packed[length - 1, length - 1:] = embeddings[length]
        return packed

    return align_packed(
        pack(source_embeddings, len(source)), pack(target_embeddings, len(target)),
        alignment_max_size=alignment_max_size, del_percentile_frac=del_percentile_frac,
        search_buffer_size=search_buffer_size, max_size_full_dp=max_size_full_dp,
        costs_sample_size=costs_sample_size, num_samps_for_norm=num_samps_for_norm,
        random_seed=random_seed,
    )
