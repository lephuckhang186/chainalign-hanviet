# Implementation plan

1. Ship the Text+Berg vertical slice through a document model, span generator, LaBSE and atomic NPZ store.
2. Add loaders for adjudicated MAC-Test, the seven OPUS Books v1 candidate pairs and custom line-delimited Hán–Việt. Compare revision-specific counts.
3. Expose the standalone CLI and compose the full path in tests and four notebooks.

## Design

Dataset registry → document → span tables → LaBSE → two NPZ files → validated downstream reader. Gold and source file provenance flow separately to dataset inspection and preparation. Paths are local and network access is limited to explicit dataset acquisition or checkpoint loading. The existing alignment code stays callable using original package entry points.

Use dataclasses, NumPy and the existing optional Sentence Transformers and PyTorch packages, with argparse for CLI. Fix the existing wheel module mapping for the actual src packages. The locked CPU torch environment and an existing CUDA-enabled hosted PyTorch environment are distinct reproducibility targets. Test using deterministic fixtures, parametrized failure cases and gated real CPU/CUDA experiments.

Build cache identity from document digest and effective configuration. Write into an adjacent temporary directory, verify, then publish through a single directory rename. Readers can address immutable generations directly. Interrupted staging is ignored. Corrupt generations are replaced on rerun after validation fails. Each document records its provenance and actual execution context.

## Constitution check

FR-01–03 protect sentence integrity and gold isolation. FR-04–07 cover fidelity and repeatability. FR-08–10 provide explicit operational evidence. The implementation stays in a small package and uses an independent artifact reader. Research decisions and unresolved corpus identity are recorded in research.md.
