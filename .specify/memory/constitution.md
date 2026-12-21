# ChainAlign Reproduction Constitution

## Core principles

1. **Paper fidelity.** Preserve independently encoded contiguous multi-resolution spans. Cite the paper and identify implementation choices separately.
2. **Reproducibility.** Record the model and revision, dataset revision and checksum, code commit, dependency versions, hardware, device, inference precision, maximum sequence length, batch size and effective configuration. Record unavailable values explicitly.
3. **No data leakage.** Reserve gold links for integrity checks and evaluation. Pass only plain sentence text and its concatenated spans to inference.
4. **Modular architecture.** Separate dataset loading, span generation, encoder inference, storage and validation through explicit contracts.
5. **Test-first development.** Specify and test ordinary, edge and failure cases. Distinguish fixtures from real-model evidence.
6. **Data integrity.** Preserve sentence boundaries, source order, original IDs and Unicode. Make any input policy explicit and report invalid documents.
7. **Evidence-based reporting.** Record fixture, CPU, GPU and full-corpus evidence independently. Keep blocked criteria open and record discrepancies without changing source data.
8. **Simplicity.** Keep local research workflows executable through a small library and CLI.

## Governance

Review each change against the principles in planning and verification. Record amendments with their date, scope and rationale.

**Version** 1.0.0 | **Ratified** 2026-12-13 | **Last amended** 2026-12-13
