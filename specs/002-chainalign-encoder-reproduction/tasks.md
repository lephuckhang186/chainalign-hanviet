# Encoder tasks

## Foundation and baseline datasets

- [ ] T01 (US1–US7) Set up document contracts and package entry point in `src/chainalign_encoder/model.py` and `pyproject.toml`. Verify editable install, index and empty-input tests.
- [ ] T02 (US1, US2) [P] Implement all adapters and corpus statistics in `datasets.py`. Verify genuine Text+Berg, MAC and candidate OPUS counts plus input validation and gold isolation fixtures.

## Span inference and publication

- [ ] T03 (US3, US4) Implement spans in `model.py`, LaBSE and token inspection in `backend.py` after T01. Test every resolution, malformed arrays and overlength policy.
- [ ] T04 (US5, US6) Implement safe storage and cache in `storage.py` after T01 and T03. Test round trip, invalidation, corruption and interruption recovery.
- [ ] T05 (US1–US7) Add `cli.py`, orchestration and encoder-only metrics after T02–T04. Verify all four adapters through the pipeline and validate independent downstream reads.

## Research validation and delivery

- [ ] T06 (US4, US5) Run real LaBSE on CPU and validate exported artifacts and batch consistency in `tests/test_encoder_real.py` after T05.
- [ ] T07 (US4, US7) [P] Run CUDA smoke and CPU/GPU tolerance check after T05 using the same pinned checkpoint.
- [ ] T08 (US1, US7) Run full reproduction on the exact paper benchmarks after T06 and confirm all artifacts. Document discrepancies and blockers.
- [ ] T09 (US1–US7) Add four executable Kaggle/Colab notebooks, README instructions and research evidence after T05. Validate notebook format and publish actual results in `reports/encoder_reproduction.md`.
