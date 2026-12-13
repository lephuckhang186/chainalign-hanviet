# Encoder tasks

## Foundation and baseline datasets

- [x] T01 (US1–US7) Set up document contracts and package entry point in `src/chainalign_encoder/model.py` and `pyproject.toml`. Verify editable install, index and empty-input tests.
- [x] T02 (US1, US2) [P] Implement all adapters and corpus statistics in `datasets.py`. Verify genuine Text+Berg, MAC and candidate OPUS counts plus input validation and gold isolation fixtures.

## Span inference and publication

- [x] T03 (US3, US4) Implement spans in `model.py`, LaBSE and token inspection in `backend.py` after T01. Test every resolution, malformed arrays and overlength policy.
- [x] T04 (US5, US6) Implement safe storage and cache in `storage.py` after T01 and T03. Test round trip, invalidation, corruption and interruption recovery.
- [x] T05 (US1–US7) Add `cli.py`, orchestration and encoder-only metrics after T02–T04. Verify all four adapters through the pipeline and validate independent downstream reads.

## Research validation and delivery

- [x] T06 (US4, US5) Run real LaBSE on CPU and validate exported artifacts and batch consistency in `tests/test_encoder_real.py` after T05.
- [ ] T07 (US4, US7) [P] Run CUDA smoke and CPU/GPU tolerance check after T05 using the same pinned checkpoint.
- [ ] T08 (US1, US7) Run full reproduction on the exact paper benchmarks after T06 and confirm all artifacts. Document discrepancies and blockers.
- [x] T09 (US1–US7) Add four executable Kaggle/Colab notebooks, README instructions and research evidence after T05. Validate notebook format and publish actual results in `reports/encoder_reproduction.md`.

## Verification evidence

T01–T05 passed the project test suite, genuine corpus inspection and package build. T06 passed the pinned LaBSE CPU integration test and Text+Berg artifact validation. T09 passed format and syntax checks for all four notebooks and local execution of the CPU smoke and Hán–Việt notebooks with dependencies preinstalled. See the execution report for observed counts and run status.

T08 remains open pending the exact OPUS reviewed extract and reconciliation of the Text+Berg scored links.
