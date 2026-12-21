# ChainAlign Encoder Reproduction

**Feature** 002 | **Branch** `100x/chainalign-encoder`

## User scenarios and acceptance

| Story | Priority | Acceptance |
|---|---|---|
| US1 Researcher loads the three benchmarks | P0 | Inspect genuine data, preserve XML IDs and sentence order, report expected and observed counts and document full benchmark identity gaps. |
| US2 Researcher supplies two Hán–Việt files | P1 | Accept independent UTF-8 files with unequal sentence counts and optional separate gold. |
| US3 Researcher builds contiguous spans | P0 | Export four resolutions per side, use half-open positions and preserve sentence IDs and document boundaries. |
| US4 Researcher runs multilingual LaBSE | P0 | Independently encode joined text in batches on CPU or CUDA with 768 finite unit-normalized float32 values and explicit handling of long inputs. |
| US5 Alignment developer loads embeddings | P0 | Recover original sentences, span positions and eight validated matrices without loading weights. |
| US6 Researcher resumes inference | P1 | Verify checksums before reuse and invalidate on content or inference configuration changes. |
| US7 Researcher measures encoder cost | P1 | Report dataset loading, model loading, span generation, token inspection, inference and storage times separately. |

## Requirements

- **FR-01** Read benchmark data according to the verified upstream schemas. Keep gold links in a separate entity and compare corpus counts without altering the input.
- **FR-02** Preserve the ordered, unique IDs and exact logical sentence strings independently on each side. Reject absent or empty sides, whitespace-only sentences and ambiguous IDs with context.
- **FR-03** Span at row `i` and width `k` covers `[i,i+k)`. Join the original sentences with one ASCII space. Widths 1–4 each yield `max(0,N-k+1)` rows.
- **FR-04** Baseline inference uses pretrained LaBSE in eval mode with disabled gradients, float32 and configurable batch size/device/revision. Validate dimensions, finite values and norms.
- **FR-05** Count tokens including special tokens before inference. Default to error on overlength. Opt-in truncation reports side, resolution, document, maximum and affected counts.
- **FR-06** Store eight matrices in two safe NPZs and versioned metadata and sentence mapping JSON. Verify checksums, schema, identity, shape, dtype, row mappings and unit norms on reload.
- **FR-07** Publish whole documents atomically and resume only from verified artifacts keyed by the input texts, IDs and effective encoder settings including model commit, tokenizer fingerprint, preprocessing and runtime libraries.
- **FR-08** Expose inspect, prepare, validate-dataset, encode, encode-custom, validate-artifacts and benchmark. Fail with a nonzero status on incomplete runs and preserve artifacts already published.
- **FR-09** Report corpus counts, provenance and encoder-only timings with cold/warm status, counts, throughput, artifact size and CUDA peak allocation if applicable.
- **FR-10** Provide four self-contained notebooks, fixture tests and opt-in real-model smoke tests. Record CPU, CUDA and full-corpus runs independently.

## Clarifications

- Use pinned public Text+Berg and MAC-Test snapshots. OPUS v1 has identifiable candidate filenames. Its equivalence to the paper's human-reviewed extraction requires additional evidence.
- Preserve published boundaries. TXT receives one-based line IDs as strings and zero-based positions. XML retains upstream IDs. Gold maps to zero-based positions through those IDs and is emitted separately by prepare.
- Use the smallest finite model, tokenizer and position limit, optionally reduced by the researcher. Strict handling is the default.
- Artifacts are serialized. Cache identity also includes content, backend versions and device. Auto picks CUDA when PyTorch exposes it and falls back to CPU. An explicit unavailable CUDA request fails.
- Baseline requires real-model smoke plus fixture and metadata tests. Full reproduction requires validated real inference over every exact benchmark document.

## Exclusions

Anchor extraction, chaining, extension, alignment scoring, OCR, translation and fine-tuning.
