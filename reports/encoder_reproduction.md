# ChainAlign encoder reproduction

The standalone package loads benchmark and custom corpora, builds contiguous spans and runs pinned LaBSE. The CLI supports inspection, preparation with separate gold, artifact validation, resume and encoder timing. Four notebooks cover the same research workflows.

## Paper fidelity and implementation choices

The paper specifies LaBSE, direct embeddings of contiguous multi-sentence text, and matrices whose rows correspond to original sentence positions. This implementation exposes all required widths on both sides. It uses strict length checks by default, float32 and L2 normalization, safe NPZ and checksum-verified generations. The pinned Sentence Transformers checkpoint uses an effective 256-token limit. The tokenizer and BERT backbone are configured for up to 512 tokens. See the [paper and source notes](../specs/002-chainalign-encoder-reproduction/research.md).

## Corpus observations

Cells give observed / expected. The two-sided count comes from the raw upstream links, before distinguishing any unmappable link IDs.

| Public input | Documents | Source sentences | Target sentences | Two-sided gold | Null gold |
|---|---:|---:|---:|---:|---:|
| Text+Berg | 7 / 7 | 991 / 991 | 1,011 / 1,011 | 858 / 916 | 58 / 58 |
| MAC-Test | 24 / 24 | 4,799 / 4,799 | 6,573 / 6,573 | 4,345 / 4,345 | 49 / 0 |
| OPUS Books v1 candidates | 7 / 7 | 14,473 / 14,467 | 17,248 / 17,242 | 13,773 / 13,765 | 706 / 0 |

Text+Berg has 916 raw links including 58 nulls. The paper lists 916 scored plus 58 nulls. The public MAC links are ordered English then Chinese. All MAC IDs resolve in this orientation and the 49 null links are excluded from scored totals. Candidate OPUS files have six more sentences on each side and eight more scored links. The inputs also contain three links with both sides empty, retained as unmappable records outside the null count. The exact human-reviewed OPUS extraction remains open.

| Dataset | Verified revision | Digest recorded from local files |
|---|---|---|
| Text+Berg | `681c84f27bb5de0708bb33035abfc0bcac6f5d66` | `e990a29e5e3951fc29c9f8389374f02d05e0b8024f4319e17db9ccbd64d2b79c` |
| MAC-Test | `64858bb9b679e0954326a959931b30860599c6a0` | `0837775582e7f9604ec58a29704c1e87299b7154d9f24f7aeee6d56f6f51f928` |
| OPUS Books v1 | Candidate scope | `30048c89cc7a9c949c582ac732ea7504d1a5b078b58f7a9345e7a6c7a5934340` |

Source snapshots and original licenses are described in the [research notes](../specs/002-chainalign-encoder-reproduction/research.md). The model revision is `836121a0533e5664b21c7aacc5d22951f2b8b25b` under Apache-2.0.

## Measured LaBSE execution

The Windows CPU smoke run encoded Text+Berg document `005`: 36 German sentences, 40 French sentences, 292 span vectors and 918,009 artifact bytes. It used PyTorch `2.15.0+cpu`, Sentence Transformers `5.7.0`, six PyTorch threads and batch size 32. Maximum observed span length was 232 tokens. Zero spans were truncated. All eight matrices passed independent validation. This run used the encoder checkout before its first commit, as recorded in the artifact.

| Stage | Time |
|---|---:|
| Dataset load | 0.093 s |
| Model load | 15.705 s |
| Span generation | 0.001 s |
| Token inspection | 0.034 s |
| Encoding | 30.682 s |
| Artifact writing and verification | 0.059 s |
| End to end | 46.872 s |
| Encoding throughput | 9.52 spans/s |

CPU real-model tests compare individual and batched inference and verify the Chinese, English, classical Hán and Vietnamese samples. No similarity score threshold is used as a quality claim. The timing above measures the encoder workflow. Paper Section 4.7 reports algorithm timing using precomputed embeddings.

The full public Text+Berg encoder run also completed on CPU. It produced 7,924 span vectors across all seven documents. The run used explicit truncation for three spans that exceeded the 256-token limit. The longest span had 284 tokens before truncation. Inference took 479.96 seconds, end-to-end runtime was 513.62 seconds, and the seven generations occupied 24,715,097 bytes. The independent reader verified these seven generations and the earlier single-document smoke generation.

The Hán–Việt CLI smoke test produced 13 vectors from four Hán sentences and two Vietnamese sentences. Its saved matrices passed independent validation. CUDA validation remains open because the official CUDA-enabled PyTorch wheel download ended with a connection reset. Full MAC and OPUS inference remains unverified.

## Reproduce

Run from the repository root after installing the optional model dependencies and obtaining the inputs documented in the [README](../README.md#standalone-chainalign-encoder). The CPU benchmark below uses the local folder from this session.

```bash
python -m pytest -q
chainalign-encoder inspect --dataset textberg --root artifacts/research/bertalign/text+berg --report artifacts/reports/textberg_stats.json
chainalign-encoder inspect --dataset mac --root artifacts/research/mac --report artifacts/reports/mac_stats.json
chainalign-encoder inspect --dataset opus_books --root artifacts/research --report artifacts/reports/opus_books_stats.json
chainalign-encoder benchmark --dataset textberg --root artifacts/research/bertalign/text+berg --document 005 --device cpu --report artifacts/reports/textberg_cpu_005.json
chainalign-encoder benchmark --dataset textberg --root artifacts/research/bertalign/text+berg --device cpu --overlength truncate --report artifacts/reports/textberg_full_cpu.json
chainalign-encoder validate-artifacts --dataset textberg
```

Set `CHAINALIGN_REAL_LABSE=1` and run `python -m pytest -q tests/test_encoder_real.py` to execute the real checkpoint tests. Set `OMP_NUM_THREADS=6` and `MKL_NUM_THREADS=6` to match the CPU measurement. Use a CUDA-enabled PyTorch installation to enable the cross-device comparison.

Local input files, embeddings and JSON run reports are under `artifacts/`. This directory is excluded from Git. The OPUS candidate scope, Text+Berg scored-link discrepancy and classical Hán alignment quality remain open research items.
