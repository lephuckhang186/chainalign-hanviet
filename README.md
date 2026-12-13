# ChainAlign reproduction

This repository implements the Seed, Chain, and Extend stages of ChainAlign for
Chinese–Vietnamese sentence alignment. Algorithm parameters live in independent
TOML files under `configs/chainalign/`. Input and output records follow the
contracts in [`docs/specs/001-reproduce-chainalign/`](docs/specs/001-reproduce-chainalign/).

## Setup

Use Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked --no-install-project
```

This installs the NumPy algorithm core. To run the LaBSE encoder, install the
optional CPU dependencies:

```bash
uv sync --locked --no-install-project --extra labse
```

The model checkpoint is pinned by revision in each configuration. Its first
run downloads the model unless it is already cached. LaBSE is public, so the
adapter disables saved Hugging Face credentials for its download; no Hub login
is needed.

## Run an alignment

The default input is the six-line Hán/phiên âm sample in
`data/test/dvsktt_source.jsonl` and `data/test/dvsktt_target.jsonl`.
Each JSONL line contains `text`, `sentence_id`, `segment_id`, and `raw_locator`.
The older translation sample is retained in files with the `dichnghia` suffix.
Use a new output directory for every run:

```bash
PYTHONPATH=src .venv/bin/python -m chainalign \
  --source data/test/dvsktt_source.jsonl \
  --target data/test/dvsktt_target.jsonl \
  --config configs/chainalign/parallel.toml \
  --output-dir experiments/smoke/outputs/parallel
```

The CLI writes `alignment.json` and `config.effective.toml`. The report records
input hashes, model revision, environment, stage timings, aligned pairs, and
unaligned source and target positions. Generated JSON results and local source
samples are ignored by Git.

To run each starting configuration, use a separate output directory:

```bash
PYTHONPATH=src .venv/bin/python -m chainalign --source SOURCE.jsonl --target TARGET.jsonl \
  --config configs/chainalign/parallel.toml --output-dir experiments/outputs/parallel

PYTHONPATH=src .venv/bin/python -m chainalign --source SOURCE.jsonl --target TARGET.jsonl \
  --config configs/chainalign/insertion.toml --output-dir experiments/outputs/insertion

PYTHONPATH=src .venv/bin/python -m chainalign --source SOURCE.jsonl --target TARGET.jsonl \
  --config configs/chainalign/reordered.toml --output-dir experiments/outputs/reordered
```

## Configurations and experiments

The starter configurations are:

- `configs/chainalign/parallel.toml` — parallel text with a diagonal band and
  skip cost `-0.5`.
- `configs/chainalign/insertion.toml` — insertion/deletion ablation without a
  diagonal band and skip cost `-0.1`.
- `configs/chainalign/reordered.toml` — multi-chain mode for reordered blocks.

Copy a TOML file, change one parameter, and run into a fresh output directory
to keep experiments reproducible. To replay a run, pass its
`config.effective.toml` to `--config` with the same input files and environment.
See [`quickstart.md`](docs/specs/001-reproduce-chainalign/quickstart.md) for the
acceptance cases and the sample-data workflow.

## Tests

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

## Demo notebook

Open [`notebooks/chainalign_demo.ipynb`](notebooks/chainalign_demo.ipynb) with a Jupyter kernel that uses the project `.venv`, then run all cells. It loads the six-line Hán/phiên âm sample, runs the full pipeline, saves a timestamped report, and compares Seed with top-K 10 and top-K 1.

If the `.venv` kernel is not listed in Jupyter, register it with:

```bash
uv pip install --python .venv/bin/python ipykernel
.venv/bin/python -m ipykernel install --user --name chainalign-reproduction --display-name "Python 3 (ChainAlign)"
```



## Standalone ChainAlign encoder

Install the Python 3.12 CPU environment and run the fixture tests.

```bash
uv sync --locked --extra labse
uv pip install pytest
uv run --no-sync python -m pytest -q
uv run --no-sync chainalign-encoder --help
```

For CUDA, use a CUDA-enabled PyTorch environment and `python -m pip install -e ".[labse]"`. Verify `python -c "import torch; print(torch.cuda.is_available())"` before passing `--device cuda`. `auto` uses CUDA when available and CPU otherwise. The first LaBSE run fetches the pinned public checkpoint. `--model-cache` selects a Hugging Face cache directory. The checkpoint's effective Sentence Transformers limit is 256 tokens, including special tokens. Overlength spans fail by default. For a controlled truncation run, pass `--overlength truncate` and compare the recorded counts by document, side and resolution.

### Input releases

| CLI dataset | Input root |
|---|---|
| `textberg` | Bertalign's `text+berg/` at `681c84f27bb5de0708bb33035abfc0bcac6f5d66`, containing `de/`, `fr/` and `gold/` |
| `mac` | MAC checkout at `64858bb9b679e0954326a959931b30860599c6a0`, containing adjudicated `test/Intertext/` |
| `opus_books` | OPUS Books v1 XML archives `de.zip`, `en.zip`, `es.zip` and XCES files `de-en.xml.gz`, `en-es.xml.gz` in one directory |
| Custom Hán–Việt | Two independent UTF-8 text files, one presegmented sentence per line |

Clone [Bertalign](https://github.com/bfsujason/bertalign) and [MAC](https://github.com/bfsujason/mac) into `data/raw/` and check out the revisions above. OPUS archives are available under the [OPUS Books XML downloads](https://opus.nlpl.eu/legacy/Books.php) or at `https://object.pouta.csc.fi/OPUS-Books/v1/xml/<filename>`. Raw file checksums can differ with Git newline settings. The [research notes](specs/002-chainalign-encoder-reproduction/research.md) cover sources, licenses and benchmark discrepancies.

### Inspect, encode and validate

```bash
chainalign-encoder inspect --dataset textberg --root "data/raw/bertalign/text+berg" --report artifacts/reports/textberg.json
chainalign-encoder prepare --dataset mac --root data/raw/mac
chainalign-encoder validate-dataset --dataset opus_books --root data/raw/opus_books
chainalign-encoder benchmark --dataset textberg --root "data/raw/bertalign/text+berg" --document 005 --device cpu --report artifacts/reports/encoder.json
chainalign-encoder encode --dataset mac --prepared artifacts/prepared --device auto
chainalign-encoder encode-custom --source data/raw/han.txt --target data/raw/viet.txt --device auto
chainalign-encoder validate-artifacts --dataset textberg
```

Prefix commands with `uv run --no-sync` when using the uv environment without activation. `validate-dataset` returns exit 1 for unmappable links and emits their original references. Paper count differences appear in the report. `--document` retries one document. Rerunning on the same output root reuses verified generations and rebuilds damaged ones. CPU/GPU and batch changes create separate cache generations. `benchmark` measures the encoder workflow, including cache use. Select a fresh output root for a cold run and repeat against that root for a warm run.

### Read downstream artifacts

Each `artifacts/embeddings/<dataset>/<document>/<cache-key>/` holds two NPZ archives, four matrices per side, plus original sentences and JSON metadata. The model-free reader verifies checksums and returns arrays indexed by integer width.

```python
from pathlib import Path
from chainalign_encoder.storage import load_artifact

bundle = load_artifact(Path("artifacts/embeddings/textberg/005/<cache-key>"))
matrix = bundle.source[2]
first_span_ids = [sentence.original_id for sentence in bundle.document.source_sentences[:2]]
```

Matrix row `i` at width `k` covers sentence indices `[i, i+k)`. Derive algorithm character lengths from the original sentence texts. Gold JSON is produced separately by `prepare`.

### Kaggle and Colab

Open [dataset inspection](notebooks/01_dataset_inspection.ipynb), [LaBSE smoke test](notebooks/02_encoder_smoke_test.ipynb), [benchmark encoding](notebooks/03_encode_benchmarks.ipynb) or [Hán–Việt encoding](notebooks/04_encode_han_viet.ipynb). Set `CHAINALIGN_REPO` to the cloned branch and `CHAINALIGN_DATA_ROOT` to the uploaded input location. The notebooks accept output, device, batch and model cache overrides. The execution evidence and unresolved benchmark questions are recorded in the [encoder report](reports/encoder_reproduction.md).
