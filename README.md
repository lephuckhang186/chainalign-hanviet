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
PYTHONPATH=src .venv/bin/python -m chainalign_cli \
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
PYTHONPATH=src .venv/bin/python -m chainalign_cli --source SOURCE.jsonl --target TARGET.jsonl \
  --config configs/chainalign/parallel.toml --output-dir experiments/outputs/parallel

PYTHONPATH=src .venv/bin/python -m chainalign_cli --source SOURCE.jsonl --target TARGET.jsonl \
  --config configs/chainalign/insertion.toml --output-dir experiments/outputs/insertion

PYTHONPATH=src .venv/bin/python -m chainalign_cli --source SOURCE.jsonl --target TARGET.jsonl \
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
