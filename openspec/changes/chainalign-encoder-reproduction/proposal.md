# Encoder reproduction proposal

## Why

Researchers need repeatable access to the sentence span embeddings consumed by ChainAlign. A standalone encoder can also prepare independently segmented Hán–Việt texts using the same contract.

## What Changes

- Load and verify source and target sentences and keep gold links in separate records.
- Encode contiguous spans of one through four sentences with pretrained LaBSE on CPU or CUDA.
- Publish validated, resumable embedding artifacts with corpus statistics and encoder timing.
- Provide local and hosted notebook workflows.

## Capabilities

### New Capabilities

- `encoder-reproduction` for dataset ingestion, LaBSE encoding and artifact reuse.

### Modified Capabilities

None.

## Impact

Adds a standalone command and package within the current distribution. Uses the existing optional LaBSE dependencies and publishes versioned NPZ and JSON files.
