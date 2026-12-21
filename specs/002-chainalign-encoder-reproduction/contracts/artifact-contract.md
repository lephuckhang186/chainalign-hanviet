# Artifact and downstream contract

`<output>/<dataset>/<document>/<cache-key>/` contains `source_embeddings.npz`, `target_embeddings.npz`, `document.json`, `metadata.json`, `checksums.json` and `validation.json`. Generation directories allow different model configurations to coexist. NPZ keys are `k1` to `k4`. Each matrix row `i` at width `k` corresponds to the document slice `[i:i+k]`. Character lengths for Algorithm 2 are sums of the original Python string lengths. Use the validated loader before consuming embeddings. It imports NumPy and does not load a model.
