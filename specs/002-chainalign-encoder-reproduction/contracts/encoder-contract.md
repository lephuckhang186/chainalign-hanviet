# Encoder contract

`encode(texts)` returns float32 vectors in input order. `dimension`, `metadata()` and `token_lengths(texts)` expose output dimension, inference identity and pre-truncation token counts. The LaBSE backend pins an immutable checkpoint revision, verifies 768 dimensions and normalizes vectors. Pass source and target independently. Every width receives the already joined text of each contiguous span. Strict token length is the default.
