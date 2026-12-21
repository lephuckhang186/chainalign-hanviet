# Data model

A Document has dataset/document IDs, source and target languages, and separate ordered tuples of Sentence records. Each Sentence has contiguous zero-based index, original ID and text. Each Span has half-open endpoints and original IDs derived from the slice. Gold is a separate document-keyed sequence of index-list links. One side may be empty in a null link. Provenance records input hashes, revision and source URLs.

Each artifact references one document and two sets of width-indexed matrices. Metadata includes inference settings, token coverage, dataset provenance and runtime. The cache identity hashes canonical JSON containing the document and effective inference contract. See [dataset](contracts/dataset-contract.md), [encoder](contracts/encoder-contract.md) and [artifact](contracts/artifact-contract.md) contracts.
