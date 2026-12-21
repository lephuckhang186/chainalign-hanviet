## ADDED Requirements

### Requirement: Sentence-preserving corpus ingestion
The encoder SHALL preserve source order, original IDs and sentence boundaries, with gold links stored outside inference inputs.

#### Scenario: Independent source and target text
- **WHEN** the two sides have different lengths and contain repeated sentence text
- **THEN** both lists retain every sentence and its unique ID

### Requirement: Independently encoded spans
The encoder SHALL encode joined span text with LaBSE at widths one through four, using one row per valid start.

#### Scenario: Short document and overlength handling
- **WHEN** a side contains fewer than four sentences
- **THEN** unavailable resolutions yield empty matrices with the model's embedding dimension
- **AND** overlength inputs trigger an error unless reported truncation was explicitly selected

### Requirement: Validated, reusable artifacts
The encoder SHALL publish complete checksum-verified NPZ and JSON artifacts and reuse a generation only when inference identity matches.

#### Scenario: Damaged cache
- **WHEN** a previously published matrix fails verification
- **THEN** the encoder rebuilds that document and validates the replacement

### Requirement: Reproducible inspection and execution
The CLI SHALL provide inspection, preparation, dataset and artifact validation, inference and encoder benchmarking with provenance and failure status.

#### Scenario: Benchmark discrepancy
- **WHEN** observed counts differ from the paper or benchmark identity is unverified
- **THEN** the output records the discrepancy and retains the upstream inputs
