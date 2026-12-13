# Dataset contract

Text+Berg accepts the official `de/`, `fr/`, `gold/` directories. MAC uses adjudicated `test/Intertext/` XML. OPUS uses the monolingual XML and bilingual XCES downloads with explicit known candidate identifiers. Hán–Việt accepts two independently segmented UTF-8 text files. TXT preserves spaces within each line. Blank lines and empty sides are input errors. Custom XML requires independently established sentence boundaries and a verified schema.

`prepare` writes document and gold JSON separately. The encoder receives Document objects independently of gold. Inspect and validate-dataset report corpus totals, source-file checksums and paper differences.
