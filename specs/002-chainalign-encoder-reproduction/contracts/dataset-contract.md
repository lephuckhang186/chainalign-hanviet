# Dataset contract

Text+Berg accepts the official `de/`, `fr/`, `gold/` directories. MAC uses adjudicated `test/Intertext/` XML. OPUS uses the monolingual XML and bilingual XCES downloads with explicit known candidate identifiers. Hán–Việt accepts two independently segmented UTF-8 text files. TXT preserves spaces within each line. Blank lines and empty sides are input errors. Custom XML requires independently established sentence boundaries and a verified schema.

`prepare` writes a dataset manifest and separate document and gold JSON. `encode --prepared` reads only the manifest and listed documents. Inspect and validate-dataset report corpus totals, source-file checksums and paper differences. Unmappable upstream XML links retain their original references and a reason in gold; validate-dataset returns exit 1 when any remain.
