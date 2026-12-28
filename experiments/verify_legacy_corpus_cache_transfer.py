"""Verify downloaded per-document cache files against a corpus manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from encoders.document_cache import sha256_file


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True,
                        help="parent directory containing the corpus cache directory")
    parser.add_argument("--corpus", choices=("mac_test", "textberg", "opus_books"), required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    cache_root = args.cache_root.resolve()
    manifest_path = cache_root / args.corpus / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["corpus"] != args.corpus:
        raise SystemExit("cache corpus does not match the requested corpus")
    dataset_sha = sha256_file(args.dataset_manifest)
    if dataset_sha != manifest["dataset_manifest_sha256"]:
        raise SystemExit("dataset manifest hash differs from the cached source")

    verified_files = 0
    verified_bytes = 0
    for entry in manifest["entries"]:
        for field in ("array_file", "metadata_file"):
            expected = entry[field]
            path = cache_root / expected["path"]
            if not path.is_file():
                raise SystemExit(f"missing cache file: {path}")
            if path.stat().st_size != expected["size_bytes"]:
                raise SystemExit(f"cache file size mismatch: {path}")
            if sha256_file(path) != expected["sha256"]:
                raise SystemExit(f"cache file checksum mismatch: {path}")
            verified_files += 1
            verified_bytes += expected["size_bytes"]
        metadata = json.loads((cache_root / entry["metadata_file"]["path"]).read_text(encoding="utf-8"))
        if metadata["cache_key"] != entry["cache_key"]:
            raise SystemExit("document metadata key differs from the corpus manifest")
        if metadata["entry_count"] != entry["entry_count"]:
            raise SystemExit("document entry count differs from the corpus manifest")

    completed = len(set(manifest["completed_documents"]))
    if completed != manifest["document_count"]:
        raise SystemExit(f"only {completed}/{manifest['document_count']} documents are present")
    actual_entries = sum(entry["entry_count"] for entry in manifest["entries"])
    if actual_entries != manifest["entry_count"]:
        raise SystemExit("corpus entry total differs from document records")

    progress_path = cache_root / manifest["progress_file"]["path"]
    if not progress_path.is_file() or sha256_file(progress_path) != manifest["progress_file"]["sha256"]:
        raise SystemExit("per-document progress file differs from the corpus manifest")
    progress = [json.loads(line) for line in progress_path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    progress_documents = {row["document_id"] for row in progress if row["corpus"] == args.corpus}
    if progress_documents != set(manifest["completed_documents"]):
        raise SystemExit("progress log document set differs from the corpus manifest")

    result = {
        "status": "verified",
        "corpus": args.corpus,
        "cache_path": str(cache_root / args.corpus),
        "dataset_manifest_sha256": dataset_sha,
        "document_count": completed,
        "cache_entry_count": actual_entries,
        "file_count_verified": verified_files,
        "cache_bytes_verified": verified_bytes,
        "corpus_manifest_sha256": sha256_file(manifest_path),
        "progress_file_sha256": manifest["progress_file"]["sha256"],
        "progress_documents": len(progress_documents),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
