"""Run and summarize a list of resolved experiment conditions."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

from .runner import read_effective
from .scoring import Counts, micro


def run_matrix(configs, manifest, output):
    """Persist failures alongside successful conditions and continue the matrix."""
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    documents = []
    for config in configs:
        directory = output / config.stem
        command = [sys.executable, "-m", "paper_experiments.runner", "run",
                   "--config", str(config), "--manifest", str(manifest),
                   "--output-dir", str(directory)]
        result = subprocess.run(command, check=False)
        final_path = directory / "status.json"
        status = json.loads(final_path.read_text()) if final_path.is_file() else {}
        row = {"config": str(config), **status, "runner_exitcode": result.returncode}
        if result.returncode:
            row["status"] = status.get("status", "worker_exit")
            if row["status"] == "ok":
                row["status"] = "error"
        else:
            effective = read_effective(config)
            row["experiment"] = effective["experiment"]
            row["system"] = effective["system"]
            row["corpus"] = effective["corpus"]
            records_path = directory / "results.json"
            if records_path.is_file():
                records = json.loads(records_path.read_text())
                for record in records:
                    documents.append({
                        "condition": config.stem,
                        "corpus": effective["corpus"],
                        "system": effective["system"],
                        "document": record["document"],
                        **{f"{metric}_{name}": value
                           for metric in ("strict", "lax")
                           for name, value in record[f"{metric}_metrics"].items()},
                    })
                for metric in ("strict", "lax"):
                    counts = [Counts(**record[metric]) for record in records]
                    if effective["corpus"] == "opus_books":
                        result_metrics = {
                            name: mean([item.metrics()[name] for item in counts])
                            for name in ("precision", "recall", "f1")
                        }
                    else:
                        result_metrics = micro(counts).metrics()
                    row.update({f"{metric}_{name}": value for name, value in result_metrics.items()})
        rows.append(row)
        with (output / "matrix.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    fields = ["config", "status", "runner_exitcode", "exitcode", "experiment", "system", "corpus",
              "strict_precision", "strict_recall", "strict_f1",
              "lax_precision", "lax_recall", "lax_f1", "median_seconds", "successful_samples"]
    with (output / "summary.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if documents:
        with (output / "documents.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, documents[0].keys(), delimiter="\t")
            writer.writeheader()
            writer.writerows(documents)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("configs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if len({config.stem for config in args.configs}) != len(args.configs):
        parser.error("conditions in one matrix must have unique filenames")
    if args.output_dir.exists():
        parser.error("matrix output directory already exists")
    rows = run_matrix(args.configs, args.manifest, args.output_dir)
    return int(any(row["status"] != "ok" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
