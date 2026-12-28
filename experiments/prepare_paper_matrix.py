"""Materialize one TOML for each benchmark condition without running models."""
import argparse
import json
import os
from pathlib import Path
import tomllib

from paper_experiments.runner import compare_effective, effective_toml, load_documents, read_effective


from paper_experiments.experiments import exp01, exp02, exp03, exp04, exp05, exp06


def write_condition(base, target, changes, allowed):
    raw = tomllib.loads(base.read_text())
    original = read_effective(base)
    alignment_path = (base.parent / raw["alignment_config"]).resolve()
    raw["alignment_config"] = os.path.relpath(alignment_path, target.parent)
    raw.update(changes)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(effective_toml(raw))
    changes = compare_effective(original, read_effective(target))
    rejected = set(changes) - allowed
    if rejected:
        target.unlink()
        raise ValueError(f"{target}: unexpected differences {sorted(rejected)}")
    return {"condition": str(target), "base": str(base), "differences": changes}


def materialize(output, manifest=Path("data/benchmarks/manifest.toml"), experiments=None):
    output.mkdir(parents=True, exist_ok=False)
    root = Path("configs/experiments")
    audit = []
    modules = {
        "exp01": exp01,
        "exp02": exp02,
        "exp03": exp03,
        "exp04": exp04,
        "exp05": exp05,
    }
    selected = set(experiments) if experiments is not None else set(modules) | {"exp06"}
    unknown = selected - (set(modules) | {"exp06"})
    if unknown:
        raise ValueError(f"unknown experiments: {sorted(unknown)}")

    def add(exp, name, base, changes, allowed):
        audit.append(write_condition(base, output / exp / f"{name}.toml", changes, allowed))

    for name, experiment in modules.items():
        if name in selected:
            experiment.materialize(root, add)
    if "exp06" in selected:
        exp06.materialize(root, add, lambda _, corpus: load_documents(manifest, corpus))
    (output / "effective_differences.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/benchmarks/manifest.toml"))
    args = parser.parse_args()
    print(f"Prepared {len(materialize(args.output, args.manifest))} conditions")


if __name__ == "__main__":
    main()
