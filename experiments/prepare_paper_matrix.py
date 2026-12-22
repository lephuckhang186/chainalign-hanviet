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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path("configs/experiments")
    audit = []

    def add(exp, name, base, changes, allowed):
        audit.append(write_condition(base, args.output / exp / f"{name}.toml", changes, allowed))

    for experiment in (exp01, exp02, exp03, exp04, exp05):
        experiment.materialize(root, add)
    exp06.materialize(root, add, load_documents)
    (args.output / "effective_differences.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Prepared {len(audit)} conditions")


if __name__ == "__main__":
    main()
