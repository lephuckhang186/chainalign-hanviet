"""Check the cross-condition invariants on saved P0 runner output."""
import argparse
import json
from pathlib import Path

from paper_experiments.runner import compare_effective, read_effective


def get(root, condition):
    path = root / condition
    status = json.loads((path / "status.json").read_text())
    if status["status"] != "ok":
        raise ValueError(f"{condition}: {status}")
    return json.loads((path / "results.json").read_text())


def predictions(records):
    return [(item["pairs"], item["strict"], item["lax"]) for item in records]


def check(root):
    configs = Path("configs/experiments/p0")
    base = get(root, "exp01/chainalign")
    for name in ("bertalign", "sentalign", "vecalign-labse", "vecalign-laser"):
        assert get(root, f"exp01/{name}")[0]["gold"] == base[0]["gold"], name

    expected = ("alignment.seed.resolutions", "alignment.seed.cosine_exponent",
                "alignment.seed.use_length_prior")
    ablations = [read_effective(configs / "exp02" / f"a{index}.toml") for index in range(4)]
    for before, after, field in zip(ablations, ablations[1:], expected, strict=False):
        assert set(compare_effective(before, after)) == {field}, field
    assert predictions(get(root, "exp02/a3")) == predictions(base)
    for name in ("chainalign", "dtw"):
        records = get(root, f"exp03/{name}")
        assert records[0]["gold"] == base[0]["gold"], name
    dtw = get(root, "exp03/dtw")[0]["diagnostics"]["dtw"]
    assert abs(sum(step["score"] for step in dtw["steps"]) - dtw["score"]) < 1e-9
    last = dtw["steps"][-1]
    assert last["source_start"] + last["source_size"] == 2
    assert last["target_start"] + last["target_size"] == 1

    quarter = get(root, "exp04/zero-quarter")
    middle = get(root, "exp04/zero-middle")
    assert predictions(quarter) == predictions(middle)
    inserted = get(root, "exp04/insert-middle")[0]
    assert inserted["transformation"]["inserted_count"] == 1
    assert inserted["gold"] == [[[0, 2], [0]], [[1], []]]
    assert inserted["transformation"]["old_to_new"] == [0, 2]

    single = get(root, "exp05-distinct/single_reordered")[0]
    multi = get(root, "exp05-distinct/multi_reordered")[0]
    assert single["gold"] == multi["gold"]
    assert single["target_ids"] == multi["target_ids"]
    assert single["diagnostics"]["chain_count"] == 1
    assert multi["diagnostics"]["chain_count"] == 2
    assert sorted(multi["pairs"]) == sorted(multi["gold"])
    for record in (single, multi):
        per_chain = {}
        for (source, target), chain_id in zip(record["pairs"], record["diagnostics"]["pair_chain_ids"], strict=True):
            if chain_id is not None:
                last_source, last_target = per_chain.get(chain_id, (-1, -1))
                assert min(source) > last_source and min(target) > last_target
                per_chain[chain_id] = (max(source), max(target))
        for side in (0, 1):
            indices = [index for pair in record["pairs"] for index in pair[side]]
            assert len(indices) == len(set(indices))

    print("EXP-01 through EXP-05 cross-condition checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    arguments = parser.parse_args()
    check(arguments.root)


if __name__ == "__main__":
    main()
