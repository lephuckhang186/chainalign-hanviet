"""Experiment 04: sentence insertion sweeps."""

import tomllib

from ..transforms import insert_sentences


def materialize(root, add):
    for base in sorted((root / "exp04").glob("*.toml")):
        insertion = tomllib.loads(base.read_text())["insertion"]
        for prefix, position in (("quarter", .25), ("middle", .5)):
            for percentage in range(0, 61, 10):
                add("exp04", f"{base.stem}-{prefix}-{percentage:02}", base,
                    {"insertion": {**insertion, "position": position, "fraction": percentage / 100}},
                    {"insertion.position", "insertion.fraction"})


def apply_insertion(docs, by_id, condition):
    transform = condition["insertion"]
    donor = by_id[transform["donor"]].source
    insertions = [
        insert_sentences(doc, donor, transform["fraction"], transform["position"])
        for doc in docs
    ]
    docs = [item.document for item in insertions]
    transformations = {
        item.document.id: {
            "inserted_count": len(item.inserted_positions),
            "inserted_positions": item.inserted_positions,
            "old_to_new": item.old_to_new,
            "new_to_old": item.new_to_old,
        }
        for item in insertions
    }
    return docs, transformations
