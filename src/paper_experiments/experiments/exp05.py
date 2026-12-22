"""Experiment 05: document reordering."""

from ..transforms import reorder_documents


def materialize(root, add):
    order = ["003", "001", "005", "002", "007", "004", "006"]
    documents = [f"{number:03}" for number in range(1, 8)]
    for name in ("individual", "single_reordered", "multi_reordered"):
        changes = {"corpus": "textberg", "documents": documents}
        if name != "individual":
            changes["target_order"] = order
        add("exp05", name, root / "p0/exp05" / f"{name}.toml", changes,
            {"corpus", "documents", "target_order"})


def apply_target_order(docs, target_order):
    return [reorder_documents(docs, tuple(target_order))]
