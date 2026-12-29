"""Strict and lax alignment scores with separately counted precision and recall."""
from collections import defaultdict
from dataclasses import dataclass

Pair = tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class Counts:
    precision_match: int
    predicted: int
    recall_match: int
    gold: int

    def metrics(self) -> dict[str, float]:
        p = self.precision_match / self.predicted if self.predicted else 0.0
        r = self.recall_match / self.gold if self.gold else 0.0
        return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def _normalize_bilingual_pairs(items):
    return {(tuple(sorted(set(x))), tuple(sorted(set(y)))) for x, y in items if x and y}


def _matches(queries, reference, lax):
    if not lax:
        return len(queries & reference)
    by_source = defaultdict(list)
    for source, target in reference:
        if target:
            target_ids = frozenset(target)
            for index in source:
                by_source[index].append(target_ids)
    return sum(
        pair in reference or (
            bool(pair[1]) and any(
                target_ids.intersection(pair[1])
                for index in pair[0]
                for target_ids in by_source[index]
            )
        )
        for pair in queries
    )


def count(gold, predicted, *, lax: bool = False) -> Counts:
    """Count precision and recall over pairs with sentences on both sides."""
    gold = _normalize_bilingual_pairs(gold)
    predicted = _normalize_bilingual_pairs(predicted)
    return Counts(
        _matches(predicted, gold, lax),
        len(predicted),
        _matches(gold, predicted, lax),
        len(gold),
    )


def micro(results: list[Counts]) -> Counts:
    return Counts(*(sum(getattr(x, name) for x in results) for name in Counts.__dataclass_fields__))


def macro_f1(results: list[Counts]) -> float:
    return sum(x.metrics()["f1"] for x in results) / len(results) if results else 0.0
