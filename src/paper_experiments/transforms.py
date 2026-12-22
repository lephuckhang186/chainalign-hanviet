"""Reproducible insertion and document reordering for benchmark experiments."""
from dataclasses import dataclass
import json
import math

from .datasets import Document


@dataclass(frozen=True)
class Insertion:
    document: Document
    old_to_new: tuple[int, ...]
    inserted_positions: tuple[int, ...]
    new_to_old: tuple[int | None, ...]


def insert_sentences(document: Document, donor: tuple[str, ...], fraction: float, position: float) -> Insertion:
    if not 0 <= fraction <= 1 or not 0 <= position <= 1:
        raise ValueError("fraction and position must be between 0 and 1")
    n = len(document.source)
    count = math.floor(fraction * n)
    offset = math.floor(position * n)
    if count > len(donor):
        raise ValueError("donor does not contain enough sentences")
    mapping = tuple(i if i < offset else i + count for i in range(n))
    positions = tuple(range(offset, offset + count))
    source = document.source[:offset] + donor[:count] + document.source[offset:]
    inserted_ids = tuple(json.dumps(["inserted", document.id, i], ensure_ascii=False) for i in range(count))
    if set(inserted_ids) & set(document.source_ids):
        raise ValueError("inserted sentence ID conflicts with an existing ID")
    source_ids = document.source_ids[:offset] + inserted_ids + document.source_ids[offset:]
    new_to_old = tuple(range(offset)) + (None,) * count + tuple(range(offset, n))
    gold = tuple((tuple(mapping[i] for i in a), b) for a, b in document.gold)
    gold += tuple(((i,), ()) for i in positions)
    return Insertion(Document(document.id, source, document.target, gold, source_ids, document.target_ids),
                     mapping, positions, new_to_old)


def reorder_documents(documents: list[Document], target_order: tuple[str, ...]) -> Document:
    by_id = {d.id: d for d in documents}
    if len(by_id) != len(documents) or len(target_order) != len(documents) or set(target_order) != set(by_id):
        raise ValueError("target order must be a permutation of unique document IDs")
    target_offsets = {}
    target = []
    target_ids = []
    for name in target_order:
        target_offsets[name] = len(target)
        target.extend(by_id[name].target)
        target_ids.extend(json.dumps([name, item], ensure_ascii=False) for item in by_id[name].target_ids)
    source = []
    source_ids = []
    gold = []
    for doc in documents:
        source_offset = len(source)
        target_offset = target_offsets[doc.id]
        source.extend(doc.source)
        source_ids.extend(json.dumps([doc.id, item], ensure_ascii=False) for item in doc.source_ids)
        gold.extend((tuple(source_offset + i for i in a), tuple(target_offset + j for j in b)) for a, b in doc.gold)
    return Document("reordered", tuple(source), tuple(target), tuple(gold), tuple(source_ids), tuple(target_ids))
