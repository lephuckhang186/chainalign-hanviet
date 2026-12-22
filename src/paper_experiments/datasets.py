"""Read sentence alignment benchmarks while retaining sentence identities."""
from __future__ import annotations

from ast import literal_eval
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET


BENCHMARK_CORPORA = ("textberg", "mac_test", "opus_books")


@dataclass(frozen=True)
class Document:
    id: str
    source: tuple[str, ...]
    target: tuple[str, ...]
    gold: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    source_ids: tuple[str, ...] = ()
    target_ids: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.source_ids:
            object.__setattr__(self, "source_ids", tuple(str(i) for i in range(len(self.source))))
        if not self.target_ids:
            object.__setattr__(self, "target_ids", tuple(str(i) for i in range(len(self.target))))
        for sentences, ids in ((self.source, self.source_ids), (self.target, self.target_ids)):
            if len(sentences) != len(ids) or len(set(ids)) != len(ids):
                raise ValueError("sentence IDs must be unique and match sentence count")
        for source, target in self.gold:
            if any(i < 0 or i >= len(self.source) for i in source):
                raise ValueError("source alignment index out of range")
            if any(i < 0 or i >= len(self.target) for i in target):
                raise ValueError("target alignment index out of range")


def _xml_sentences(path: Path) -> tuple[list[str], dict[str, int]]:
    root = ET.parse(path).getroot()
    elements = list(root.iter("s"))
    ids = [item.attrib["id"] for item in elements]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate sentence ID in {path}")
    return ["".join(item.itertext()).strip() for item in elements], {key: i for i, key in enumerate(ids)}


def _links(root: ET.Element, source: dict[str, int], target: dict[str, int], *, reverse: bool = False):
    result = []
    for link in root.iter("link"):
        fields = link.attrib["xtargets"].split(";")
        if len(fields) != 2:
            raise ValueError(f"invalid link: {link.attrib}")
        if reverse:
            fields.reverse()
        try:
            result.append((tuple(source[x] for x in fields[0].split()), tuple(target[x] for x in fields[1].split())))
        except KeyError as exc:
            raise ValueError(f"unknown sentence ID {exc} in {link.attrib}") from exc
    return tuple(result)


def load_textberg(root: Path) -> list[Document]:
    docs = []
    for number in range(1, 8):
        name = f"{number:03d}"
        src = tuple((root / "de" / name).read_text(encoding="utf-8-sig").splitlines())
        tgt = tuple((root / "fr" / name).read_text(encoding="utf-8-sig").splitlines())
        gold = []
        for line in (root / "gold" / name).read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            left, right = line.split(":")
            x, y = tuple(literal_eval(left)), tuple(literal_eval(right))
            if not (x or y) or any(i < 0 or i >= len(src) for i in x) or any(i < 0 or i >= len(tgt) for i in y):
                raise ValueError(f"invalid alignment in {name}: {line}")
            gold.append((x, y))
        docs.append(Document(name, src, tgt, tuple(gold)))
    return docs


def load_mac(root: Path) -> list[Document]:
    docs = []
    for i in range(1, 25):
        name = f"{i:03d}"
        path = root / f"test-anno.{name}_zh.{name}_en.xml"
        group = ET.parse(path).getroot()
        src, source_ids = _xml_sentences(root / group.attrib["fromDoc"])
        tgt, target_ids = _xml_sentences(root / group.attrib["toDoc"])
        docs.append(Document(name, tuple(src), tuple(tgt), _links(group, source_ids, target_ids, reverse=True),
                             tuple(source_ids), tuple(target_ids)))
    return docs


def load_opus(root: Path) -> list[Document]:
    wanted = {
        "de-en": ("Alice_in_wonderland", "Kafka_Franz-Prozess", "Kafka_Franz-Verwandlung"),
        "en-es": ("Alice_in_wonderland", "Sense_and_Sensibility", "Robinson_Crusoe", "Kafka_Franz-Verwandlung"),
    }
    docs = []
    for pair, titles in wanted.items():
        groups = list(ET.parse(root / f"{pair}.xml").getroot().iter("linkGrp"))
        for title in titles:
            matches = [g for g in groups if title in g.attrib["fromDoc"]]
            if len(matches) != 1:
                raise ValueError(f"{pair}/{title}: expected exactly one document, got {len(matches)}")
            group = matches[0]
            src, source_ids = _xml_sentences(root / "Books/raw" / group.attrib["fromDoc"].removesuffix(".gz"))
            tgt, target_ids = _xml_sentences(root / "Books/raw" / group.attrib["toDoc"].removesuffix(".gz"))
            docs.append(Document(f"{pair}/{title}", tuple(src), tuple(tgt), _links(group, source_ids, target_ids),
                                 tuple(source_ids), tuple(target_ids)))
    return docs


def audit_corpus(name: str, table: dict) -> dict:
    """Validate a locked snapshot before using it in a benchmark.

    Hash and statistics mismatches fail closed. Paths in the manifest are
    resolved relative to the working directory, like the runner itself.
    """
    from hashlib import sha256

    for filename, expected in table['files'].items():
        path = Path(filename)
        actual = sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'checksum mismatch for {path}: {actual} != {expected}')
    if 'snapshot_archive' in table:
        path = Path(table['snapshot_archive'])
        actual = sha256(path.read_bytes()).hexdigest()
        if actual != table['snapshot_sha256']:
            raise ValueError(f'checksum mismatch for {path}: {actual} != {table["snapshot_sha256"]}')
    loaders = {'textberg': load_textberg, 'mac_test': load_mac, 'opus_books': load_opus}
    documents = loaders[name](Path(table['path']))
    if [doc.id for doc in documents] != table['document_ids']:
        raise ValueError(f'{name}: document IDs or order differ from manifest')
    counts = {
        'documents': len(documents),
        'source_sentences': sum(len(doc.source) for doc in documents),
        'target_sentences': sum(len(doc.target) for doc in documents),
        'gold_pairs': sum(bool(left) and bool(right) for doc in documents for left, right in doc.gold),
        'gold_null': sum(not left or not right for doc in documents for left, right in doc.gold),
    }
    for key, actual in counts.items():
        if actual != table[key]:
            raise ValueError(f'{name}: {key} mismatch: {actual} != {table[key]}')
    return counts
