"""Verified upstream dataset adapters and corpus statistics."""

from dataclasses import dataclass
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from .model import Document, GoldAlignment, Link, Sentence, UnmappedLink, digest


PAPER_COUNTS = {
    "textberg": dict(documents=7, source_sentences=991, target_sentences=1011,
                     scored_gold=916, null_gold=58),
    "mac": dict(documents=24, source_sentences=4799, target_sentences=6573,
                scored_gold=4345, null_gold=0),
    "opus_books": dict(documents=7, source_sentences=14467, target_sentences=17242,
                       scored_gold=13765, null_gold=0),
}
SOURCES = {
    "textberg": "https://github.com/bfsujason/bertalign/tree/main/text%2Bberg",
    "mac": "https://github.com/bfsujason/mac/tree/main/test/Intertext",
    "opus_books": "https://opus.nlpl.eu/legacy/Books.php",
}
OPUS_SELECTION = {
    "de-en": (
        "Carroll_Lewis-Alice_in_wonderland", "Kafka_Franz-Verwandlung", "Kafka_Franz-Prozess",
    ),
    "en-es": (
        "Carroll_Lewis-Alice_in_wonderland", "Austen_Jane-Sense_and_Sensibility",
        "Defoe_Daniel-Robinson_Crusoe", "Kafka_Franz-Verwandlung",
    ),
}


@dataclass(frozen=True)
class Dataset:
    dataset_id: str
    documents: tuple[Document, ...]
    gold: dict[str, GoldAlignment]
    provenance: dict

    def __post_init__(self) -> None:
        if not self.documents:
            raise ValueError(f"{self.dataset_id}: no document pairs found")
        ids = set()
        for doc in self.documents:
            if doc.dataset_id != self.dataset_id or doc.document_id.casefold() in ids:
                raise ValueError(f"{self.dataset_id}: unexpected or duplicate document {doc.document_id}")
            ids.add(doc.document_id.casefold())
            if doc.document_id in self.gold:
                self.gold[doc.document_id].validate(doc)

    def stats(self) -> dict:
        scored = sum(bool(link.source and link.target) for g in self.gold.values() for link in g.alignments)
        links = sum(len(g.alignments) for g in self.gold.values())
        unmapped = [
            {"document_id": doc, "source_ids": link.source_ids, "target_ids": link.target_ids,
             "reason": link.reason}
            for doc, gold in self.gold.items() for link in gold.unmapped
        ]
        unmapped_scored = sum(bool(link["source_ids"] and link["target_ids"]) for link in unmapped)
        gold_complete = len(self.gold) == len(self.documents)
        observed = {
            "documents": len(self.documents),
            "source_sentences": sum(len(d.source_sentences) for d in self.documents),
            "target_sentences": sum(len(d.target_sentences) for d in self.documents),
            "scored_gold": scored + unmapped_scored if gold_complete else None,
            "null_gold": (links - scored + sum(bool(link["source_ids"]) != bool(link["target_ids"])
                                               for link in unmapped)) if gold_complete else None,
        }
        expected = PAPER_COUNTS.get(self.dataset_id, {})
        difference = {k: observed[k] - value if observed[k] is not None else None
                      for k, value in expected.items()}
        if self.dataset_id == "opus_books":
            status = "candidate_only"
            explanation = "OPUS v1 candidate books. The paper's extraction and reviewed links are unverified."
        elif self.dataset_id == "mac" and difference.get("null_gold") == 49:
            status = "count_discrepancy"
            explanation = "Adjudicated MAC-Test contains 49 null links, excluded from scored gold."
        elif self.dataset_id == "textberg" and difference.get("scored_gold") == -58:
            status = "count_discrepancy"
            explanation = "The release contains 916 raw links including 58 nulls, giving 858 two-sided links."
        elif any(value for value in difference.values()):
            status = "count_discrepancy"
            explanation = "Input differs from paper totals. Check release, split and sentence boundaries."
        elif expected and gold_complete:
            status = "counts_match"
            explanation = "Observed counts match the paper."
        else:
            status = "sentence_counts_only"
            explanation = "Gold was omitted or paper counts are unavailable."
        return {
            "dataset_id": self.dataset_id, "provenance": self.provenance, "observed": observed,
            "expected": expected, "difference": difference, "status": status, "explanation": explanation,
            "gold_mapped_two_sided": scored if gold_complete else None,
            "gold_unmapped": unmapped,
            "documents": [{"id": doc.document_id, "source_language": doc.source_language,
                           "target_language": doc.target_language,
                           "source_sentences": len(doc.source_sentences),
                           "target_sentences": len(doc.target_sentences)}
                          for doc in self.documents],
        }


def _revision(root: Path) -> str:
    # Separate upstream checkouts have their own .git, unlike copied inputs.
    while not (root / ".git").exists() and root.parent != root:
        root = root.parent
    if not (root / ".git").exists():
        return "unverified"
    try:
        remote = subprocess.run(["git", "-C", str(root), "remote", "get-url", "origin"],
                                capture_output=True, text=True, check=True).stdout.strip()
        if re.search(r"bfsujason/(bertalign|mac)(\.git)?/?$", remote, re.I):
            return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return "unverified"


def _provenance(dataset_id: str, root: Path, paths: list[Path], revision: str | None) -> dict:
    hashes = {}
    for path in sorted(set(paths)):
        with path.open("rb") as stream:
            hashes[path.relative_to(root).as_posix()] = file_digest(stream, "sha256").hexdigest()
    return {
        "revision": revision or _revision(root),
        "source": SOURCES.get(dataset_id, "user-supplied"),
        "input_files": hashes,
        "dataset_sha256": digest(hashes),
    }


def _lines(path: Path) -> tuple[Sentence, ...]:
    with path.open(encoding="utf-8-sig") as stream:
        return tuple(Sentence(i, str(i + 1), line.removesuffix("\n")) for i, line in enumerate(stream))


def _xml_sentences(root: ET.Element, *, tokenized: bool) -> tuple[Sentence, ...]:
    if root.tag != "text":
        raise ValueError("Expected XML <text> root")
    rows = []
    for i, element in enumerate(root.iter("s")):
        if tokenized:
            text = " ".join("".join(token.itertext()) for token in element.iter("w"))
            if not text:
                text = "".join(element.itertext()).strip()
        else:
            text = "".join(element.itertext())
        rows.append(Sentence(i, element.attrib["id"], text))
    return tuple(rows)


def _xml_gold(document: Document, group: ET.Element, *, target_first: bool = False) -> GoldAlignment:
    source = {s.original_id: s.index for s in document.source_sentences}
    target = {s.original_id: s.index for s in document.target_sentences}
    links, unmapped = [], []
    for link in group.findall("link"):
        try:
            left, right = link.attrib["xtargets"].split(";")
        except (KeyError, ValueError) as error:
            raise ValueError(f"{document.document_id}: invalid XML gold link {link.attrib}") from error
        if target_first:
            left, right = right, left
        left_ids, right_ids = tuple(left.split()), tuple(right.split())
        if not left_ids and not right_ids:
            unmapped.append(UnmappedLink(left_ids, right_ids, "empty on both sides"))
        elif not set(left_ids) <= source.keys() or not set(right_ids) <= target.keys():
            unmapped.append(UnmappedLink(left_ids, right_ids, "sentence ID absent from upstream XML"))
        else:
            links.append(Link(tuple(source[i] for i in left_ids), tuple(target[i] for i in right_ids)))
    return GoldAlignment(document.document_id, tuple(links), tuple(unmapped))


def load_textberg(root: Path, *, include_gold: bool = True, revision: str | None = None) -> Dataset:
    ids = {path.name for path in (root / "de").iterdir() if path.is_file()}
    fr_ids = {path.name for path in (root / "fr").iterdir() if path.is_file()}
    if ids != fr_ids:
        raise ValueError(f"Text+Berg bilingual filenames differ: {sorted(ids ^ fr_ids)}")
    documents, gold, paths = [], {}, []
    for key in sorted(ids):
        src, tgt = root / "de" / key, root / "fr" / key
        documents.append(Document("textberg", key, "de", "fr", _lines(src), _lines(tgt)))
        paths.extend((src, tgt))
        if include_gold:
            path = root / "gold" / key
            links = []
            for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                try:
                    left, right = line.split(":")
                    indices = (json.loads(left), json.loads(right))
                    if any(not isinstance(item, list) for item in indices):
                        raise ValueError("expected two JSON lists")
                    links.append(Link(tuple(indices[0]), tuple(indices[1])))
                except (ValueError, TypeError) as error:
                    raise ValueError(f"{path}:{i}: invalid gold link") from error
            gold[key] = GoldAlignment(key, tuple(links))
            paths.append(path)
    return Dataset("textberg", tuple(documents), gold, _provenance("textberg", root, paths, revision))


def load_mac(root: Path, *, include_gold: bool = True, revision: str | None = None) -> Dataset:
    directory = root / "test" / "intertext"
    if not directory.is_dir():
        raise ValueError(f"Point --root at the MAC checkout containing test/intertext: {root}")
    src_ids = {p.name.removeprefix("test-anno.").removesuffix("_zh.xml")
               for p in directory.glob("test-anno.*_zh.xml")}
    tgt_ids = {p.name.removeprefix("test-anno.").removesuffix("_en.xml")
               for p in directory.glob("test-anno.*_en.xml") if "_zh." not in p.name}
    if src_ids != tgt_ids:
        raise ValueError(f"MAC chapter filenames differ: {sorted(src_ids ^ tgt_ids)}")
    documents, gold, paths = [], {}, []
    for key in sorted(src_ids):
        src = directory / f"test-anno.{key}_zh.xml"
        tgt = directory / f"test-anno.{key}_en.xml"
        doc = Document("mac", key, "zh", "en",
                       _xml_sentences(ET.parse(src).getroot(), tokenized=False),
                       _xml_sentences(ET.parse(tgt).getroot(), tokenized=False))
        documents.append(doc)
        paths.extend((src, tgt))
        if include_gold:
            path = directory / f"test-anno.{key}_zh.{key}_en.xml"
            group = ET.parse(path).getroot()
            if (group.tag, group.get("fromDoc"), group.get("toDoc")) != ("linkGrp", src.name, tgt.name):
                raise ValueError(f"MAC gold document references do not match {key}")
            # MAC's official converter reads adjudicated xtargets as EN;ZH,
            # even when the filenames in fromDoc/toDoc say ZH/EN.
            gold[key] = _xml_gold(doc, group, target_first=True)
            paths.append(path)
    return Dataset("mac", tuple(documents), gold, _provenance("mac", root, paths, revision))


def _opus_xml(root: Path, name: str, paths: list[Path]) -> ET.Element:
    path = root / "Books" / "xml" / name
    if path.is_file():
        paths.append(path)
        return ET.parse(path).getroot()
    compressed = path.with_suffix(".xml.gz")
    if compressed.is_file():
        paths.append(compressed)
        with gzip.open(compressed) as stream:
            return ET.parse(stream).getroot()
    archive = root / f"{name.split('/')[0]}.zip"
    paths.append(archive)
    with ZipFile(archive) as zip_file, zip_file.open(f"Books/xml/{name}") as stream:
        return ET.parse(stream).getroot()


def load_opus_books(root: Path, *, include_gold: bool = True, revision: str | None = None) -> Dataset:
    documents, gold, paths = [], {}, []
    for pair, books in OPUS_SELECTION.items():
        src_lang, tgt_lang = pair.split("-")
        groups = {}
        if include_gold:
            path = root / f"{pair}.xml.gz"
            paths.append(path)
            with gzip.open(path) as stream:
                for group in ET.parse(stream).getroot().findall("linkGrp"):
                    key = (group.attrib["fromDoc"], group.attrib["toDoc"])
                    if key in groups:
                        raise ValueError(f"Duplicate OPUS link group: {key}")
                    groups[key] = group
        for book in books:
            src, tgt = f"{src_lang}/{book}.xml", f"{tgt_lang}/{book}.xml"
            document_id = f"{pair}-{book}"
            doc = Document("opus_books", document_id, src_lang, tgt_lang,
                           _xml_sentences(_opus_xml(root, src, paths), tokenized=True),
                           _xml_sentences(_opus_xml(root, tgt, paths), tokenized=True))
            documents.append(doc)
            if include_gold:
                key = (src + ".gz", tgt + ".gz")
                if key not in groups:
                    raise ValueError(f"Missing OPUS link group: {key}")
                gold[document_id] = _xml_gold(doc, groups[key])
    return Dataset("opus_books", tuple(documents), gold,
                   _provenance("opus_books", root, paths, revision or "OPUS Books v1 (candidate)"))


def load_han_viet(
    source: Path, target: Path, *, source_language: str = "han", target_language: str = "vi",
    document_id: str = "custom", gold_path: Path | None = None, revision: str | None = None,
) -> Dataset:
    doc = Document("han_viet", document_id, source_language, target_language, _lines(source), _lines(target))
    paths = {"source": source, "target": target}
    gold = {}
    if gold_path is not None:
        data = json.loads(gold_path.read_text(encoding="utf-8"))
        if data.get("index_base") != 0:
            raise ValueError("Custom gold must use zero-based indices")
        links = tuple(Link(tuple(link["source"]), tuple(link["target"])) for link in data["alignments"])
        gold[doc.document_id] = GoldAlignment(data["document_id"], links)
        paths["gold"] = gold_path
    hashes = {}
    for key, path in paths.items():
        with path.open("rb") as stream:
            hashes[key] = file_digest(stream, "sha256").hexdigest()
    return Dataset("han_viet", (doc,), gold,
                   {"revision": revision or "user-supplied", "source": "user-supplied",
                    "input_files": hashes, "dataset_sha256": digest(hashes)})


DATASET_REGISTRY = {"textberg": load_textberg, "mac": load_mac, "opus_books": load_opus_books}
