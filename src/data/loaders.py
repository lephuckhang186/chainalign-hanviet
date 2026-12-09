import csv
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator, Tuple
import json

from .schema import Provenance

import re

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]")


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_txt(
    path: Path, doc_id: str, section: str = "default"
) -> Iterator[Tuple[str, Provenance]]:
    sha = compute_sha256(path)
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            raw = line.rstrip("\r\n")
            if not raw.strip():
                continue
            prov = Provenance(
                doc_id=doc_id,
                source_path=str(path),
                source_sha256=sha,
                source_format="txt",
                section=section,
                raw_locator=f"line:{idx}",
            )
            yield raw, prov


def load_tsv(
    path: Path, doc_id: str, text_col: str = "text", section_col: str = "section"
) -> Iterator[Tuple[str, Provenance]]:
    sha = compute_sha256(path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for idx, row in enumerate(reader, start=2):  # dòng 1 là header
            raw = (row.get(text_col) or "").strip()
            if not raw:
                continue
            prov = Provenance(
                doc_id=doc_id,
                source_path=str(path),
                source_sha256=sha,
                source_format="tsv",
                section=row.get(section_col) or "default",
                raw_locator=f"row:{idx}",
            )
            yield raw, prov


def load_xml(
    path: Path, doc_id: str, tag: str = "p"
) -> Iterator[Tuple[str, Provenance]]:
    """Đọc file XML (VD: TEI XML), trích xuất toàn bộ text trong thẻ <p> hoặc <s>."""
    sha = compute_sha256(path)
    tree = ET.parse(path)
    root = tree.getroot()
    for idx, elem in enumerate(root.iter(), start=1):
        # Bỏ qua namespace nếu có (VD: {http://www.tei-c.org/ns/1.0}p -> p)
        local_tag = elem.tag.split("}")[-1]
        if local_tag != tag:
            continue
        raw = "".join(elem.itertext()).strip()
        if not raw:
            continue
        sec = elem.attrib.get("section") or elem.attrib.get("n") or "default"
        elem_id = elem.attrib.get("id") or f"idx:{idx}"
        prov = Provenance(
            doc_id=doc_id,
            source_path=str(path),
            source_sha256=sha,
            source_format="xml",
            section=sec,
            raw_locator=f"tag:{tag}[{elem_id}]",
        )
        yield raw, prov

def load_nomfoundation_interleaved(
    path: Path, doc_id: str, target_lang: str, section: str = "default"
) -> Iterator[Tuple[str, Provenance]]:
    """
    Đọc file TXT copy từ Nom Foundation (Hán văn và phiên âm xen kẽ),
    tự động lọc đúng luồng ngôn ngữ ('lzh' hoặc 'vi') và giữ nguyên số dòng gốc.
    """
    sha = compute_sha256(path)
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            raw = line.rstrip("\r\n").strip()
            if not raw:
                continue
            has_cjk = bool(CJK_RE.search(raw))
            if target_lang == "lzh" and not has_cjk:
                continue
            if target_lang == "vi" and has_cjk:
                continue
            prov = Provenance(
                doc_id=doc_id,
                source_path=str(path),
                source_sha256=sha,
                source_format="nom_interleaved",
                section=section,
                raw_locator=f"line:{idx}",
            )
            yield raw, prov

def load_dvsktt_json(
    path: Path, variant: str
) -> Iterator[Tuple[str, Provenance]]:
    """
    Đọc file JSON đã bóc tách từ crawler DVSKTT.
    variant: 'original' (Hán văn), 'phien_am', hoặc 'dich_nghia'.
    """
    sha = compute_sha256(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    doc_id = payload["doc_id"]
    section = payload.get("section", "default")

    if variant in ("original", "phien_am"):
        key = "lzh_raw" if variant == "original" else "phien_am_raw"
        for idx, seg in enumerate(payload.get("segments", []), start=1):
            raw = (seg.get(key) or "").strip()
            if not raw:
                continue
            folio = seg.get("folio_ref", "")
            locator = f"seg:{idx}" + (f"({folio})" if folio else "")
            prov = Provenance(
                doc_id=doc_id,
                source_path=str(path),
                source_sha256=sha,
                source_format="dvsktt_json",
                section=section,
                raw_locator=locator,
            )
            yield raw, prov
    elif variant == "dich_nghia":
        for idx, para in enumerate(payload.get("dich_nghia_paragraphs", []), start=1):
            raw = para.strip()
            if not raw:
                continue
            prov = Provenance(
                doc_id=doc_id,
                source_path=str(path),
                source_sha256=sha,
                source_format="dvsktt_json",
                section=section,
                raw_locator=f"para:{idx}",
            )
            yield raw, prov
    else:
        raise ValueError(f"Unsupported variant: {variant}")