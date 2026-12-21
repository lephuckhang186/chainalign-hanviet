from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any


@dataclass(frozen=True)
class Provenance:
    doc_id: str
    source_path: str
    source_sha256: str
    source_format: str          # "txt" | "xml" | "tsv" | "nom_interleaved"
    section: str                # VD: "100-Tuc-bien-tu", "Quyển 1"
    raw_locator: str            # VD: "line:42" hoặc "tag:p[p1]"


@dataclass
class SegmentRecord:
    segment_id: str
    lang: str                   # "lzh" | "vi"
    variant: str                # "original" | "phien_am" | "dich_nghia"
    raw_text: str
    clean_text: str
    provenance: Provenance
    footnotes: List[str] = field(default_factory=list)
    rare_chars: List[str] = field(default_factory=list)
    is_duplicate: bool = False

    def to_flat_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        prov = data.pop("provenance")
        for k, v in prov.items():
            data[f"prov_{k}"] = v
        data["footnotes"] = " || ".join(self.footnotes)
        data["rare_chars"] = "".join(self.rare_chars)
        for field_name in ("raw_text", "clean_text", "footnotes"):
            val = data.get(field_name)
            if isinstance(val, str):
                data[field_name] = val.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n")
        return data