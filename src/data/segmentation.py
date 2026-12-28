import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List


# Tách câu tiếng Việt:
# 1. Sau dấu kết thúc (. ! ? …) + khoảng trắng + chữ hoa / dấu mở / dấu gạch liệt kê
# 2. Sau dấu kết thúc kèm dấu đóng ngoặc/nháy (?" !" ." )) + khoảng trắng + chữ hoa / dấu mở / dấu gạch
# 3. Sau dấu kết thúc (. ! ?) + khoảng trắng + mục đánh số dạng '2-', '3- '
# 4. Thiếu khoảng trắng sau dấu kết thúc (không phải '...') trước chữ hoa (VD: 'được.Có', '1).Mùa')
_VI_UPPER = "A-ZĐÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
_VI_OPEN_OR_DASH = r'"“‘(\[\-–—'
VI_SENT_SPLIT_RE = re.compile(
    rf"(?:(?<=[.!?…])\s+(?=[{_VI_UPPER}{_VI_OPEN_OR_DASH}])"
    rf'|(?<=[.!?…]["”’)\]])\s+(?=[{_VI_UPPER}{_VI_OPEN_OR_DASH}])'
    rf"|(?<=[.!?])\s+(?=\d+\s*[-–—])"
    rf"|(?<=[.!?…])(?<!\.\.)(?=[{_VI_UPPER}]))"
)
# Tách câu Hán văn nếu có dấu chấm câu cổ điển; nếu chưa chấm câu thì giữ nguyên đơn vị <span> mộc bản
LZH_SENT_SPLIT_RE = re.compile(r"(?<=[。！？；])")


@dataclass
class SentenceRecord:
    sent_idx: int
    doc_id: str
    lang: str
    variant: str
    text: str
    char_len: int
    parent_segment_id: str
    prov_raw_locator: str


def split_into_sentences(text: str, lang: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if lang == "vi":
        raw_sents = VI_SENT_SPLIT_RE.split(text)
    elif lang == "lzh":
        raw_sents = LZH_SENT_SPLIT_RE.split(text)
    else:
        raise ValueError(f"Unsupported lang: {lang}")
    return [s.strip() for s in raw_sents if s.strip()]


def build_sentence_dataset(clean_tsv: Path, lang: str) -> List[SentenceRecord]:
    sentences: List[SentenceRecord] = []
    with clean_tsv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            parts = split_into_sentences(row["clean_text"], lang=lang)
            for part in parts:
                sentences.append(
                    SentenceRecord(
                        sent_idx=len(sentences),
                        doc_id=row["prov_doc_id"],
                        lang=lang,
                        variant=row["variant"],
                        text=part,
                        char_len=len(part),
                        parent_segment_id=row["segment_id"],
                        prov_raw_locator=row["prov_raw_locator"],
                    )
                )
    return sentences


def export_chainalign_input(
    src_clean_tsv: Path,
    tgt_clean_tsv: Path,
    out_json: Path,
) -> Dict[str, object]:
    """
    Xuất cặp tài liệu (s_0..N-1, t_0..M-1) đúng định dạng đầu vào của ChainAlign,
    kèm thống kê N, M và tỷ lệ ký tự r = sum(|s|) / sum(|t|).
    """
    src_sents = build_sentence_dataset(src_clean_tsv, lang="lzh")
    tgt_sents = build_sentence_dataset(tgt_clean_tsv, lang="vi")

    total_src_chars = sum(s.char_len for s in src_sents)
    total_tgt_chars = max(sum(t.char_len for t in tgt_sents), 1)
    char_ratio_r = round(total_src_chars / total_tgt_chars, 4)

    payload = {
        "doc_id": src_sents[0].doc_id if src_sents else "unknown",
        "N_source_sentences": len(src_sents),
        "M_target_sentences": len(tgt_sents),
        "total_src_chars": total_src_chars,
        "total_tgt_chars": total_tgt_chars,
        "corpus_char_ratio_r": char_ratio_r,
        "source": [asdict(s) for s in src_sents],
        "target": [asdict(t) for t in tgt_sents],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "doc_id": payload["doc_id"],
        "N": len(src_sents),
        "M": len(tgt_sents),
        "char_ratio_r": char_ratio_r,
        "output": str(out_json),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment cleaned TSVs into ChainAlign sentence inputs")
    parser.add_argument("--src-tsv", type=Path, required=True, help="TSV Hán văn sạch")
    parser.add_argument("--tgt-tsv", type=Path, required=True, help="TSV Dịch nghĩa sạch")
    parser.add_argument("--out-json", type=Path, required=True, help="JSON đầu vào cho ChainAlign")
    args = parser.parse_args()

    summary = export_chainalign_input(args.src_tsv, args.tgt_tsv, args.out_json)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
