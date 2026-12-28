import argparse
import csv
import json
from pathlib import Path
from typing import List, Dict, Any

from .cleaning import clean_text, detect_pua_chars, mark_duplicates
from .loaders import load_nomfoundation_interleaved, load_tsv, load_txt, load_xml, load_dvsktt_json
from .schema import SegmentRecord


def run_pipeline(
    input_path: Path,
    output_tsv: Path,
    report_json: Path,
    doc_id: str,
    lang: str,
    fmt: str,
    variant: str = "original",
    section: str = "default",
    dedup_mode: str = "adjacent",
    drop_duplicates: bool = True,
) -> Dict[str, Any]:
    if fmt == "txt":
        raw_iter = load_txt(input_path, doc_id=doc_id, section=section)
    elif fmt == "tsv":
        raw_iter = load_tsv(input_path, doc_id=doc_id)
    elif fmt == "xml":
        raw_iter = load_xml(input_path, doc_id=doc_id)
    elif fmt == "nom_interleaved":
        raw_iter = load_nomfoundation_interleaved(
            input_path, doc_id=doc_id, target_lang=lang, section=section
        )
    elif fmt == "dvsktt_json":
        raw_iter = load_dvsktt_json(input_path, variant=variant)
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    records: List[SegmentRecord] = []
    empty_after_clean = 0

    for idx, (raw, prov) in enumerate(raw_iter, start=1):
        res = clean_text(raw, lang=lang, strip_footnotes=True)
        if not res.clean_text:
            empty_after_clean += 1
            continue
        records.append(
            SegmentRecord(
                segment_id=f"{doc_id}_{lang}_{variant}_{idx:06d}",
                lang=lang,
                variant=variant,
                raw_text=raw,
                clean_text=res.clean_text,
                provenance=prov,
                footnotes=res.footnotes,
                rare_chars=res.rare_chars,
            )
        )

    dup_flags = mark_duplicates([r.clean_text for r in records], mode=dedup_mode)
    for rec, is_dup in zip(records, dup_flags):
        rec.is_duplicate = is_dup

    final_records = [r for r in records if not (drop_duplicates and r.is_duplicate)]

    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    if final_records:
        fieldnames = list(final_records[0].to_flat_dict().keys())
        with output_tsv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for r in final_records:
                writer.writerow(r.to_flat_dict())

    all_rare = sorted({ch for r in final_records for ch in r.rare_chars})
    all_pua_occurrences = [ch for r in final_records for ch in detect_pua_chars(r.clean_text)]
    all_pua_unique = sorted(set(all_pua_occurrences))
    stats = {
        "doc_id": doc_id,
        "lang": lang,
        "variant": variant,
        "input_path": str(input_path),
        "total_loaded": len(records) + empty_after_clean,
        "dropped_empty_after_clean": empty_after_clean,
        "duplicates_detected": sum(dup_flags),
        "total_exported": len(final_records),
        "total_footnotes_extracted": sum(len(r.footnotes) for r in final_records),
        "unique_rare_cjk_count": len(all_rare),
        "unique_rare_cjk_sample": all_rare,
        "pua_char_count": len(all_pua_occurrences),
        "pua_unique_count": len(all_pua_unique),
        "pua_unique_sample": [f"U+{ord(ch):04X}" for ch in all_pua_unique],
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible DVSKTT Preprocessing Pipeline")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--doc-id", type=str, required=True)
    parser.add_argument("--lang", choices=["vi", "lzh"], required=True)
    parser.add_argument("--variant", choices=["original", "phien_am", "dich_nghia"], default="original")
    parser.add_argument("--section", type=str, default="default")
    parser.add_argument("--format", choices=["txt", "tsv", "xml", "nom_interleaved", "dvsktt_json"], required=True)
    parser.add_argument("--dedup-mode", choices=["adjacent", "global"], default="adjacent")
    args = parser.parse_args()

    stats = run_pipeline(
        input_path=args.input,
        output_tsv=args.output,
        report_json=args.report,
        doc_id=args.doc_id,
        lang=args.lang,
        fmt=args.format,
        variant=args.variant,
        section=args.section,
        dedup_mode=args.dedup_mode,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()