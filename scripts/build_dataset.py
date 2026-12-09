import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import requests

from data.crawler import (
    BASE_INDEX_URL,
    HEADERS,
    crawl_chapter_all_pages,
    merge_parsed_pages,
    parse_menu_tree,
)
from data.segmentation import export_chainalign_input

RAW_ROOT = Path("data/raw/dvsktt")
PROC_ROOT = Path("data/processed")
MANIFEST_PATH = Path("data/manifest.json")


def run_clean(json_path: Path, doc_id: str, lang: str, variant: str, out_tsv: Path, report_json: Path) -> None:
    cmd = [
        sys.executable, "-m", "data.pipeline",
        "--input", str(json_path),
        "--output", str(out_tsv),
        "--report", str(report_json),
        "--doc-id", doc_id,
        "--lang", lang,
        "--variant", variant,
        "--format", "dvsktt_json",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    PROC_ROOT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    idx_resp = session.get(BASE_INDEX_URL, headers=HEADERS, timeout=30)
    idx_resp.raise_for_status()
    idx_resp.encoding = "utf-8"

    leaves = parse_menu_tree(idx_resp.text, BASE_INDEX_URL)
    print(f"Tìm thấy {len(leaves)} mục. Bắt đầu cào & xử lý...")

    manifest_docs = []
    failed = []

    for idx, leaf in enumerate(leaves, start=1):
        safe_slug = str(leaf["slug"]).replace("-", "_").lower()
        doc_id = f"dvsktt_{safe_slug}"
        section_str = " / ".join(leaf["hierarchy"])
        target_dir = RAW_ROOT.joinpath(*leaf["folder_parts"])
        target_dir.mkdir(parents=True, exist_ok=True)
        json_path = target_dir / f"{safe_slug}.json"

        try:
            # 1. Cào (bỏ qua nếu đã có file JSON thô)
            if not json_path.exists():
                parsed_pages, page_prov = crawl_chapter_all_pages(
                    session=session,
                    url=str(leaf["url"]),
                    pages_dir=target_dir / f"{safe_slug}_pages",
                    page_delay=0.3,
                )
                merged_segs, merged_dn = merge_parsed_pages(parsed_pages)
                payload = {
                    "doc_id": doc_id,
                    "slug": leaf["slug"],
                    "title": leaf["title"],
                    "page_title": parsed_pages[0]["page_title"] if parsed_pages else "",
                    "hierarchy": leaf["hierarchy"],
                    "section": section_str,
                    "source_url": str(leaf["url"]),
                    "total_pages_crawled": len(parsed_pages),
                    "pages": page_prov,
                    "segments": merged_segs,
                    "dich_nghia_paragraphs": merged_dn,
                }
                json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                time.sleep(0.8)

            # 2. Clean 2 luồng lzh & vi + Tách câu đầu vào ChainAlign
            lzh_tsv = PROC_ROOT / f"{safe_slug}_lzh.tsv"
            vi_tsv = PROC_ROOT / f"{safe_slug}_dich_nghia.tsv"
            ca_json = PROC_ROOT / f"{safe_slug}_chainalign_input.json"

            run_clean(json_path, doc_id, "lzh", "original", lzh_tsv, PROC_ROOT / f"{safe_slug}_lzh_report.json")
            run_clean(json_path, doc_id, "vi", "dich_nghia", vi_tsv, PROC_ROOT / f"{safe_slug}_dich_nghia_report.json")
            seg_summary = export_chainalign_input(lzh_tsv, vi_tsv, ca_json)

            manifest_docs.append({
                "doc_id": doc_id,
                "slug": leaf["slug"],
                "title": leaf["title"],
                "section": section_str,
                "source_url": str(leaf["url"]),
                "raw_json_path": str(json_path),
                "raw_json_sha256": hashlib.sha256(json_path.read_bytes()).hexdigest(),
                "chainalign_input_path": str(ca_json),
                "N_lzh": seg_summary["N"],
                "M_vi": seg_summary["M"],
                "char_ratio_r": seg_summary["char_ratio_r"],
            })
            print(f"[{idx:02d}/{len(leaves)}] OK {doc_id} | N={seg_summary['N']}, M={seg_summary['M']}, r={seg_summary['char_ratio_r']}")
        except Exception as exc:
            failed.append({"doc_id": doc_id, "url": str(leaf["url"]), "error": str(exc)})
            print(f"[{idx:02d}/{len(leaves)}] FAIL {doc_id}: {exc}")

    MANIFEST_PATH.write_text(
        json.dumps(
            {
                "source": "Vietnamese Nôm Preservation Foundation - Đại Việt Sử Ký Toàn Thư",
                "index_url": BASE_INDEX_URL,
                "total_expected": len(leaves),
                "total_processed": len(manifest_docs),
                "failed": failed,
                "documents": manifest_docs,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nHoàn tất: {len(manifest_docs)}/{len(leaves)} bài. Lỗi: {len(failed)}. Manifest -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()