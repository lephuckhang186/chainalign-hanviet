import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.cleaning import detect_pua_chars, detect_rare_cjk
from data.crawler import (
    BASE_INDEX_URL,
    DECLARED_PAGES_RE,
    GOTO_PAGE_RE,
    HEADERS,
    crawl_chapter_all_pages,
    merge_parsed_pages,
    parse_menu_tree,
    rebuild_raw_json_from_pages,
)
from data.segmentation import VI_SENT_SPLIT_RE, LZH_SENT_SPLIT_RE, export_chainalign_input

RAW_ROOT = Path("data/raw/dvsktt")
PROC_ROOT = Path("data/processed")
DUP_PROC_ROOT = PROC_ROOT / "_duplicates"
MANIFEST_PATH = Path("data/manifest.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_content_sha256(payload: Dict[str, Any]) -> str:
    """Hash nội dung chuẩn hóa (segments + dich_nghia_paragraphs) để phát hiện tài liệu trùng 100%."""
    canonical_obj = {
        "segments": [
            {
                "lzh_raw": (seg.get("lzh_raw") or "").strip(),
                "folio_ref": (seg.get("folio_ref") or "").strip(),
                "phien_am_raw": (seg.get("phien_am_raw") or "").strip(),
            }
            for seg in payload.get("segments", [])
        ],
        "dich_nghia_paragraphs": [
            para.strip() for para in payload.get("dich_nghia_paragraphs", [])
        ],
    }
    encoded = json.dumps(canonical_obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def is_raw_json_complete(json_path: Path) -> bool:
    """Kiểm tra JSON thô dùng schema mới có `pages` đầy đủ, khớp `[X trang]` và `max(GotoPage)+1`."""
    if not json_path.exists():
        return False
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    pages = payload.get("pages")
    total_pages = payload.get("total_pages_crawled")
    if not isinstance(pages, list) or not isinstance(total_pages, int):
        return False
    if total_pages < 1 or total_pages != len(pages):
        return False

    page_title = str(payload.get("page_title") or "")
    m_declared = DECLARED_PAGES_RE.search(page_title)
    if m_declared and total_pages < int(m_declared.group(1)):
        return False

    max_goto = 0
    for pinfo in pages:
        raw_html = Path(pinfo.get("raw_html_path", ""))
        if not raw_html.exists():
            return False
        html_txt = raw_html.read_text(encoding="utf-8", errors="replace")
        gotos = [int(x) for x in GOTO_PAGE_RE.findall(html_txt)]
        if gotos:
            max_goto = max(max_goto, max(gotos))
    if max_goto > total_pages - 1:
        return False

    return True


def run_clean(
    json_path: Path,
    doc_id: str,
    lang: str,
    variant: str,
    out_tsv: Path,
    report_json: Path,
) -> None:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    src_str = str(SRC_DIR)
    env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing_pp}" if existing_pp else src_str
    cmd = [
        sys.executable,
        "-m",
        "data.pipeline",
        "--input",
        str(json_path),
        "--output",
        str(out_tsv),
        "--report",
        str(report_json),
        "--doc-id",
        doc_id,
        "--lang",
        lang,
        "--variant",
        variant,
        "--format",
        "dvsktt_json",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, env=env)


def _archive_duplicate_outputs(safe_slug: str) -> List[str]:
    """Di chuyển mọi tệp đầu ra của mục trùng từ data/processed/ sang data/processed/_duplicates/."""
    DUP_PROC_ROOT.mkdir(parents=True, exist_ok=True)
    moved: List[str] = []
    suffixes = (
        "_lzh.tsv",
        "_dich_nghia.tsv",
        "_chainalign_input.json",
        "_lzh_report.json",
        "_dich_nghia_report.json",
    )
    for sfx in suffixes:
        src = PROC_ROOT / f"{safe_slug}{sfx}"
        dst = DUP_PROC_ROOT / f"{safe_slug}{sfx}"
        if src.exists():
            src.replace(dst)
            moved.append(str(dst))
        elif dst.exists():
            moved.append(str(dst))
    return moved


def _collect_retrieved_dates(raw_paths: List[Path]) -> Dict[str, Any]:
    """Thu thập mốc ngày tải HTML thực tế từ mtime page_000.html (fallback sang JSON thô)."""
    date_set = set()
    for p in raw_paths:
        if not p.exists():
            continue
        target = p
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            pages = payload.get("pages") or []
            if pages:
                first_html = Path(pages[0].get("raw_html_path", ""))
                if first_html.exists():
                    target = first_html
        except (OSError, json.JSONDecodeError):
            pass
        date_set.add(datetime.fromtimestamp(target.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d"))
    dates = sorted(date_set)
    if not dates:
        return {"dates_utc": [], "first_crawl_utc": None, "latest_crawl_utc": None}
    return {
        "dates_utc": dates,
        "first_crawl_utc": dates[0],
        "latest_crawl_utc": dates[-1],
        "note": "Suy ra từ mtime tệp HTML gốc (page_000.html) trên đĩa (không có timestamp gốc trong bản crawl đầu).",
    }


def _load_offline_items() -> List[Dict[str, Any]]:
    """Tải danh sách mục từ data/manifest.json hiện có + toàn bộ JSON thô dưới data/raw/dvsktt/."""
    ordered_paths: List[Path] = []
    seen: set[Path] = set()

    if MANIFEST_PATH.exists():
        old_m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for entry in old_m.get("documents", []):
            p = Path(entry["raw_json_path"])
            if p.exists() and p.resolve() not in seen:
                ordered_paths.append(p)
                seen.add(p.resolve())
        for entry in old_m.get("duplicates", []):
            p = Path(entry.get("raw_json_path", ""))
            if p.exists() and p.resolve() not in seen:
                ordered_paths.append(p)
                seen.add(p.resolve())
        for entry in old_m.get("empty_from_source", []):
            p = Path(entry.get("raw_json_path", ""))
            if p.exists() and p.resolve() not in seen:
                ordered_paths.append(p)
                seen.add(p.resolve())

    for p in sorted(RAW_ROOT.rglob("*.json")):
        if p.resolve() not in seen:
            ordered_paths.append(p)
            seen.add(p.resolve())

    items: List[Dict[str, Any]] = []
    for p in ordered_paths:
        payload = json.loads(p.read_text(encoding="utf-8"))
        items.append(
            {
                "slug": payload["slug"],
                "title": payload["title"],
                "url": payload["source_url"],
                "hierarchy": payload.get("hierarchy", []),
                "section": payload.get("section", ""),
                "json_path": p,
            }
        )
    return items


def build_dataset(offline: bool = False, rebuild_raw: bool = False) -> Dict[str, Any]:
    PROC_ROOT.mkdir(parents=True, exist_ok=True)
    session: Optional[requests.Session] = None
    existing_manifest: Dict[str, Any] = {}
    if MANIFEST_PATH.exists():
        try:
            existing_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_manifest = {}

    if offline:
        items = _load_offline_items()
        mode_note = " + tái dựng JSON thô từ HTML" if rebuild_raw else ""
        print(f"[OFFLINE{mode_note}] Tìm thấy {len(items)} tệp JSON thô dưới {RAW_ROOT}. Bắt đầu xử lý...")
    else:
        session = requests.Session()
        idx_resp = session.get(BASE_INDEX_URL, headers=HEADERS, timeout=30)
        idx_resp.raise_for_status()
        idx_resp.encoding = "utf-8"
        leaves = parse_menu_tree(idx_resp.text, BASE_INDEX_URL)
        items = []
        for leaf in leaves:
            safe_slug = str(leaf["slug"]).replace("-", "_").lower()
            target_dir = RAW_ROOT.joinpath(*leaf["folder_parts"])  # type: ignore[arg-type]
            items.append(
                {
                    "slug": str(leaf["slug"]),
                    "title": str(leaf["title"]),
                    "url": str(leaf["url"]),
                    "hierarchy": leaf["hierarchy"],
                    "section": " / ".join(leaf["hierarchy"]),  # type: ignore[arg-type]
                    "json_path": target_dir / f"{safe_slug}.json",
                }
            )
        print(f"Tìm thấy {len(items)} mục. Bắt đầu cào (nếu thiếu/chưa đủ trang) & xử lý...")

    manifest_docs: List[Dict[str, Any]] = []
    duplicates: List[Dict[str, Any]] = []
    empty_from_source: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []

    seen_content_hashes: Dict[str, str] = {}
    all_raw_paths: List[Path] = []

    total_N = 0
    total_M = 0
    total_src_chars = 0
    total_tgt_chars = 0
    total_footnotes_vi = 0
    corpus_rare_cjk: set[str] = set()
    corpus_pua_unique: set[str] = set()
    corpus_pua_occurrences = 0

    for idx, item in enumerate(items, start=1):
        safe_slug = str(item["slug"]).replace("-", "_").lower()
        doc_id = f"dvsktt_{safe_slug}"
        section_str = str(item["section"])
        json_path: Path = item["json_path"]
        target_dir = json_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1. Cào bù nếu chưa có JSON thô hoặc JSON thô thiếu trang / dùng schema cũ
            if not offline and not is_raw_json_complete(json_path):
                assert session is not None
                parsed_pages, page_prov = crawl_chapter_all_pages(
                    session=session,
                    url=str(item["url"]),
                    pages_dir=target_dir / f"{safe_slug}_pages",
                    page_delay=0.3,
                )
                merged_segs, merged_dn = merge_parsed_pages(parsed_pages)
                payload = {
                    "doc_id": doc_id,
                    "slug": item["slug"],
                    "title": item["title"],
                    "page_title": parsed_pages[0]["page_title"] if parsed_pages else "",
                    "hierarchy": item["hierarchy"],
                    "section": section_str,
                    "source_url": str(item["url"]),
                    "total_pages_crawled": len(parsed_pages),
                    "pages": page_prov,
                    "segments": merged_segs,
                    "dich_nghia_paragraphs": merged_dn,
                }
                json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                time.sleep(0.8)
            else:
                if rebuild_raw:
                    payload, reordered_pages, raw_changed = rebuild_raw_json_from_pages(json_path)
                    if raw_changed:
                        print(
                            f"[{idx:02d}/{len(items)}] FIX-RAW {doc_id}: "
                            f"sắp xếp lại {reordered_pages} trang bị đảo cột folio_ref"
                        )
                else:
                    payload = json.loads(json_path.read_text(encoding="utf-8"))

            all_raw_paths.append(json_path)
            raw_sha = sha256_file(json_path)

            lzh_tsv = PROC_ROOT / f"{safe_slug}_lzh.tsv"
            vi_tsv = PROC_ROOT / f"{safe_slug}_dich_nghia.tsv"
            ca_json = PROC_ROOT / f"{safe_slug}_chainalign_input.json"
            lzh_rep = PROC_ROOT / f"{safe_slug}_lzh_report.json"
            vi_rep = PROC_ROOT / f"{safe_slug}_dich_nghia_report.json"

            # 2. Mục rỗng từ nguồn (VD: dvsktt_51_thieu_de)
            if not payload.get("segments") and not payload.get("dich_nghia_paragraphs"):
                run_clean(json_path, doc_id, "lzh", "original", lzh_tsv, lzh_rep)
                run_clean(json_path, doc_id, "vi", "dich_nghia", vi_tsv, vi_rep)
                empty_from_source.append(
                    {
                        "doc_id": doc_id,
                        "slug": item["slug"],
                        "title": item["title"],
                        "section": section_str,
                        "source_url": str(item["url"]),
                        "raw_json_path": str(json_path),
                        "raw_json_sha256": raw_sha,
                        "total_pages_crawled": payload.get("total_pages_crawled", 0),
                        "lzh_report_path": str(lzh_rep),
                        "lzh_report_sha256": sha256_file(lzh_rep),
                        "dich_nghia_report_path": str(vi_rep),
                        "dich_nghia_report_sha256": sha256_file(vi_rep),
                        "reason": "Trang nguồn không có khối Hán văn (span.hnTextSpaced) và Dịch Quốc Ngữ.",
                    }
                )
                print(f"[{idx:02d}/{len(items)}] EMPTY {doc_id} (ghi nhận vào empty_from_source)")
                continue

            # 3. Phát hiện mục trùng 100% nội dung (segments + dich_nghia_paragraphs)
            content_sha = compute_content_sha256(payload)
            if content_sha in seen_content_hashes:
                canonical_id = seen_content_hashes[content_sha]
                archived_files = _archive_duplicate_outputs(safe_slug)
                duplicates.append(
                    {
                        "doc_id": doc_id,
                        "canonical_doc_id": canonical_id,
                        "slug": item["slug"],
                        "title": item["title"],
                        "section": section_str,
                        "source_url": str(item["url"]),
                        "raw_json_path": str(json_path),
                        "raw_json_sha256": raw_sha,
                        "content_sha256": content_sha,
                        "total_pages_crawled": payload.get("total_pages_crawled", len(payload.get("pages", []))),
                        "archived_processed_files": archived_files,
                        "reason": f"Nội dung segments và dich_nghia_paragraphs trùng 100% với {canonical_id}.",
                    }
                )
                print(f"[{idx:02d}/{len(items)}] DUP  {doc_id} -> {canonical_id} (chuyển output sang _duplicates/)")
                continue

            seen_content_hashes[content_sha] = doc_id

            # 4. Clean 2 luồng lzh & vi + Tách câu đầu vào ChainAlign
            run_clean(json_path, doc_id, "lzh", "original", lzh_tsv, lzh_rep)
            run_clean(json_path, doc_id, "vi", "dich_nghia", vi_tsv, vi_rep)
            seg_summary = export_chainalign_input(lzh_tsv, vi_tsv, ca_json)

            ca_obj = json.loads(ca_json.read_text(encoding="utf-8"))
            vi_rep_obj = json.loads(vi_rep.read_text(encoding="utf-8"))

            total_N += int(ca_obj["N_source_sentences"])
            total_M += int(ca_obj["M_target_sentences"])
            total_src_chars += int(ca_obj["total_src_chars"])
            total_tgt_chars += int(ca_obj["total_tgt_chars"])
            total_footnotes_vi += int(vi_rep_obj["total_footnotes_extracted"])
            for s in ca_obj["source"]:
                corpus_rare_cjk.update(detect_rare_cjk(s["text"]))
                pua_in_sent = detect_pua_chars(s["text"])
                corpus_pua_occurrences += len(pua_in_sent)
                corpus_pua_unique.update(pua_in_sent)

            manifest_docs.append(
                {
                    "doc_id": doc_id,
                    "slug": item["slug"],
                    "title": item["title"],
                    "section": section_str,
                    "source_url": str(item["url"]),
                    "total_pages_crawled": payload.get("total_pages_crawled", len(payload.get("pages", []))),
                    "raw_json_path": str(json_path),
                    "raw_json_sha256": raw_sha,
                    "content_sha256": content_sha,
                    "lzh_tsv_path": str(lzh_tsv),
                    "lzh_tsv_sha256": sha256_file(lzh_tsv),
                    "dich_nghia_tsv_path": str(vi_tsv),
                    "dich_nghia_tsv_sha256": sha256_file(vi_tsv),
                    "chainalign_input_path": str(ca_json),
                    "chainalign_input_sha256": sha256_file(ca_json),
                    "lzh_report_path": str(lzh_rep),
                    "lzh_report_sha256": sha256_file(lzh_rep),
                    "dich_nghia_report_path": str(vi_rep),
                    "dich_nghia_report_sha256": sha256_file(vi_rep),
                    "N_lzh": seg_summary["N"],
                    "M_vi": seg_summary["M"],
                    "char_ratio_r": seg_summary["char_ratio_r"],
                }
            )
            print(
                f"[{idx:02d}/{len(items)}] OK   {doc_id} | pages={payload.get('total_pages_crawled')}, "
                f"N={seg_summary['N']}, M={seg_summary['M']}, r={seg_summary['char_ratio_r']}"
            )
        except Exception as exc:
            failed.append({"doc_id": doc_id, "url": str(item["url"]), "error": str(exc)})
            print(f"[{idx:02d}/{len(items)}] FAIL {doc_id}: {exc}")

    global_r = round(total_src_chars / max(total_tgt_chars, 1), 4)
    manifest_payload = {
        "source": "Vietnamese Nôm Preservation Foundation - Đại Việt Sử Ký Toàn Thư",
        "index_url": BASE_INDEX_URL,
        "license_or_terms": (
            "Chưa xác minh giấy phép tái phân phối; dữ liệu lấy từ trang công khai của Hội Bảo tồn Di sản chữ Nôm "
            "(Bản quyền 1999 - 2026. Hội Bảo Tồn Di Sản Chữ Nôm). Cần kiểm tra điều khoản sử dụng trước khi phát hành lại."
        ),
        "retrieved_at": _collect_retrieved_dates(all_raw_paths),
        "preprocessing_choices": {
            "intra_page_folio_ordering": (
                "Chuẩn hóa thứ tự đoạn Hán văn theo (cột, dòng) trong cùng một tờ mộc bản khi phát hiện "
                "đảo cột nghiêm ngặt (col[i] > col[i+1] trên cùng nhãn folio) trước bước nối câu vắt trang"
            ),
            "unicode_normalization": "NFC",
            "invisible_and_control_chars": "Xóa BOM/ZWSP/soft-hyphen/bidi và toàn bộ category Cc (bao gồm C1 như \\u009d)",
            "footnotes": "Tách bằng FOOTNOTE_RE lưu riêng vào cột footnotes của TSV",
            "dedup_within_doc": "adjacent (trên clean_text mức đoạn)",
            "dedup_cross_doc": "Khử tài liệu trùng 100% nội dung (segments + dich_nghia_paragraphs) theo content_sha256; lưu bản sao tại duplicates và data/processed/_duplicates/",
            "tsv_newline_escaping": "Thoát \\r\\n, \\r, \\n bên trong raw_text/clean_text/footnotes thành chuỗi \\\\n để đảm bảo wc -l == records + 1",
            "vi_sentence_split_regex": VI_SENT_SPLIT_RE.pattern,
            "lzh_sentence_split_regex": LZH_SENT_SPLIT_RE.pattern,
            "rare_cjk_and_pua_policy": "Giữ nguyên văn bản; audit CJK Ext A-J (U+3400-U+4DBF, U+F900-U+FAFF, U+20000-U+3347F) và Unicode PUA (category Co)",
        },
        "splits": {
            "status": "unassigned",
            "dev": None,
            "test": None,
            "random_seed": None,
            "note": "Corpus chỉ là cặp tài liệu chưa gán nhãn căn chỉnh câu; split và random_seed sẽ được cố định khi xây tập gold.",
        },
        "total_expected": len(items),
        "total_processed": len(manifest_docs),
        "totals": {
            "unique_docs": len(manifest_docs),
            "total_N": total_N,
            "total_M": total_M,
            "total_src_chars": total_src_chars,
            "total_tgt_chars": total_tgt_chars,
            "global_r": global_r,
            "total_footnotes_vi": total_footnotes_vi,
            "unique_rare_cjk_corpus": len(corpus_rare_cjk),
            "pua_occurrences_source": corpus_pua_occurrences,
            "pua_unique_source": len(corpus_pua_unique),
        },
        "failed": failed,
        "empty_from_source": empty_from_source,
        "duplicates": duplicates,
        "documents": manifest_docs,
    }
    preserved_splits = existing_manifest.get("splits")
    if isinstance(preserved_splits, dict) and preserved_splits.get("status") == "assigned":
        manifest_payload["splits"] = preserved_splits
    if "gold_dataset" in existing_manifest:
        manifest_payload["gold_dataset"] = existing_manifest["gold_dataset"]

    MANIFEST_PATH.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"\nHoàn tất: {len(manifest_docs)} độc nhất, {len(duplicates)} trùng, "
        f"{len(empty_from_source)} rỗng từ nguồn, {len(failed)} lỗi / {len(items)} mục. "
        f"Manifest -> {MANIFEST_PATH}"
    )
    return manifest_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DVSKTT dataset and manifest")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Chỉ chạy lại pipeline/segmentation/manifest trên JSON thô hiện có, không gọi mạng.",
    )
    parser.add_argument(
        "--rebuild-raw",
        action="store_true",
        help="Tái dựng các tệp JSON thô từ *_pages/*.html (áp dụng chuẩn hóa thứ tự cột folio_ref và nối vắt trang) trước khi clean.",
    )
    args = parser.parse_args()
    build_dataset(offline=args.offline, rebuild_raw=args.rebuild_raw)


if __name__ == "__main__":
    main()
