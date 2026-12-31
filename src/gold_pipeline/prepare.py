"""Chuẩn bị dữ liệu có kẹp phiên âm và cắt chunk đầu vào cho Agent."""

from __future__ import annotations

import argparse
import copy
import math
import re
import sys
from pathlib import Path
from typing import Any

from .common import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_WORK_DIR,
    PROJECT_ROOT,
    append_audit_log,
    format_chunk_id,
    read_json,
    utc_now_iso,
    write_json,
)

SHORT_DOC_MAX_SENTS = 150
LONG_CHUNK_SRC_SIZE = 55
LONG_CHUNK_TGT_BUFFER = 20
TAIL_HOLDBACK_ESTIMATE = 3
_SEG_LOCATOR_RE = re.compile(r"^seg:(\d+)")


def _resolve_manifest_path(raw_path: str, project_root: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else project_root / path


def _find_manifest_doc(manifest: dict[str, Any], doc_id: str) -> dict[str, Any]:
    for entry in manifest.get("documents", []):
        if entry.get("doc_id") == doc_id:
            return entry
    raise KeyError(f"Không tìm thấy doc_id '{doc_id}' trong danh sách documents của manifest.")


def _extract_seg_index(prov_raw_locator: str) -> int | None:
    match = _SEG_LOCATOR_RE.match(prov_raw_locator or "")
    return int(match.group(1)) if match else None


def build_input_with_phien_am(
    chainalign_data: dict[str, Any],
    raw_data: dict[str, Any],
) -> dict[str, Any]:
    """Tạo bản sao chainalign_input giữ nguyên trường gốc và ánh xạ thêm ``phien_am``."""
    payload = copy.deepcopy(chainalign_data)
    segments = raw_data.get("segments", [])

    seg_keys: list[str] = []
    seg_counts: dict[str, int] = {}
    for item in payload.get("source", []):
        locator = str(item.get("prov_raw_locator", ""))
        seg_idx = _extract_seg_index(locator)
        phien_am = ""
        if seg_idx is not None and 1 <= seg_idx <= len(segments):
            phien_am = str(segments[seg_idx - 1].get("phien_am_raw") or "").strip()
        item["phien_am"] = phien_am

        seg_key = f"seg:{seg_idx}" if seg_idx is not None else (
            str(item.get("parent_segment_id") or locator or item.get("sent_idx"))
        )
        seg_keys.append(seg_key)
        seg_counts[seg_key] = seg_counts.get(seg_key, 0) + 1

    for item, seg_key in zip(payload.get("source", []), seg_keys):
        if seg_counts[seg_key] > 1:
            item["shared_seg"] = True

    return payload


def _render_chunk_view(chunk_payload: dict[str, Any]) -> str:
    lines = [
        (
            f"=== DOC: {chunk_payload['doc_id']} | CHUNK: {chunk_payload['chunk_id']} "
            f"| final={chunk_payload['is_final_chunk']} | r={chunk_payload['corpus_char_ratio_r']} ==="
        ),
        f"--- SOURCE ({chunk_payload['src_start']}..{max(chunk_payload['src_end'] - 1, chunk_payload['src_start'])}) ---",
    ]
    for item in chunk_payload["source"]:
        shared_tag = " [shared_seg]" if item.get("shared_seg") else ""
        lines.append(
            f"[{item['sent_idx']}] Hán: {item['text']} | Âm: {item.get('phien_am', '')}{shared_tag}"
        )

    lines.append(
        f"--- TARGET ({chunk_payload['tgt_start']}..{max(chunk_payload['tgt_end'] - 1, chunk_payload['tgt_start'])}) ---"
    )
    for item in chunk_payload["target"]:
        lines.append(f"[{item['sent_idx']}] Việt: {item['text']}")
    lines.append("")
    return "\n".join(lines)


def _compute_chunk_window(
    input_data: dict[str, Any],
    next_src_idx: int,
    next_tgt_idx: int,
) -> tuple[int, int, int, int, int, bool]:
    n_src = int(input_data["N_source_sentences"])
    m_tgt = int(input_data["M_target_sentences"])

    if n_src <= SHORT_DOC_MAX_SENTS and m_tgt <= SHORT_DOC_MAX_SENTS and next_src_idx == 0:
        return 0, n_src, 0, m_tgt, m_tgt, True

    src_start = next_src_idx
    src_end = min(src_start + LONG_CHUNK_SRC_SIZE, n_src)
    tgt_start = next_tgt_idx
    is_final = src_end >= n_src
    if is_final:
        expected_tgt_end = m_tgt
        tgt_end = m_tgt
    else:
        ratio_mn = (m_tgt / n_src) if n_src > 0 else 1.0
        expected_tgt_end = min(m_tgt, tgt_start + math.ceil((src_end - src_start) * ratio_mn))
        tgt_end = min(m_tgt, expected_tgt_end + LONG_CHUNK_TGT_BUFFER)
    return src_start, src_end, tgt_start, tgt_end, expected_tgt_end, is_final


def _estimate_total_chunks(n_src: int, m_tgt: int, current_count: int, is_final: bool, src_end: int) -> int:
    if is_final:
        return current_count
    if n_src <= SHORT_DOC_MAX_SENTS and m_tgt <= SHORT_DOC_MAX_SENTS:
        return 1
    step = max(1, LONG_CHUNK_SRC_SIZE - TAIL_HOLDBACK_ESTIMATE)
    remaining = max(0, n_src - src_end)
    return current_count + math.ceil(remaining / step)


def prepare_document(
    doc_id: str,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    work_dir: Path = DEFAULT_WORK_DIR,
    project_root: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Khởi tạo hoặc cắt chunk tiếp theo cho ``doc_id`` trong ``work_dir``."""
    resolved_root = project_root or (
        manifest_path.resolve().parents[1]
        if manifest_path.parent.name == "data"
        else PROJECT_ROOT
    )
    doc_work_dir = work_dir / doc_id
    input_pa_path = doc_work_dir / "input_with_pa.json"
    state_path = doc_work_dir / "state.json"
    chunks_dir = doc_work_dir / "chunks"

    if force or not state_path.exists() or not input_pa_path.exists():
        manifest = read_json(manifest_path)
        entry = _find_manifest_doc(manifest, doc_id)
        chainalign_rel = entry.get("chainalign_input_path") or entry.get("chainalign_input_json")
        raw_rel = entry.get("raw_json_path") or entry.get("raw_json")
        if not chainalign_rel or not raw_rel:
            raise ValueError(f"Manifest thiếu đường dẫn chainalign_input hoặc raw_json cho {doc_id}.")

        chainalign_data = read_json(_resolve_manifest_path(chainalign_rel, resolved_root))
        raw_data = read_json(_resolve_manifest_path(raw_rel, resolved_root))
        input_data = build_input_with_phien_am(chainalign_data, raw_data)
        write_json(input_pa_path, input_data)

        state: dict[str, Any] = {
            "doc_id": doc_id,
            "status": "prepared",
            "N_source_sentences": input_data["N_source_sentences"],
            "M_target_sentences": input_data["M_target_sentences"],
            "corpus_char_ratio_r": input_data["corpus_char_ratio_r"],
            "total_chunks": 1 if (
                input_data["N_source_sentences"] <= SHORT_DOC_MAX_SENTS
                and input_data["M_target_sentences"] <= SHORT_DOC_MAX_SENTS
            ) else _estimate_total_chunks(
                input_data["N_source_sentences"],
                input_data["M_target_sentences"],
                0,
                False,
                0,
            ),
            "completed_chunks": [],
            "locked_cursor": {"next_src_idx": 0, "next_tgt_idx": 0},
            "chunks": {},
            "updated_at": utc_now_iso(),
        }
        write_json(state_path, state)
        append_audit_log(
            doc_work_dir,
            "prepared",
            {
                "doc_id": doc_id,
                "N_source_sentences": input_data["N_source_sentences"],
                "M_target_sentences": input_data["M_target_sentences"],
            },
        )
    else:
        input_data = read_json(input_pa_path)
        state = read_json(state_path)

    n_src = int(input_data["N_source_sentences"])
    m_tgt = int(input_data["M_target_sentences"])
    cursor = state.get("locked_cursor", {"next_src_idx": 0, "next_tgt_idx": 0})
    next_src = int(cursor.get("next_src_idx", 0))
    next_tgt = int(cursor.get("next_tgt_idx", 0))

    if next_src >= n_src and state.get("chunks"):
        return {
            "doc_id": doc_id,
            "action": "already_complete",
            "chunk_id": None,
            "state": state,
        }

    # Tránh tạo chunk trùng lặp nếu chunk ở cursor hiện tại đang chờ validate.
    existing_chunks = state.get("chunks", {})
    for existing_id, meta in existing_chunks.items():
        if meta.get("src_start") == next_src and meta.get("status") != "validated" and not force:
            return {
                "doc_id": doc_id,
                "action": "pending_validation",
                "chunk_id": existing_id,
                "state": state,
            }

    chunk_index = len(existing_chunks) + 1
    chunk_id = format_chunk_id(chunk_index)
    src_start, src_end, tgt_start, tgt_end, expected_tgt_end, is_final = _compute_chunk_window(
        input_data, next_src, next_tgt
    )

    chunk_payload = {
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "chunk_index": chunk_index,
        "is_final_chunk": is_final,
        "corpus_char_ratio_r": input_data["corpus_char_ratio_r"],
        "N_source_sentences": n_src,
        "M_target_sentences": m_tgt,
        "src_start": src_start,
        "src_end": src_end,
        "tgt_start": tgt_start,
        "tgt_end": tgt_end,
        "expected_tgt_end": expected_tgt_end,
        "source": input_data["source"][src_start:src_end],
        "target": input_data["target"][tgt_start:tgt_end],
    }

    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk_json_path = chunks_dir / f"{chunk_id}.json"
    chunk_view_path = chunks_dir / f"{chunk_id}_view.txt"
    write_json(chunk_json_path, chunk_payload)
    chunk_view_path.write_text(_render_chunk_view(chunk_payload), encoding="utf-8")

    state["chunks"][chunk_id] = {
        "chunk_id": chunk_id,
        "chunk_index": chunk_index,
        "status": "prepared",
        "src_start": src_start,
        "src_end": src_end,
        "tgt_start": tgt_start,
        "tgt_end": tgt_end,
        "expected_tgt_end": expected_tgt_end,
        "is_final_chunk": is_final,
    }
    state["total_chunks"] = _estimate_total_chunks(n_src, m_tgt, chunk_index, is_final, src_end)
    state["status"] = "in_progress"
    state["updated_at"] = utc_now_iso()
    write_json(state_path, state)

    append_audit_log(
        doc_work_dir,
        "chunk_prepared",
        {
            "doc_id": doc_id,
            "chunk_id": chunk_id,
            "src_range": [src_start, src_end],
            "tgt_range": [tgt_start, tgt_end],
            "is_final_chunk": is_final,
        },
    )
    return {
        "doc_id": doc_id,
        "action": "chunk_prepared",
        "chunk_id": chunk_id,
        "chunk_json": str(chunk_json_path),
        "chunk_view": str(chunk_view_path),
        "is_final_chunk": is_final,
        "state": state,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chuẩn bị input_with_pa.json và cắt chunk cho tài liệu.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--doc-id", type=str, help="Mã tài liệu đơn lẻ.")
    group.add_argument("--doc-ids", nargs="+", help="Danh sách nhiều doc_id.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="Khởi tạo lại từ đầu nếu đã tồn tại.")
    args = parser.parse_args(argv)

    doc_ids = [args.doc_id] if args.doc_id else list(args.doc_ids)
    results = []
    for did in doc_ids:
        res = prepare_document(
            did,
            manifest_path=args.manifest,
            work_dir=args.work_dir,
            project_root=args.project_root,
            force=args.force,
        )
        results.append(res)
        print(
            f"[{did}] {res['action']} | chunk={res['chunk_id']} | "
            f"cursor={res['state']['locked_cursor']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

