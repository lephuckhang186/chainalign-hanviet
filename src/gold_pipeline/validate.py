"""Kiểm tra Hard Errors, gắn Soft Flags và gom cụm cho Critic."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import (
    DEFAULT_WORK_DIR,
    append_audit_log,
    is_valid_int,
    normalize_chunk_id,
    read_json,
    utc_now_iso,
    write_json,
)

VALID_CONFIDENCES = {"high", "medium", "low"}
RATIO_REL_MIN = 0.45
RATIO_REL_MAX = 2.2
CONTEXT_WINDOW = 2
TAIL_HOLDBACK_PAIRS = 3


@dataclass
class ValidationResult:
    """Kết quả kiểm tra một chunk hoặc toàn bài."""

    passed: bool
    hard_errors: list[str]
    warnings: list[str]
    flagged_pairs: list[dict[str, Any]]
    flag_groups: list[dict[str, Any]]
    locked_pair_count: int
    locked_cursor: dict[str, int] | None = None


def _is_consecutive_increasing(indices: list[int]) -> bool:
    return all(indices[i + 1] == indices[i] + 1 for i in range(len(indices) - 1))


def _check_hard_errors(
    draft_data: Any,
    expected_doc_id: str,
    src_start: int,
    src_end: int,
    tgt_start: int,
    tgt_end: int,
    is_final_chunk: bool,
    expected_tgt_end: int | None = None,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(draft_data, dict):
        return ["Schema lỗi: dữ liệu gốc phải là JSON object."], warnings, []

    if "doc_id" in draft_data and draft_data["doc_id"] != expected_doc_id:
        errors.append(
            f"doc_id không khớp: nhận '{draft_data['doc_id']}', mong đợi '{expected_doc_id}'."
        )

    alignments = draft_data.get("alignments")
    if not isinstance(alignments, list):
        return errors + ["Schema lỗi: thiếu danh sách 'alignments'."], warnings, []

    seen_src: set[int] = set()
    seen_tgt: set[int] = set()
    normalized_pairs: list[dict[str, Any]] = []

    for idx, item in enumerate(alignments):
        if not isinstance(item, dict):
            errors.append(f"Cặp #{idx}: phải là JSON object.")
            continue

        src_idx = item.get("src_idx")
        tgt_idx = item.get("tgt_idx")
        confidence = item.get("confidence")

        if not isinstance(src_idx, list) or not all(is_valid_int(x) for x in src_idx):
            errors.append(f"Cặp #{idx}: 'src_idx' phải là danh sách số nguyên không âm.")
            continue
        if not isinstance(tgt_idx, list) or not all(is_valid_int(x) for x in tgt_idx):
            errors.append(f"Cặp #{idx}: 'tgt_idx' phải là danh sách số nguyên không âm.")
            continue
        if not src_idx and not tgt_idx:
            errors.append(f"Cặp #{idx}: không được để trống cả 'src_idx' và 'tgt_idx'.")
            continue
        if confidence not in VALID_CONFIDENCES:
            errors.append(
                f"Cặp #{idx}: 'confidence' không hợp lệ ({confidence!r}), cần thuộc {sorted(VALID_CONFIDENCES)}."
            )

        if src_idx and not _is_consecutive_increasing(src_idx):
            errors.append(f"Cặp #{idx}: 'src_idx'={src_idx} không liên tiếp tăng dần.")
        if tgt_idx and not _is_consecutive_increasing(tgt_idx):
            errors.append(f"Cặp #{idx}: 'tgt_idx'={tgt_idx} không liên tiếp tăng dần.")

        for s in src_idx:
            if not (src_start <= s < src_end):
                errors.append(
                    f"Cặp #{idx}: src_idx {s} vượt biên chunk [{src_start}, {src_end})."
                )
            elif s in seen_src:
                errors.append(f"Cặp #{idx}: trùng lặp src_idx {s}.")
            seen_src.add(s)

        for t in tgt_idx:
            if not (tgt_start <= t < tgt_end):
                errors.append(
                    f"Cặp #{idx}: tgt_idx {t} vượt biên chunk [{tgt_start}, {tgt_end})."
                )
            elif t in seen_tgt:
                errors.append(f"Cặp #{idx}: trùng lặp tgt_idx {t}.")
            seen_tgt.add(t)

        if (
            not is_final_chunk
            and not src_idx
            and tgt_idx
            and expected_tgt_end is not None
            and any(t >= expected_tgt_end for t in tgt_idx)
        ):
            warnings.append(
                f"Cặp #{idx}: gán 0:1 lên vùng đệm đuôi (tgt_idx={tgt_idx}, ngưỡng đệm={expected_tgt_end})."
            )

        normalized_pairs.append(dict(item))

    expected_src = set(range(src_start, src_end))
    missing_src = sorted(expected_src - seen_src)
    if missing_src:
        errors.append(f"Thiếu độ phủ 100% nguồn trong chunk: thiếu src_idx {missing_src}.")

    if is_final_chunk:
        expected_tgt = set(range(tgt_start, tgt_end))
        missing_tgt = sorted(expected_tgt - seen_tgt)
        if missing_tgt:
            errors.append(
                f"Chunk cuối phải phủ đủ đích còn lại: thiếu tgt_idx {missing_tgt}."
            )

    return errors, warnings, normalized_pairs


def _char_len(sent: dict[str, Any]) -> int:
    if "char_len" in sent and isinstance(sent["char_len"], int):
        return sent["char_len"]
    return len(str(sent.get("text", "")))


def _compute_soft_flags(
    pairs: list[dict[str, Any]],
    source_sents: list[dict[str, Any]],
    target_sents: list[dict[str, Any]],
    corpus_r: float,
) -> list[list[str]]:
    flags_per_pair: list[list[str]] = [[] for _ in pairs]

    def add_flag(pair_i: int, name: str) -> None:
        if name not in flags_per_pair[pair_i]:
            flags_per_pair[pair_i].append(name)

    prev_max_src: int | None = None
    prev_src_pair_i: int | None = None
    non_null_sorted: list[tuple[int, int, int, int]] = []  # (src_first, tgt_first, tgt_last, pair_i)

    for i, pair in enumerate(pairs):
        src_idx = pair["src_idx"]
        tgt_idx = pair["tgt_idx"]
        conf = pair.get("confidence", "high")

        if conf != "high":
            add_flag(i, f"confidence:{conf}")

        k, l = len(src_idx), len(tgt_idx)
        if k >= 1 and l >= 1 and (k + l) >= 3:
            add_flag(i, f"mn:{k}:{l}")
            if (k + l) > 5:
                add_flag(i, "large_mn_gt5")

        if k >= 1 and l == 0:
            add_flag(i, "null:1_0")
        elif k == 0 and l >= 1:
            add_flag(i, "null:0_1")

        if k >= 1 and l >= 1 and corpus_r > 0:
            s_chars = sum(_char_len(source_sents[s]) for s in src_idx)
            t_chars = sum(_char_len(target_sents[t]) for t in tgt_idx)
            if t_chars == 0 or s_chars == 0:
                add_flag(i, "length_ratio_outlier")
            else:
                rel = (s_chars / t_chars) / corpus_r
                if rel < RATIO_REL_MIN or rel > RATIO_REL_MAX:
                    add_flag(i, f"length_ratio_outlier({rel:.2f}x)")

        if src_idx:
            if prev_max_src is not None and src_idx[0] < prev_max_src:
                add_flag(i, "order_inversion")
                if prev_src_pair_i is not None:
                    add_flag(prev_src_pair_i, "order_inversion")
            prev_max_src = max(prev_max_src, src_idx[-1]) if prev_max_src is not None else src_idx[-1]
            prev_src_pair_i = i

        if src_idx and tgt_idx:
            non_null_sorted.append((src_idx[0], tgt_idx[0], tgt_idx[-1], i))

    # Phát hiện cắt chéo (crossing) khi sắp xếp theo chỉ số nguồn tăng dần.
    non_null_sorted.sort(key=lambda item: item[0])
    active_max_tgt: list[tuple[int, int]] = []  # (tgt_last, pair_i)
    for _, tgt_first, tgt_last, pair_i in non_null_sorted:
        for prev_tgt_last, prev_pair_i in active_max_tgt:
            if tgt_first < prev_tgt_last:
                add_flag(pair_i, "crossing")
                add_flag(prev_pair_i, "crossing")
        active_max_tgt.append((tgt_last, pair_i))

    return flags_per_pair


def _group_flagged_pairs(
    pairs: list[dict[str, Any]],
    flags_per_pair: list[list[str]],
    prefix: str,
) -> list[dict[str, Any]]:
    flagged_indices = [i for i, fl in enumerate(flags_per_pair) if fl]
    if not flagged_indices:
        return []

    runs: list[list[int]] = [[flagged_indices[0]]]
    for idx in flagged_indices[1:]:
        if idx == runs[-1][-1] + 1:
            runs[-1].append(idx)
        else:
            runs.append([idx])

    groups: list[dict[str, Any]] = []
    for g_num, run in enumerate(runs, start=1):
        start_i, end_i = run[0], run[-1]
        group_id = f"{prefix}_fg_{g_num:03d}"
        ctx_before = [
            {"local_pair_idx": j, **pairs[j]}
            for j in range(max(0, start_i - CONTEXT_WINDOW), start_i)
        ]
        flagged = [
            {"local_pair_idx": j, "soft_flags": flags_per_pair[j], **pairs[j]}
            for j in range(start_i, end_i + 1)
        ]
        ctx_after = [
            {"local_pair_idx": j, **pairs[j]}
            for j in range(end_i + 1, min(len(pairs), end_i + 1 + CONTEXT_WINDOW))
        ]
        src_set = sorted({s for j in range(start_i, end_i + 1) for s in pairs[j]["src_idx"]})
        tgt_set = sorted({t for j in range(start_i, end_i + 1) for t in pairs[j]["tgt_idx"]})
        groups.append(
            {
                "flag_group_id": group_id,
                "start_pair_idx": start_i,
                "end_pair_idx": end_i,
                "src_idx_set": src_set,
                "tgt_idx_set": tgt_set,
                "context_before": ctx_before,
                "flagged_pairs": flagged,
                "context_after": ctx_after,
            }
        )
    return groups


def _render_flags_view(
    doc_id: str,
    scope_id: str,
    flag_groups: list[dict[str, Any]],
    source_sents: list[dict[str, Any]],
    target_sents: list[dict[str, Any]],
) -> str:
    lines = [f"=== CRITIC FLAGS: {doc_id} | {scope_id} | groups={len(flag_groups)} ==="]

    def fmt_pair(tag: str, pair: dict[str, Any]) -> list[str]:
        s_ids = pair["src_idx"]
        t_ids = pair["tgt_idx"]
        han = " / ".join(source_sents[s]["text"] for s in s_ids) or "<NULL>"
        pa = " / ".join(source_sents[s].get("phien_am", "") for s in s_ids) or "<NULL>"
        vi = " / ".join(target_sents[t]["text"] for t in t_ids) or "<NULL>"
        fl = ", ".join(pair.get("soft_flags", []))
        fl_str = f" | flags=[{fl}]" if fl else ""
        out = [
            f"  [{tag}] #{pair['local_pair_idx']} src={s_ids} tgt={t_ids} conf={pair.get('confidence')}{fl_str}",
            f"     Hán: {han}",
            f"     Âm:  {pa}",
            f"     Việt:{vi}",
        ]
        if pair.get("literal_vi"):
            out.append(f"     Sát: {pair['literal_vi']}")
        return out

    for group in flag_groups:
        lines.append(
            f"\n--- {group['flag_group_id']} (src={group['src_idx_set']}, tgt={group['tgt_idx_set']}) ---"
        )
        for p in group["context_before"]:
            lines.extend(fmt_pair("CTX-", p))
        for p in group["flagged_pairs"]:
            lines.extend(fmt_pair("FLAG", p))
        for p in group["context_after"]:
            lines.extend(fmt_pair("CTX+", p))
    lines.append("")
    return "\n".join(lines)


def _compute_locked_split(
    pairs: list[dict[str, Any]],
    flag_groups: list[dict[str, Any]],
    is_final_chunk: bool,
    src_start: int,
    tgt_start: int,
    src_end: int,
    tgt_end: int,
) -> tuple[int, dict[str, int]]:
    if is_final_chunk:
        return len(pairs), {"next_src_idx": src_end, "next_tgt_idx": tgt_end}

    if len(pairs) > TAIL_HOLDBACK_PAIRS:
        split_idx = len(pairs) - TAIL_HOLDBACK_PAIRS
    else:
        split_idx = max(1, len(pairs) - 1) if pairs else 0

    # Không cắt ngang qua giữa một flag_group để Critic giữ nguyên cụm liên hoàn.
    for group in flag_groups:
        if group["start_pair_idx"] < split_idx <= group["end_pair_idx"] and group["start_pair_idx"] > 0:
            split_idx = group["start_pair_idx"]
            break

    locked_pairs = pairs[:split_idx]
    locked_src = [s for p in locked_pairs for s in p["src_idx"]]
    locked_tgt = [t for p in locked_pairs for t in p["tgt_idx"]]
    next_src = (max(locked_src) + 1) if locked_src else src_start
    next_tgt = (max(locked_tgt) + 1) if locked_tgt else tgt_start
    return split_idx, {"next_src_idx": next_src, "next_tgt_idx": next_tgt}


def validate_chunk(
    doc_id: str,
    chunk_id: str | int,
    work_dir: Path = DEFAULT_WORK_DIR,
) -> ValidationResult:
    """Kiểm tra ``chunk_XXX_draft.json`` và cập nhật state/flags/audit nếu đạt."""
    cid = normalize_chunk_id(chunk_id)
    doc_work_dir = work_dir / doc_id
    input_data = read_json(doc_work_dir / "input_with_pa.json")
    state = read_json(doc_work_dir / "state.json")
    chunk_meta = read_json(doc_work_dir / "chunks" / f"{cid}.json")
    draft_path = doc_work_dir / "chunks" / f"{cid}_draft.json"
    try:
        draft_data = read_json(draft_path)
    except json.JSONDecodeError as exc:
        err = [f"JSON không hợp lệ tại {draft_path.name}: {exc}"]
        append_audit_log(doc_work_dir, "validate_failed", {"chunk_id": cid, "errors": err})
        return ValidationResult(False, err, [], [], [], 0, None)

    src_start = int(chunk_meta["src_start"])
    src_end = int(chunk_meta["src_end"])
    tgt_start = int(chunk_meta["tgt_start"])
    tgt_end = int(chunk_meta["tgt_end"])
    expected_tgt_end = chunk_meta.get("expected_tgt_end")
    is_final = bool(chunk_meta["is_final_chunk"])

    errors, warnings, pairs = _check_hard_errors(
        draft_data,
        expected_doc_id=doc_id,
        src_start=src_start,
        src_end=src_end,
        tgt_start=tgt_start,
        tgt_end=tgt_end,
        is_final_chunk=is_final,
        expected_tgt_end=int(expected_tgt_end) if expected_tgt_end is not None else None,
    )
    if errors:
        append_audit_log(
            doc_work_dir,
            "validate_failed",
            {"doc_id": doc_id, "chunk_id": cid, "errors": errors, "warnings": warnings},
        )
        return ValidationResult(False, errors, warnings, [], [], 0, None)

    source_sents = input_data["source"]
    target_sents = input_data["target"]
    corpus_r = float(input_data["corpus_char_ratio_r"])
    flags_per_pair = _compute_soft_flags(pairs, source_sents, target_sents, corpus_r)
    flag_groups = _group_flagged_pairs(pairs, flags_per_pair, prefix=cid)

    flagged_pairs = [
        {"local_pair_idx": i, "soft_flags": flags_per_pair[i], **pairs[i]}
        for i in range(len(pairs))
        if flags_per_pair[i]
    ]

    flags_payload = {
        "doc_id": doc_id,
        "chunk_id": cid,
        "flag_count": len(flagged_pairs),
        "flag_group_count": len(flag_groups),
        "warnings": warnings,
        "flag_groups": flag_groups,
    }
    write_json(doc_work_dir / "chunks" / f"{cid}_flags.json", flags_payload)
    (doc_work_dir / "chunks" / f"{cid}_flags_view.txt").write_text(
        _render_flags_view(doc_id, cid, flag_groups, source_sents, target_sents),
        encoding="utf-8",
    )

    locked_count, new_cursor = _compute_locked_split(
        pairs, flag_groups, is_final, src_start, tgt_start, src_end, tgt_end
    )

    completed = list(state.get("completed_chunks", []))
    if cid not in completed:
        completed.append(cid)
    state["completed_chunks"] = completed
    state["locked_cursor"] = new_cursor
    state.setdefault("chunks", {})[cid] = {
        **state.get("chunks", {}).get(cid, {}),
        "chunk_id": cid,
        "status": "validated",
        "total_pair_count": len(pairs),
        "locked_pair_count": locked_count,
        "is_final_chunk": is_final,
        "flag_group_count": len(flag_groups),
        "warnings": warnings,
    }
    state["status"] = "chunks_validated" if is_final else "in_progress"
    state["updated_at"] = utc_now_iso()
    write_json(doc_work_dir / "state.json", state)

    append_audit_log(
        doc_work_dir,
        "validate_passed",
        {
            "doc_id": doc_id,
            "chunk_id": cid,
            "pair_count": len(pairs),
            "locked_pair_count": locked_count,
            "locked_cursor": new_cursor,
            "flag_group_count": len(flag_groups),
            "warnings": warnings,
        },
    )
    return ValidationResult(
        passed=True,
        hard_errors=[],
        warnings=warnings,
        flagged_pairs=flagged_pairs,
        flag_groups=flag_groups,
        locked_pair_count=locked_count,
        locked_cursor=new_cursor,
    )


def validate_full(
    doc_id: str,
    input_path: Path | None = None,
    work_dir: Path = DEFAULT_WORK_DIR,
) -> ValidationResult:
    """Kiểm tra toàn vẹn toàn bài (mặc định đọc ``candidate.json``)."""
    doc_work_dir = work_dir / doc_id
    input_data = read_json(doc_work_dir / "input_with_pa.json")
    target_file = input_path or (doc_work_dir / "candidate.json")
    try:
        full_data = read_json(target_file)
    except json.JSONDecodeError as exc:
        err = [f"JSON không hợp lệ tại {target_file.name}: {exc}"]
        append_audit_log(doc_work_dir, "validate_full_failed", {"errors": err})
        return ValidationResult(False, err, [], [], [], 0, None)

    n_src = int(input_data["N_source_sentences"])
    m_tgt = int(input_data["M_target_sentences"])
    errors, warnings, pairs = _check_hard_errors(
        full_data,
        expected_doc_id=doc_id,
        src_start=0,
        src_end=n_src,
        tgt_start=0,
        tgt_end=m_tgt,
        is_final_chunk=True,
    )
    if errors:
        append_audit_log(
            doc_work_dir,
            "validate_full_failed",
            {"doc_id": doc_id, "target_file": str(target_file), "errors": errors},
        )
        return ValidationResult(False, errors, warnings, [], [], 0, None)

    flags_per_pair = _compute_soft_flags(
        pairs,
        input_data["source"],
        input_data["target"],
        float(input_data["corpus_char_ratio_r"]),
    )
    flag_groups = _group_flagged_pairs(pairs, flags_per_pair, prefix="full")
    flagged_pairs = [
        {"local_pair_idx": i, "soft_flags": flags_per_pair[i], **pairs[i]}
        for i in range(len(pairs))
        if flags_per_pair[i]
    ]
    append_audit_log(
        doc_work_dir,
        "validate_full_passed",
        {
            "doc_id": doc_id,
            "target_file": str(target_file),
            "pair_count": len(pairs),
            "flag_group_count": len(flag_groups),
        },
    )
    return ValidationResult(
        passed=True,
        hard_errors=[],
        warnings=warnings,
        flagged_pairs=flagged_pairs,
        flag_groups=flag_groups,
        locked_pair_count=len(pairs),
        locked_cursor={"next_src_idx": n_src, "next_tgt_idx": m_tgt},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kiểm tra Hard Errors và gắn Soft Flags cho draft alignment.")
    parser.add_argument("--doc-id", required=True, type=str)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--chunk-id", type=str, help="Mã chunk cần kiểm tra (vd: chunk_001 hoặc 1).")
    mode.add_argument("--full", action="store_true", help="Kiểm tra toàn vẹn toàn bài.")
    parser.add_argument("--input", type=Path, default=None, help="Tệp JSON đầu vào tùy chọn khi chạy --full.")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    args = parser.parse_args(argv)

    if args.full:
        result = validate_full(args.doc_id, input_path=args.input, work_dir=args.work_dir)
    else:
        result = validate_chunk(args.doc_id, args.chunk_id, work_dir=args.work_dir)

    for warn in result.warnings:
        print(f"WARNING: {warn}", file=sys.stderr)

    if not result.passed:
        print("HARD ERRORS:", file=sys.stderr)
        for err in result.hard_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"PASS [{args.doc_id}] | locked_pairs={result.locked_pair_count} "
        f"| flag_groups={len(result.flag_groups)} | cursor={result.locked_cursor}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
