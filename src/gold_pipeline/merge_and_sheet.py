"""Gộp các chunk đã pass, áp dụng kết quả Critic và sinh review_sheet.md."""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Any

from .common import (
    DEFAULT_WORK_DIR,
    append_audit_log,
    append_jsonl,
    is_valid_int,
    read_json,
    utc_now_iso,
    write_json,
)
from .validate import VALID_CONFIDENCES

SPOT_CHECK_RATIO = 0.15
SPOT_CHECK_SEED = 42


def _is_consecutive_increasing(indices: list[int]) -> bool:
    return all(indices[i + 1] == indices[i] + 1 for i in range(len(indices) - 1))


def _validate_critic_group_replacement(
    group: dict[str, Any],
    resolved_pairs: Any,
) -> list[dict[str, Any]]:
    group_id = group["flag_group_id"]
    if not isinstance(resolved_pairs, list) or not resolved_pairs:
        raise ValueError(f"Critic '{group_id}': 'resolved_pairs' phải là danh sách không rỗng.")

    collected_src: list[int] = []
    collected_tgt: list[int] = []
    cleaned: list[dict[str, Any]] = []

    for idx, pair in enumerate(resolved_pairs):
        if not isinstance(pair, dict):
            raise ValueError(f"Critic '{group_id}' cặp #{idx}: phải là JSON object.")
        src_idx = pair.get("src_idx")
        tgt_idx = pair.get("tgt_idx")
        if not isinstance(src_idx, list) or not all(is_valid_int(x) for x in src_idx):
            raise ValueError(f"Critic '{group_id}' cặp #{idx}: 'src_idx' không hợp lệ.")
        if not isinstance(tgt_idx, list) or not all(is_valid_int(x) for x in tgt_idx):
            raise ValueError(f"Critic '{group_id}' cặp #{idx}: 'tgt_idx' không hợp lệ.")
        if not src_idx and not tgt_idx:
            raise ValueError(f"Critic '{group_id}' cặp #{idx}: không được để trống cả hai phía.")
        if src_idx and not _is_consecutive_increasing(src_idx):
            raise ValueError(f"Critic '{group_id}' cặp #{idx}: src_idx không liên tiếp tăng dần.")
        if tgt_idx and not _is_consecutive_increasing(tgt_idx):
            raise ValueError(f"Critic '{group_id}' cặp #{idx}: tgt_idx không liên tiếp tăng dần.")

        conf = pair.get("confidence", "high")
        if conf not in VALID_CONFIDENCES:
            raise ValueError(f"Critic '{group_id}' cặp #{idx}: confidence không hợp lệ ({conf!r}).")

        collected_src.extend(src_idx)
        collected_tgt.extend(tgt_idx)

        needs_review = pair.get("needs_human_review")
        if not isinstance(needs_review, bool):
            needs_review = conf != "high"

        cleaned.append(
            {
                "src_idx": list(src_idx),
                "tgt_idx": list(tgt_idx),
                "confidence": conf,
                "literal_vi": pair.get("literal_vi", ""),
                "key_anchors": pair.get("key_anchors", []),
                "note": pair.get("note", ""),
                "needs_human_review": needs_review,
                "critic_reviewed": True,
                "flag_group_id": group_id,
            }
        )

    if len(collected_src) != len(set(collected_src)):
        raise ValueError(f"Critic '{group_id}': trùng lặp src_idx trong resolved_pairs.")
    if len(collected_tgt) != len(set(collected_tgt)):
        raise ValueError(f"Critic '{group_id}': trùng lặp tgt_idx trong resolved_pairs.")

    expected_src = sorted(group["src_idx_set"])
    expected_tgt = sorted(group["tgt_idx_set"])
    if sorted(collected_src) != expected_src:
        raise ValueError(
            f"Critic '{group_id}': tập src_idx không bảo toàn 100% "
            f"(gốc={expected_src}, critic={sorted(collected_src)})."
        )
    if sorted(collected_tgt) != expected_tgt:
        raise ValueError(
            f"Critic '{group_id}': tập tgt_idx không bảo toàn 100% "
            f"(gốc={expected_tgt}, critic={sorted(collected_tgt)})."
        )
    return cleaned


def _load_critic_reviews(critic_path: Path | None) -> dict[str, list[dict[str, Any]]]:
    if critic_path is None or not critic_path.exists():
        return {}
    payload = read_json(critic_path)
    reviews = payload.get("reviews")
    if reviews is None:
        reviews = payload.get("flag_groups", [])
    by_group: dict[str, list[dict[str, Any]]] = {}
    for entry in reviews:
        gid = entry.get("flag_group_id")
        if gid:
            by_group[str(gid)] = entry.get("resolved_pairs", [])
    return by_group


def _render_review_item(
    pair: dict[str, Any],
    source_sents: list[dict[str, Any]],
    target_sents: list[dict[str, Any]],
) -> list[str]:
    s_ids = pair["src_idx"]
    t_ids = pair["tgt_idx"]
    han = " / ".join(source_sents[s]["text"] for s in s_ids) if s_ids else "<NULL>"
    pa = " / ".join(source_sents[s].get("phien_am", "") for s in s_ids) if s_ids else "<NULL>"
    vi = " / ".join(target_sents[t]["text"] for t in t_ids) if t_ids else "<NULL>"

    literal_vi = str(pair.get("literal_vi") or "").strip() or "(trống)"
    anchors = pair.get("key_anchors") or []
    if isinstance(anchors, list):
        anchors_str = ", ".join(str(a) for a in anchors) if anchors else "(không có)"
    else:
        anchors_str = str(anchors)
    note = str(pair.get("note") or "").strip() or "(không có)"

    flags = pair.get("soft_flags") or []
    meta_parts = [f"confidence: {pair.get('confidence', 'high')}"]
    if flags:
        meta_parts.append(f"flags: {', '.join(flags)}")
    if pair.get("critic_reviewed"):
        meta_parts.append("critic: reviewed")
    elif pair.get("unreviewed_flag"):
        meta_parts.append("critic: unreviewed")

    return [
        f"### Pair #{pair['pair_idx']} (`{s_ids} -> {t_ids}`) [{' | '.join(meta_parts)}]",
        f"- **Hán** `{s_ids}`: {han}",
        f"- **Phiên âm** `{s_ids}`: {pa}",
        f"- **Dịch sát (literal_vi)**: {literal_vi}",
        f"- **Key anchors**: {anchors_str}",
        f"- **Dịch nghĩa** `{t_ids}`: {vi}",
        f"- **Ghi chú**: {note}",
        "- Quyết định: [x] ACCEPT | [ ] OVERRIDE: []",
        "",
    ]


def _render_review_sheet(
    doc_id: str,
    part_a: list[dict[str, Any]],
    part_b: list[dict[str, Any]],
    source_sents: list[dict[str, Any]],
    target_sents: list[dict[str, Any]],
) -> str:
    lines = [
        f"# Review Sheet: {doc_id}",
        "",
        "> Hướng dẫn duyệt: giữ nguyên `[x] ACCEPT` để chấp nhận; "
        "để sửa, đổi dòng Quyết định sang `[ ] ACCEPT | [x] OVERRIDE: [[[src...], [tgt...]], ...]`.",
        "",
        f"## Phần A: Cần duyệt tay ({len(part_a)} cặp)",
        "",
    ]
    if not part_a:
        lines.append("_Không có cặp nào cần duyệt tay._\n")
    else:
        for pair in part_a:
            lines.extend(_render_review_item(pair, source_sents, target_sents))

    lines.extend(
        [
            f"## Phần B: Spot-check ngẫu nhiên 15% nhóm high không flag (seed={SPOT_CHECK_SEED}, {len(part_b)} cặp)",
            "",
        ]
    )
    if not part_b:
        lines.append("_Không có cặp đủ điều kiện spot-check._\n")
    else:
        for pair in part_b:
            lines.extend(_render_review_item(pair, source_sents, target_sents))

    return "\n".join(lines)


def merge_and_generate_sheet(
    doc_id: str,
    work_dir: Path = DEFAULT_WORK_DIR,
    critic_file: Path | None = None,
) -> dict[str, Any]:
    """Gộp các chunk đã pass, áp Critic (nếu có), xuất candidate.json và review_sheet.md."""
    doc_work_dir = work_dir / doc_id
    state = read_json(doc_work_dir / "state.json")
    input_data = read_json(doc_work_dir / "input_with_pa.json")
    completed_chunks: list[str] = list(state.get("completed_chunks", []))
    if not completed_chunks:
        raise ValueError(f"Tài liệu '{doc_id}' chưa có chunk nào pass validate.")

    critic_path = critic_file or (doc_work_dir / "critic_results.json")
    critic_reviews = _load_critic_reviews(critic_path)
    critic_applied_groups: list[str] = []

    merged_pairs: list[dict[str, Any]] = []
    chunks_meta = state.get("chunks", {})

    for cid in completed_chunks:
        draft_data = read_json(doc_work_dir / "chunks" / f"{cid}_draft.json")
        raw_pairs = draft_data["alignments"]
        locked_count = int(chunks_meta.get(cid, {}).get("locked_pair_count", len(raw_pairs)))
        active_pairs = raw_pairs[:locked_count]

        flags_path = doc_work_dir / "chunks" / f"{cid}_flags.json"
        pair_flag_info: dict[int, tuple[str, list[str]]] = {}
        active_groups_by_id: dict[str, dict[str, Any]] = {}
        if flags_path.exists():
            flags_data = read_json(flags_path)
            for group in flags_data.get("flag_groups", []):
                start_i = int(group["start_pair_idx"])
                end_i = int(group["end_pair_idx"])
                if end_i < locked_count:
                    active_groups_by_id[group["flag_group_id"]] = group
                    for fp in group["flagged_pairs"]:
                        pair_flag_info[int(fp["local_pair_idx"])] = (
                            group["flag_group_id"],
                            list(fp.get("soft_flags", [])),
                        )

        idx = 0
        while idx < len(active_pairs):
            if idx in pair_flag_info:
                gid, _ = pair_flag_info[idx]
                group = active_groups_by_id[gid]
                group_len = int(group["end_pair_idx"]) - int(group["start_pair_idx"]) + 1
                if gid in critic_reviews:
                    try:
                        resolved = _validate_critic_group_replacement(group, critic_reviews[gid])
                    except ValueError as exc:
                        append_audit_log(
                            doc_work_dir,
                            "critic_validation_failed",
                            {"doc_id": doc_id, "flag_group_id": gid, "error": str(exc)},
                        )
                        raise
                    for rp in resolved:
                        rp["soft_flags"] = sorted(
                            {f for fp in group["flagged_pairs"] for f in fp.get("soft_flags", [])}
                        )
                        rp["unreviewed_flag"] = False
                        merged_pairs.append(rp)
                    critic_applied_groups.append(gid)
                else:
                    for j in range(idx, idx + group_len):
                        pair = dict(active_pairs[j])
                        _, soft_flags = pair_flag_info[j]
                        pair.setdefault("literal_vi", "")
                        pair.setdefault("key_anchors", [])
                        pair.setdefault("note", "")
                        pair["soft_flags"] = soft_flags
                        pair["flag_group_id"] = gid
                        pair["critic_reviewed"] = False
                        pair["unreviewed_flag"] = True
                        pair["needs_human_review"] = bool(pair.get("needs_human_review", True))
                        merged_pairs.append(pair)
                idx += group_len
            else:
                pair = dict(active_pairs[idx])
                pair.setdefault("literal_vi", "")
                pair.setdefault("key_anchors", [])
                pair.setdefault("note", "")
                pair["soft_flags"] = []
                pair["critic_reviewed"] = False
                pair["unreviewed_flag"] = False
                pair["needs_human_review"] = bool(pair.get("needs_human_review", False))
                merged_pairs.append(pair)
                idx += 1

    for pair_idx, pair in enumerate(merged_pairs):
        pair["pair_idx"] = pair_idx

    candidate_payload = {
        "doc_id": doc_id,
        "N_source_sentences": input_data["N_source_sentences"],
        "M_target_sentences": input_data["M_target_sentences"],
        "corpus_char_ratio_r": input_data["corpus_char_ratio_r"],
        "merged_at": utc_now_iso(),
        "critic_applied_groups": critic_applied_groups,
        "alignments": merged_pairs,
    }
    candidate_path = doc_work_dir / "candidate.json"
    write_json(candidate_path, candidate_payload)

    part_a = [
        p for p in merged_pairs
        if p.get("needs_human_review") is True or p.get("unreviewed_flag") is True
    ]
    part_a_ids = {p["pair_idx"] for p in part_a}

    eligible_b = [
        p for p in merged_pairs
        if p["pair_idx"] not in part_a_ids
        and p.get("confidence") == "high"
        and not p.get("soft_flags")
    ]
    if eligible_b:
        rng = random.Random(SPOT_CHECK_SEED)
        sample_size = max(1, math.ceil(len(eligible_b) * SPOT_CHECK_RATIO))
        chosen = rng.sample(eligible_b, min(sample_size, len(eligible_b)))
        part_b = sorted(chosen, key=lambda p: p["pair_idx"])
    else:
        part_b = []

    review_sheet_path = doc_work_dir / "review_sheet.md"
    review_sheet_path.write_text(
        _render_review_sheet(
            doc_id,
            part_a,
            part_b,
            input_data["source"],
            input_data["target"],
        ),
        encoding="utf-8",
    )

    now = utc_now_iso()
    state["status"] = "sheet_ready"
    state["updated_at"] = now
    write_json(doc_work_dir / "state.json", state)

    append_audit_log(
        doc_work_dir,
        "merged_and_sheet",
        {
            "doc_id": doc_id,
            "total_pairs": len(merged_pairs),
            "part_a_count": len(part_a),
            "part_b_count": len(part_b),
            "critic_applied_groups": critic_applied_groups,
        },
    )
    summary_row = {
        "doc_id": doc_id,
        "N": input_data["N_source_sentences"],
        "M": input_data["M_target_sentences"],
        "total_pairs": len(merged_pairs),
        "part_a_count": len(part_a),
        "part_b_count": len(part_b),
        "critic_applied": len(critic_applied_groups),
        "status": "sheet_ready",
        "updated_at": now,
    }
    append_jsonl(work_dir / "batch_summary.jsonl", summary_row)

    return {
        "doc_id": doc_id,
        "candidate_path": str(candidate_path),
        "review_sheet_path": str(review_sheet_path),
        "total_pairs": len(merged_pairs),
        "part_a_count": len(part_a),
        "part_b_count": len(part_b),
        "critic_applied_groups": critic_applied_groups,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gộp chunk, áp Critic và sinh review_sheet.md.")
    parser.add_argument("--doc-id", required=True, type=str)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--critic-file", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        res = merge_and_generate_sheet(
            args.doc_id,
            work_dir=args.work_dir,
            critic_file=args.critic_file,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"MERGED [{args.doc_id}] | pairs={res['total_pairs']} | "
        f"PartA={res['part_a_count']} | PartB={res['part_b_count']} | "
        f"critic_groups={len(res['critic_applied_groups'])}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
