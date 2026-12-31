"""Đọc review_sheet.md, áp OVERRIDE, kiểm tra toàn vẹn và xuất tệp Gold."""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

from .common import (
    DEFAULT_GOLD_DIR,
    DEFAULT_WORK_DIR,
    append_audit_log,
    compute_sha256,
    is_valid_int,
    read_json,
    utc_now_iso,
    write_json,
)
from .validate import validate_full

_PAIR_HEADER_RE = re.compile(r"^###\s+Pair\s+#(\d+)\b")
_DECISION_RE = re.compile(r"^\s*-\s*Quyết định:\s*(.+)$")
_OVERRIDE_RE = re.compile(r"\[(x|X| )\]\s*OVERRIDE:\s*(.*)$")


def _parse_override_payload(raw_expr: str) -> list[dict[str, Any]]:
    expr = raw_expr.strip()
    if not expr:
        return []
    try:
        parsed = json.loads(expr)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(expr)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Không phân tích được biểu thức OVERRIDE '{expr}': {exc}") from exc

    if not isinstance(parsed, (list, tuple)):
        raise ValueError(f"OVERRIDE phải là danh sách cặp, nhận: {type(parsed).__name__}")
    if len(parsed) == 0:
        return []

    # Hỗ trợ dạng rút gọn cho 1 cặp: [[src_idx...], [tgt_idx...]]
    if (
        len(parsed) == 2
        and isinstance(parsed[0], (list, tuple))
        and isinstance(parsed[1], (list, tuple))
        and all(is_valid_int(x) for x in parsed[0])
        and all(is_valid_int(x) for x in parsed[1])
    ):
        return [{"src_idx": list(parsed[0]), "tgt_idx": list(parsed[1]), "confidence": "high"}]

    results: list[dict[str, Any]] = []
    for item in parsed:
        if isinstance(item, dict):
            src = item.get("src_idx", item.get("source_ids"))
            tgt = item.get("tgt_idx", item.get("target_ids"))
            conf = item.get("confidence", "high")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            src, tgt = item[0], item[1]
            conf = "high"
        else:
            raise ValueError(f"Phần tử OVERRIDE không hợp lệ: {item!r}")

        if not isinstance(src, (list, tuple)) or not isinstance(tgt, (list, tuple)):
            raise ValueError(f"src/tgt trong OVERRIDE phải là danh sách: {item!r}")
        if not all(is_valid_int(x) for x in src) or not all(is_valid_int(x) for x in tgt):
            raise ValueError(f"Chỉ số trong OVERRIDE phải là số nguyên không âm: {item!r}")
        results.append(
            {
                "src_idx": list(src),
                "tgt_idx": list(tgt),
                "confidence": conf,
            }
        )
    return results


def parse_review_sheet(sheet_text: str) -> dict[str, Any]:
    """Đọc các quyết định ACCEPT/OVERRIDE từ nội dung ``review_sheet.md``."""
    section: str | None = None
    current_pair_idx: int | None = None
    part_a_pairs: set[int] = set()
    part_b_pairs: set[int] = set()
    overrides: dict[int, list[dict[str, Any]]] = {}

    for line in sheet_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## Phần A"):
            section = "part_a"
            current_pair_idx = None
            continue
        if stripped.startswith("## Phần B"):
            section = "part_b"
            current_pair_idx = None
            continue

        header_match = _PAIR_HEADER_RE.match(stripped)
        if header_match:
            current_pair_idx = int(header_match.group(1))
            if section == "part_a":
                part_a_pairs.add(current_pair_idx)
            elif section == "part_b":
                part_b_pairs.add(current_pair_idx)
            continue

        dec_match = _DECISION_RE.match(line)
        if dec_match and current_pair_idx is not None:
            decision_body = dec_match.group(1)
            ov_match = _OVERRIDE_RE.search(decision_body)
            if not ov_match:
                continue
            ov_checked = ov_match.group(1).lower() == "x"
            ov_expr = ov_match.group(2).strip()
            parsed_pairs = _parse_override_payload(ov_expr)
            if ov_checked and not parsed_pairs:
                raise ValueError(
                    f"Pair #{current_pair_idx}: đã chọn [x] OVERRIDE nhưng danh sách sửa đang rỗng."
                )
            if ov_checked or parsed_pairs:
                overrides[current_pair_idx] = parsed_pairs

    return {
        "part_a_pairs": sorted(part_a_pairs),
        "part_b_pairs": sorted(part_b_pairs),
        "overrides": overrides,
    }


def export_gold_document(
    doc_id: str,
    work_dir: Path = DEFAULT_WORK_DIR,
    gold_dir: Path = DEFAULT_GOLD_DIR,
) -> dict[str, Any]:
    """Áp OVERRIDE từ review_sheet.md, validate toàn bài và xuất ``<doc_id>_gold.json``."""
    doc_work_dir = work_dir / doc_id
    candidate_data = read_json(doc_work_dir / "candidate.json")
    sheet_text = (doc_work_dir / "review_sheet.md").read_text(encoding="utf-8")
    parsed_sheet = parse_review_sheet(sheet_text)
    overrides: dict[int, list[dict[str, Any]]] = parsed_sheet["overrides"]

    final_pairs: list[dict[str, Any]] = []
    for pair in candidate_data["alignments"]:
        pidx = int(pair["pair_idx"])
        if pidx in overrides:
            for ov in overrides[pidx]:
                final_pairs.append(
                    {
                        "src_idx": list(ov["src_idx"]),
                        "tgt_idx": list(ov["tgt_idx"]),
                        "confidence": ov.get("confidence", "high"),
                        "overridden_from_pair_idx": pidx,
                    }
                )
        else:
            final_pairs.append(
                {
                    "src_idx": list(pair["src_idx"]),
                    "tgt_idx": list(pair["tgt_idx"]),
                    "confidence": pair.get("confidence", "high"),
                }
            )

    final_candidate_path = doc_work_dir / "final_candidate.json"
    write_json(
        final_candidate_path,
        {
            "doc_id": doc_id,
            "N_source_sentences": candidate_data["N_source_sentences"],
            "M_target_sentences": candidate_data["M_target_sentences"],
            "alignments": final_pairs,
        },
    )

    val_result = validate_full(doc_id, input_path=final_candidate_path, work_dir=work_dir)
    if not val_result.passed:
        raise ValueError(
            "Kiểm tra toàn vẹn toàn bài thất bại sau khi áp OVERRIDE:\n"
            + "\n".join(f"  - {err}" for err in val_result.hard_errors)
        )

    alignments_eval: list[dict[str, list[int]]] = []
    unaligned_source: list[int] = []
    unaligned_target: list[int] = []

    for pair in final_pairs:
        src = list(pair["src_idx"])
        tgt = list(pair["tgt_idx"])
        if src and tgt:
            alignments_eval.append({"source_ids": src, "target_ids": tgt})
        elif src and not tgt:
            unaligned_source.extend(src)
        elif tgt and not src:
            unaligned_target.extend(tgt)

    gold_payload = {
        "document_id": doc_id,
        "alignments": alignments_eval,
        "unaligned_source_ids": sorted(unaligned_source),
        "unaligned_target_ids": sorted(unaligned_target),
    }

    gold_dir.mkdir(parents=True, exist_ok=True)
    gold_path = gold_dir / f"{doc_id}_gold.json"
    write_json(gold_path, gold_payload)
    gold_sha256 = compute_sha256(gold_path)

    part_a_set = set(parsed_sheet["part_a_pairs"])
    part_b_set = set(parsed_sheet["part_b_pairs"])
    part_a_overrides = sum(1 for k in overrides if k in part_a_set)
    part_b_overrides = sum(1 for k in overrides if k in part_b_set)
    spot_total = len(part_b_set)
    spot_accuracy = (
        round((spot_total - part_b_overrides) / spot_total, 4)
        if spot_total > 0
        else None
    )

    now = utc_now_iso()
    audit_path = gold_dir / "annotation_audit.json"
    if audit_path.exists():
        audit_data = read_json(audit_path)
    else:
        audit_data = {"documents": {}, "updated_at": now}

    audit_data.setdefault("documents", {})[doc_id] = {
        "doc_id": doc_id,
        "gold_path": str(gold_path),
        "gold_sha256": gold_sha256,
        "N_source_sentences": candidate_data["N_source_sentences"],
        "M_target_sentences": candidate_data["M_target_sentences"],
        "total_aligned_pairs": len(alignments_eval),
        "unaligned_source_count": len(unaligned_source),
        "unaligned_target_count": len(unaligned_target),
        "human_review_count": len(part_a_set),
        "spot_check_count": spot_total,
        "override_count": len(overrides),
        "part_a_overrides": part_a_overrides,
        "part_b_overrides": part_b_overrides,
        "spot_check_accuracy": spot_accuracy,
        "exported_at": now,
    }
    audit_data["updated_at"] = now
    write_json(audit_path, audit_data)

    state_path = doc_work_dir / "state.json"
    if state_path.exists():
        state = read_json(state_path)
        state["status"] = "exported"
        state["gold_sha256"] = gold_sha256
        state["updated_at"] = now
        write_json(state_path, state)

    append_audit_log(
        doc_work_dir,
        "gold_exported",
        {
            "doc_id": doc_id,
            "gold_path": str(gold_path),
            "gold_sha256": gold_sha256,
            "override_count": len(overrides),
            "spot_check_accuracy": spot_accuracy,
        },
    )

    return {
        "doc_id": doc_id,
        "gold_path": str(gold_path),
        "gold_sha256": gold_sha256,
        "audit_path": str(audit_path),
        "override_count": len(overrides),
        "spot_check_accuracy": spot_accuracy,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Xuất tệp Gold chuẩn evaluation từ review_sheet.md.")
    parser.add_argument("--doc-id", required=True, type=str)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--gold-dir", type=Path, default=DEFAULT_GOLD_DIR)
    args = parser.parse_args(argv)

    try:
        res = export_gold_document(
            args.doc_id,
            work_dir=args.work_dir,
            gold_dir=args.gold_dir,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"EXPORTED [{args.doc_id}] -> {res['gold_path']}")
    print(f"SHA256: {res['gold_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

