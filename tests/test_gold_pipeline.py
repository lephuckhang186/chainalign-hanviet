"""Unit tests cho bộ công cụ tạo tập Gold cục bộ (src/gold_pipeline)."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from evaluation import (
    coverage,
    lax_scores,
    normalize_pairs,
    pairs_from_alignment_dict,
    strict_scores,
)
from gold_pipeline import (
    export_gold,
    merge_and_sheet,
    prepare,
    validate,
)


def _make_synthetic_project(
    root: Path,
    doc_id: str,
    n_src: int,
    m_tgt: int,
    shared_first_two: bool = False,
) -> Path:
    """Tạo manifest, raw_json và chainalign_input giả lập trong thư mục tạm."""
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    segments = []
    source = []
    if shared_first_two and n_src >= 2:
        segments.append(
            {
                "lzh_raw": "漢字一。漢字二。",
                "folio_ref": "[1a*1*1]",
                "phien_am_raw": "Hán tự nhất. Hán tự nhị.",
            }
        )
        source.append(
            {
                "sent_idx": 0,
                "doc_id": doc_id,
                "lang": "lzh",
                "variant": "original",
                "text": "漢字一。",
                "char_len": 4,
                "parent_segment_id": f"{doc_id}_lzh_original_000001",
                "prov_raw_locator": "seg:1([1a*1*1])",
            }
        )
        source.append(
            {
                "sent_idx": 1,
                "doc_id": doc_id,
                "lang": "lzh",
                "variant": "original",
                "text": "漢字二。",
                "char_len": 4,
                "parent_segment_id": f"{doc_id}_lzh_original_000001",
                "prov_raw_locator": "seg:1([1a*1*1])",
            }
        )
        start_i = 2
    else:
        start_i = 0

    for i in range(start_i, n_src):
        seg_num = len(segments) + 1
        text = f"史記句{i:03d}"
        segments.append(
            {
                "lzh_raw": text,
                "folio_ref": f"[1a*{seg_num}*1]",
                "phien_am_raw": f"Sử ký cú {i:03d}.",
            }
        )
        source.append(
            {
                "sent_idx": i,
                "doc_id": doc_id,
                "lang": "lzh",
                "variant": "original",
                "text": text,
                "char_len": len(text),
                "parent_segment_id": f"{doc_id}_lzh_original_{seg_num:06d}",
                "prov_raw_locator": f"seg:{seg_num}([1a*{seg_num}*1])",
            }
        )

    target = []
    for j in range(m_tgt):
        vi_text = f"Câu dịch nghĩa tiếng Việt số {j:03d}."
        target.append(
            {
                "sent_idx": j,
                "doc_id": doc_id,
                "lang": "vi",
                "variant": "dich_nghia",
                "text": vi_text,
                "char_len": len(vi_text),
                "parent_segment_id": f"{doc_id}_vi_dich_nghia_000001",
                "prov_raw_locator": "para:1",
            }
        )

    total_src_chars = sum(s["char_len"] for s in source)
    total_tgt_chars = max(sum(t["char_len"] for t in target), 1)
    r = round(total_src_chars / total_tgt_chars, 4)

    raw_path = raw_dir / f"{doc_id}.json"
    input_path = proc_dir / f"{doc_id}_chainalign_input.json"
    raw_path.write_text(
        json.dumps({"doc_id": doc_id, "segments": segments}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    input_path.write_text(
        json.dumps(
            {
                "doc_id": doc_id,
                "N_source_sentences": n_src,
                "M_target_sentences": m_tgt,
                "total_src_chars": total_src_chars,
                "total_tgt_chars": total_tgt_chars,
                "corpus_char_ratio_r": r,
                "source": source,
                "target": target,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest_path = root / "data" / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"documents": []}
    manifest["documents"].append(
        {
            "doc_id": doc_id,
            "raw_json_path": f"data/raw/{doc_id}.json",
            "chainalign_input_path": f"data/processed/{doc_id}_chainalign_input.json",
            "N_lzh": n_src,
            "M_vi": m_tgt,
            "char_ratio_r": r,
        }
    )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def _write_draft(work_dir: Path, doc_id: str, chunk_id: str, alignments: list[dict]) -> Path:
    path = work_dir / doc_id / "chunks" / f"{chunk_id}_draft.json"
    path.write_text(
        json.dumps({"doc_id": doc_id, "chunk_id": chunk_id, "alignments": alignments}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


class PrepareTests(unittest.TestCase):
    def test_short_doc_maps_phien_am_shared_seg_and_single_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _make_synthetic_project(root, "doc_short", n_src=6, m_tgt=6, shared_first_two=True)
            work_dir = root / "data" / "gold_work"

            rc = prepare.main(
                [
                    "--doc-id",
                    "doc_short",
                    "--manifest",
                    str(manifest),
                    "--work-dir",
                    str(work_dir),
                    "--project-root",
                    str(root),
                ]
            )
            self.assertEqual(rc, 0)

            input_pa = json.loads((work_dir / "doc_short" / "input_with_pa.json").read_text(encoding="utf-8"))
            self.assertEqual(input_pa["source"][0]["phien_am"], "Hán tự nhất. Hán tự nhị.")
            self.assertTrue(input_pa["source"][0].get("shared_seg"))
            self.assertTrue(input_pa["source"][1].get("shared_seg"))
            self.assertFalse(input_pa["source"][2].get("shared_seg", False))
            self.assertEqual(input_pa["source"][2]["phien_am"], "Sử ký cú 002.")

            state = json.loads((work_dir / "doc_short" / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["total_chunks"], 1)
            self.assertEqual(state["locked_cursor"], {"next_src_idx": 0, "next_tgt_idx": 0})
            self.assertTrue((work_dir / "doc_short" / "audit_log.jsonl").exists())

            chunk1 = json.loads((work_dir / "doc_short" / "chunks" / "chunk_001.json").read_text(encoding="utf-8"))
            self.assertTrue(chunk1["is_final_chunk"])
            self.assertEqual((chunk1["src_start"], chunk1["src_end"]), (0, 6))
            self.assertEqual((chunk1["tgt_start"], chunk1["tgt_end"]), (0, 6))

            view_txt = (work_dir / "doc_short" / "chunks" / "chunk_001_view.txt").read_text(encoding="utf-8")
            self.assertIn("[0] Hán: 漢字一。 | Âm: Hán tự nhất. Hán tự nhị.", view_txt)
            self.assertIn("[0] Việt: Câu dịch nghĩa tiếng Việt số 000.", view_txt)

    def test_long_doc_window_slicing_and_cursor_advance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _make_synthetic_project(root, "doc_long", n_src=160, m_tgt=180)
            work_dir = root / "data" / "gold_work"

            res1 = prepare.prepare_document("doc_long", manifest_path=manifest, work_dir=work_dir, project_root=root)
            self.assertEqual(res1["chunk_id"], "chunk_001")
            c1 = json.loads((work_dir / "doc_long" / "chunks" / "chunk_001.json").read_text(encoding="utf-8"))
            self.assertFalse(c1["is_final_chunk"])
            self.assertEqual((c1["src_start"], c1["src_end"]), (0, 55))
            # ceil(55 * 180 / 160) = 62; +20 buffer -> 82
            self.assertEqual(c1["expected_tgt_end"], 62)
            self.assertEqual((c1["tgt_start"], c1["tgt_end"]), (0, 82))

            # Mô phỏng draft chunk 1 (1:1 cho 0..54 -> 0..54), validate sẽ chừa 3 cặp cuối (locked_cursor = 52).
            draft1 = [{"src_idx": [i], "tgt_idx": [i], "confidence": "high"} for i in range(55)]
            _write_draft(work_dir, "doc_long", "chunk_001", draft1)
            val1 = validate.validate_chunk("doc_long", "chunk_001", work_dir=work_dir)
            self.assertTrue(val1.passed)
            self.assertEqual(val1.locked_pair_count, 52)
            self.assertEqual(val1.locked_cursor, {"next_src_idx": 52, "next_tgt_idx": 52})

            res2 = prepare.prepare_document("doc_long", manifest_path=manifest, work_dir=work_dir, project_root=root)
            self.assertEqual(res2["chunk_id"], "chunk_002")
            c2 = json.loads((work_dir / "doc_long" / "chunks" / "chunk_002.json").read_text(encoding="utf-8"))
            self.assertFalse(c2["is_final_chunk"])
            self.assertEqual((c2["src_start"], c2["src_end"]), (52, 107))
            self.assertEqual(c2["tgt_start"], 52)

    def test_prepare_multiple_doc_ids_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _make_synthetic_project(root, "doc_a", n_src=4, m_tgt=4)
            _make_synthetic_project(root, "doc_b", n_src=5, m_tgt=5)
            work_dir = root / "data" / "gold_work"
            rc = prepare.main(
                [
                    "--doc-ids",
                    "doc_a",
                    "doc_b",
                    "--manifest",
                    str(manifest),
                    "--work-dir",
                    str(work_dir),
                    "--project-root",
                    str(root),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((work_dir / "doc_a" / "chunks" / "chunk_001.json").exists())
            self.assertTrue((work_dir / "doc_b" / "chunks" / "chunk_001.json").exists())


class ValidateTests(unittest.TestCase):
    def _setup_short_doc(self, root: Path, n_src: int = 5, m_tgt: int = 5) -> Path:
        manifest = _make_synthetic_project(root, "doc_val", n_src=n_src, m_tgt=m_tgt)
        work_dir = root / "data" / "gold_work"
        prepare.prepare_document("doc_val", manifest_path=manifest, work_dir=work_dir, project_root=root)
        return work_dir

    def test_hard_errors_detected_and_cli_fails(self):
        cases = [
            (
                "duplicate_src",
                [
                    {"src_idx": [0], "tgt_idx": [0], "confidence": "high"},
                    {"src_idx": [0, 1], "tgt_idx": [1], "confidence": "high"},
                    {"src_idx": [2], "tgt_idx": [2], "confidence": "high"},
                    {"src_idx": [3], "tgt_idx": [3], "confidence": "high"},
                    {"src_idx": [4], "tgt_idx": [4], "confidence": "high"},
                ],
                "trùng lặp src_idx",
            ),
            (
                "missing_src",
                [
                    {"src_idx": [0], "tgt_idx": [0], "confidence": "high"},
                    {"src_idx": [1], "tgt_idx": [1], "confidence": "high"},
                    {"src_idx": [2], "tgt_idx": [2], "confidence": "high"},
                    {"src_idx": [4], "tgt_idx": [3, 4], "confidence": "high"},
                ],
                "Thiếu độ phủ 100% nguồn",
            ),
            (
                "missing_tgt_on_final",
                [
                    {"src_idx": [0], "tgt_idx": [0], "confidence": "high"},
                    {"src_idx": [1], "tgt_idx": [1], "confidence": "high"},
                    {"src_idx": [2], "tgt_idx": [2], "confidence": "high"},
                    {"src_idx": [3], "tgt_idx": [3], "confidence": "high"},
                    {"src_idx": [4], "tgt_idx": [], "confidence": "high"},
                ],
                "thiếu tgt_idx [4]",
            ),
            (
                "non_consecutive",
                [
                    {"src_idx": [0, 2], "tgt_idx": [0, 1, 2], "confidence": "high"},
                    {"src_idx": [1], "tgt_idx": [3], "confidence": "high"},
                    {"src_idx": [3], "tgt_idx": [4], "confidence": "high"},
                    {"src_idx": [4], "tgt_idx": [], "confidence": "high"},
                ],
                "không liên tiếp tăng dần",
            ),
            (
                "out_of_bounds",
                [
                    {"src_idx": [0], "tgt_idx": [0], "confidence": "high"},
                    {"src_idx": [1], "tgt_idx": [1], "confidence": "high"},
                    {"src_idx": [2], "tgt_idx": [2], "confidence": "high"},
                    {"src_idx": [3], "tgt_idx": [3], "confidence": "high"},
                    {"src_idx": [4], "tgt_idx": [4, 5], "confidence": "high"},
                ],
                "vượt biên chunk",
            ),
        ]

        for name, alignments, expected_substr in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                work_dir = self._setup_short_doc(Path(tmp))
                _write_draft(work_dir, "doc_val", "chunk_001", alignments)
                rc = validate.main(["--doc-id", "doc_val", "--chunk-id", "chunk_001", "--work-dir", str(work_dir)])
                self.assertNotEqual(rc, 0)
                res = validate.validate_chunk("doc_val", "chunk_001", work_dir=work_dir)
                self.assertFalse(res.passed)
                self.assertTrue(any(expected_substr in err for err in res.hard_errors), res.hard_errors)
                audit = (work_dir / "doc_val" / "audit_log.jsonl").read_text(encoding="utf-8")
                self.assertIn("validate_failed", audit)

    def test_soft_flags_grouping_and_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _make_synthetic_project(root, "doc_flags", n_src=10, m_tgt=10)
            work_dir = root / "data" / "gold_work"
            prepare.prepare_document("doc_flags", manifest_path=manifest, work_dir=work_dir, project_root=root)

            # Làm câu nguồn 0 rất dài so với đích 0 để kích hoạt length_ratio_outlier.
            pa_path = work_dir / "doc_flags" / "input_with_pa.json"
            pa_data = json.loads(pa_path.read_text(encoding="utf-8"))
            pa_data["source"][0]["char_len"] = 200
            pa_path.write_text(json.dumps(pa_data, ensure_ascii=False, indent=2), encoding="utf-8")

            # Cặp 0: length_ratio_outlier; cặp 3: 1:0; cặp 4: m:n (k+l=3) + confidence medium (gộp chung cặp 3 thành 1 cụm);
            # cặp 7, 8: cắt chéo (crossing).
            draft = [
                {"src_idx": [0], "tgt_idx": [0], "confidence": "high"},
                {"src_idx": [1], "tgt_idx": [1], "confidence": "high"},
                {"src_idx": [2], "tgt_idx": [2], "confidence": "high"},
                {"src_idx": [3], "tgt_idx": [], "confidence": "high"},
                {"src_idx": [4, 5], "tgt_idx": [3], "confidence": "medium"},
                {"src_idx": [6], "tgt_idx": [4], "confidence": "high"},
                {"src_idx": [7], "tgt_idx": [5], "confidence": "high"},
                {"src_idx": [8], "tgt_idx": [7, 8], "confidence": "high"},
                {"src_idx": [9], "tgt_idx": [6], "confidence": "high"},
                {"src_idx": [], "tgt_idx": [9], "confidence": "high"},
            ]
            _write_draft(work_dir, "doc_flags", "chunk_001", draft)
            res = validate.validate_chunk("doc_flags", "chunk_001", work_dir=work_dir)
            self.assertTrue(res.passed)

            flags_by_idx = {p["local_pair_idx"]: p["soft_flags"] for p in res.flagged_pairs}
            self.assertTrue(any(f.startswith("length_ratio_outlier") for f in flags_by_idx[0]))
            self.assertIn("null:1_0", flags_by_idx[3])
            self.assertIn("mn:2:1", flags_by_idx[4])
            self.assertIn("confidence:medium", flags_by_idx[4])
            self.assertIn("crossing", flags_by_idx[7])
            self.assertIn("crossing", flags_by_idx[8])
            self.assertIn("null:0_1", flags_by_idx[9])

            # Cặp 3 và 4 liền kề nên gộp thành 1 flag_group; cặp 7, 8, 9 liền kề thành 1 flag_group.
            self.assertEqual(len(res.flag_groups), 3)
            g2 = res.flag_groups[1]
            self.assertEqual(g2["src_idx_set"], [3, 4, 5])
            self.assertEqual(g2["tgt_idx_set"], [3])
            self.assertEqual(len(g2["context_before"]), 2)
            self.assertEqual(len(g2["context_after"]), 2)

            flags_view = (work_dir / "doc_flags" / "chunks" / "chunk_001_flags_view.txt").read_text(encoding="utf-8")
            self.assertIn("chunk_001_fg_002", flags_view)

    def test_non_final_tail_buffer_0_1_emits_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _make_synthetic_project(root, "doc_warn", n_src=160, m_tgt=160)
            work_dir = root / "data" / "gold_work"
            prepare.prepare_document("doc_warn", manifest_path=manifest, work_dir=work_dir, project_root=root)

            # expected_tgt_end = 55; vùng đệm = 55..74. Gán 0:1 ở tgt=60.
            draft = [{"src_idx": [i], "tgt_idx": [i], "confidence": "high"} for i in range(55)]
            draft.append({"src_idx": [], "tgt_idx": [60], "confidence": "medium"})
            _write_draft(work_dir, "doc_warn", "chunk_001", draft)

            res = validate.validate_chunk("doc_warn", "chunk_001", work_dir=work_dir)
            self.assertTrue(res.passed)
            self.assertTrue(any("vùng đệm đuôi" in w for w in res.warnings))


class MergeAndExportTests(unittest.TestCase):
    def _prepare_and_validate_doc(self, root: Path, n_src: int = 24, m_tgt: int = 24) -> Path:
        manifest = _make_synthetic_project(root, "doc_full", n_src=n_src, m_tgt=m_tgt)
        work_dir = root / "data" / "gold_work"
        prepare.prepare_document("doc_full", manifest_path=manifest, work_dir=work_dir, project_root=root)

        # Tạo 1 cặp flagged ở index 2 (confidence medium) + 21 cặp high không flag để test spot-check 15%.
        draft = []
        for i in range(n_src):
            conf = "medium" if i == 2 else "high"
            draft.append(
                {
                    "src_idx": [i],
                    "tgt_idx": [i],
                    "confidence": conf,
                    "literal_vi": f"Dịch sát câu {i}",
                    "note": f"Ghi chú {i}" if i == 2 else "",
                }
            )
        _write_draft(work_dir, "doc_full", "chunk_001", draft)
        res = validate.validate_chunk("doc_full", "chunk_001", work_dir=work_dir)
        self.assertTrue(res.passed)
        return work_dir

    def test_critic_changing_idx_set_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = self._prepare_and_validate_doc(root)
            critic_path = work_dir / "doc_full" / "critic_results.json"
            # Flag group chunk_001_fg_001 có src=[2], tgt=[2]. Critic sửa sai thành tgt=[2, 3].
            critic_path.write_text(
                json.dumps(
                    {
                        "doc_id": "doc_full",
                        "reviews": [
                            {
                                "flag_group_id": "chunk_001_fg_001",
                                "resolved_pairs": [
                                    {"src_idx": [2], "tgt_idx": [2, 3], "confidence": "high"}
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                merge_and_sheet.merge_and_generate_sheet("doc_full", work_dir=work_dir)

            rc = merge_and_sheet.main(["--doc-id", "doc_full", "--work-dir", str(work_dir)])
            self.assertNotEqual(rc, 0)

    def test_merge_sheet_part_a_and_deterministic_part_b_then_export_gold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_dir = self._prepare_and_validate_doc(root, n_src=22, m_tgt=22)
            gold_dir = root / "data" / "gold"

            # Critic giữ nguyên src=[2], tgt=[2], bổ sung key_anchors và vẫn bật needs_human_review=True.
            (work_dir / "doc_full" / "critic_results.json").write_text(
                json.dumps(
                    {
                        "doc_id": "doc_full",
                        "reviews": [
                            {
                                "flag_group_id": "chunk_001_fg_001",
                                "resolved_pairs": [
                                    {
                                        "src_idx": [2],
                                        "tgt_idx": [2],
                                        "confidence": "medium",
                                        "literal_vi": "Sử ký câu 2 (sát)",
                                        "key_anchors": ["Sử ký", "002"],
                                        "note": "Đã kiểm tra ngữ cảnh",
                                        "needs_human_review": True,
                                    }
                                ],
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            merge_res = merge_and_sheet.merge_and_generate_sheet("doc_full", work_dir=work_dir)
            self.assertEqual(merge_res["part_a_count"], 1)
            # 21 cặp high không flag -> ceil(21 * 0.15) = 4 cặp spot-check cố định seed=42.
            self.assertEqual(merge_res["part_b_count"], 4)
            self.assertTrue((work_dir / "batch_summary.jsonl").exists())

            sheet_path = work_dir / "doc_full" / "review_sheet.md"
            sheet_text = sheet_path.read_text(encoding="utf-8")
            self.assertIn("## Phần A: Cần duyệt tay (1 cặp)", sheet_text)
            self.assertIn("## Phần B: Spot-check ngẫu nhiên 15% nhóm high không flag (seed=42, 4 cặp)", sheet_text)
            self.assertIn("Sử ký câu 2 (sát)", sheet_text)
            self.assertIn("Sử ký, 002", sheet_text)

            # Kiểm tra tính tất định của seed=42 bằng cách gọi lại và so sánh danh sách Pair trong Phần B.
            parsed_1 = export_gold.parse_review_sheet(sheet_text)
            merge_and_sheet.merge_and_generate_sheet("doc_full", work_dir=work_dir)
            parsed_2 = export_gold.parse_review_sheet(sheet_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed_1["part_b_pairs"], parsed_2["part_b_pairs"])

            # Chèn OVERRIDE cho Pair #2 (đổi [2]->[2] thành [2]->[2] qua cú pháp OVERRIDE) hoặc tách/đổi với cặp khác:
            # Sửa Pair #2 (giữ bảo toàn tập chỉ số khi tách 2:2 ở một test khác; ở đây override pair_idx=2 thành [[2], [2]]).
            updated_sheet = sheet_text.replace(
                "- Quyết định: [x] ACCEPT | [ ] OVERRIDE: []",
                "- Quyết định: [ ] ACCEPT | [x] OVERRIDE: [[[2], [2]]]",
                1,
            )
            sheet_path.write_text(updated_sheet, encoding="utf-8")

            export_res = export_gold.export_gold_document("doc_full", work_dir=work_dir, gold_dir=gold_dir)
            gold_path = Path(export_res["gold_path"])
            self.assertTrue(gold_path.exists())
            self.assertEqual(
                export_res["gold_sha256"],
                hashlib.sha256(gold_path.read_bytes()).hexdigest(),
            )

            gold_data = json.loads(gold_path.read_text(encoding="utf-8"))
            self.assertEqual(gold_data["document_id"], "doc_full")
            self.assertEqual(len(pairs_from_alignment_dict(gold_data)), 22)
            self.assertEqual(len(normalize_pairs(gold_data)), 22)
            self.assertAlmostEqual(strict_scores(gold_data, gold_data).f1, 1.0)
            self.assertAlmostEqual(lax_scores(gold_data, gold_data).f1, 1.0)
            cov = coverage(gold_data, 22, 22)
            self.assertAlmostEqual(cov.source, 1.0)
            self.assertAlmostEqual(cov.target, 1.0)

            audit = json.loads((gold_dir / "annotation_audit.json").read_text(encoding="utf-8"))
            doc_audit = audit["documents"]["doc_full"]
            self.assertEqual(doc_audit["human_review_count"], 1)
            self.assertEqual(doc_audit["spot_check_count"], 4)
            self.assertEqual(doc_audit["override_count"], 1)
            self.assertEqual(doc_audit["part_a_overrides"], 1)
            self.assertEqual(doc_audit["part_b_overrides"], 0)
            self.assertAlmostEqual(doc_audit["spot_check_accuracy"], 1.0)

    def test_override_split_pair_and_reject_broken_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _make_synthetic_project(root, "doc_ov", n_src=4, m_tgt=4)
            work_dir = root / "data" / "gold_work"
            gold_dir = root / "data" / "gold"
            prepare.prepare_document("doc_ov", manifest_path=manifest, work_dir=work_dir, project_root=root)

            # Cặp 0 là 2:2 nên bị flag mn:2:2 -> vào Phần A; các cặp còn lại 1:1.
            draft = [
                {"src_idx": [0, 1], "tgt_idx": [0, 1], "confidence": "high"},
                {"src_idx": [2], "tgt_idx": [2], "confidence": "high"},
                {"src_idx": [3], "tgt_idx": [3], "confidence": "high"},
            ]
            _write_draft(work_dir, "doc_ov", "chunk_001", draft)
            self.assertTrue(validate.validate_chunk("doc_ov", "chunk_001", work_dir=work_dir).passed)
            merge_and_sheet.merge_and_generate_sheet("doc_ov", work_dir=work_dir)

            sheet_path = work_dir / "doc_ov" / "review_sheet.md"
            original_sheet = sheet_path.read_text(encoding="utf-8")

            # Trường hợp lỗi: override làm mất câu nguồn 1 -> export phải chặn.
            bad_sheet = original_sheet.replace(
                "- Quyết định: [x] ACCEPT | [ ] OVERRIDE: []",
                "- Quyết định: [ ] ACCEPT | [x] OVERRIDE: [[[0], [0, 1]]]",
                1,
            )
            sheet_path.write_text(bad_sheet, encoding="utf-8")
            with self.assertRaises(ValueError):
                export_gold.export_gold_document("doc_ov", work_dir=work_dir, gold_dir=gold_dir)

            # Trường hợp đúng: tách [0,1]->[0,1] thành ([0],[0]) và ([1],[1]).
            good_sheet = original_sheet.replace(
                "- Quyết định: [x] ACCEPT | [ ] OVERRIDE: []",
                "- Quyết định: [ ] ACCEPT | [x] OVERRIDE: [[[0], [0]], [[1], [1]]]",
                1,
            )
            sheet_path.write_text(good_sheet, encoding="utf-8")
            res = export_gold.export_gold_document("doc_ov", work_dir=work_dir, gold_dir=gold_dir)
            gold_data = json.loads(Path(res["gold_path"]).read_text(encoding="utf-8"))
            self.assertEqual(
                pairs_from_alignment_dict(gold_data),
                [([0], [0]), ([1], [1]), ([2], [2]), ([3], [3])],
            )

    def test_multi_chunk_end_to_end_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n_src, m_tgt = 155, 155
            manifest = _make_synthetic_project(root, "doc_multi", n_src=n_src, m_tgt=m_tgt)
            work_dir = root / "data" / "gold_work"
            gold_dir = root / "data" / "gold"

            # Chunk 1: 0..54 -> 0..54, validate holds back 3 pairs -> cursor = 52
            prepare.prepare_document("doc_multi", manifest_path=manifest, work_dir=work_dir, project_root=root)
            _write_draft(
                work_dir,
                "doc_multi",
                "chunk_001",
                [{"src_idx": [i], "tgt_idx": [i], "confidence": "high"} for i in range(55)],
            )
            v1 = validate.validate_chunk("doc_multi", "chunk_001", work_dir=work_dir)
            self.assertTrue(v1.passed)
            self.assertEqual(v1.locked_cursor, {"next_src_idx": 52, "next_tgt_idx": 52})

            # Chunk 2: 52..106 -> 52..106, cursor = 104
            prepare.prepare_document("doc_multi", manifest_path=manifest, work_dir=work_dir, project_root=root)
            _write_draft(
                work_dir,
                "doc_multi",
                "chunk_002",
                [{"src_idx": [i], "tgt_idx": [i], "confidence": "high"} for i in range(52, 107)],
            )
            v2 = validate.validate_chunk("doc_multi", "chunk_002", work_dir=work_dir)
            self.assertTrue(v2.passed)
            self.assertEqual(v2.locked_cursor, {"next_src_idx": 104, "next_tgt_idx": 104})

            # Chunk 3 (final): 104..154 -> 104..154
            r3 = prepare.prepare_document("doc_multi", manifest_path=manifest, work_dir=work_dir, project_root=root)
            self.assertTrue(r3["is_final_chunk"])
            _write_draft(
                work_dir,
                "doc_multi",
                "chunk_003",
                [{"src_idx": [i], "tgt_idx": [i], "confidence": "high"} for i in range(104, n_src)],
            )
            v3 = validate.validate_chunk("doc_multi", "chunk_003", work_dir=work_dir)
            self.assertTrue(v3.passed)

            merge_res = merge_and_sheet.merge_and_generate_sheet("doc_multi", work_dir=work_dir)
            self.assertEqual(merge_res["total_pairs"], n_src)

            export_res = export_gold.export_gold_document("doc_multi", work_dir=work_dir, gold_dir=gold_dir)
            gold_data = json.loads(Path(export_res["gold_path"]).read_text(encoding="utf-8"))
            self.assertEqual(len(pairs_from_alignment_dict(gold_data)), n_src)
            cov = coverage(gold_data, n_src, m_tgt)
            self.assertAlmostEqual(cov.source, 1.0)
            self.assertAlmostEqual(cov.target, 1.0)


if __name__ == "__main__":
    unittest.main()
