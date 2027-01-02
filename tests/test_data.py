"""Kiểm thử loader, chuẩn hóa Unicode, chú thích, ký tự hiếm, duplicate và provenance.

Chạy từ thư mục gốc repo:
    PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p "test_data.py" -v
"""

import csv
import json
import os
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from data import clean_text, mark_duplicates, split_into_sentences
from data.crawler import (
    crawl_chapter_all_pages,
    merge_parsed_pages,
    normalize_intra_page_folio_order,
)
from data.pipeline import run_pipeline

class TestDataCleaning(unittest.TestCase):
    def test_unicode_nfc_and_invisible_chars(self) -> None:
        nfd_text = "\ufeffĐa\u0323i Vie\u0323\u0302t\u200b Su\u031b\u0309 Ky\u0301"
        res = clean_text(nfd_text, lang="vi")
        self.assertTrue(unicodedata.is_normalized("NFC", res.clean_text))
        self.assertNotIn("\ufeff", res.clean_text)
        self.assertNotIn("\u200b", res.clean_text)
        self.assertEqual(res.clean_text, "Đại Việt Sử Ký")

    def test_dvsktt_han_folio_and_rare_variant(self) -> None:
        raw = "但未行鋟梓更手傳筆因循抄録不䏻無陶陰帝乕之疑[1a*6*3]"
        res = clean_text(raw, lang="lzh")
        self.assertNotIn("[1a*6*3]", res.clean_text)
        self.assertEqual(res.footnotes, ["[1a*6*3]"])
        self.assertIn("䏻", res.clean_text)
        self.assertIn("䏻", res.rare_chars)

    def test_dvsktt_dich_nghia_chu_giai_and_c1_control(self) -> None:
        raw = 'không thể không có chỗ đáng ngờ "đào-âm, đế-hổ"\u009d [Chú giải].'
        res = clean_text(raw, lang="vi")
        self.assertNotIn("\u009d", res.clean_text)
        self.assertNotIn("[Chú giải]", res.clean_text)
        self.assertEqual(res.footnotes, ["[Chú giải]"])
        self.assertEqual(res.clean_text, 'không thể không có chỗ đáng ngờ "đào-âm, đế-hổ".')

    def test_cleaning_idempotency(self) -> None:
        samples = [
            ('\ufeff  Vua  Lý [1]  ban chiếu，  "đào-âm"\u009d [Chú giải]. ', "vi"),
            ("但未行鋟梓不䏻無陶陰帝乕之疑[1a*6*3]", "lzh"),
        ]
        for raw, lang in samples:
            once = clean_text(raw, lang=lang).clean_text
            twice = clean_text(once, lang=lang).clean_text
            self.assertEqual(once, twice)

    def test_duplicate_modes(self) -> None:
        lines = [
            "Mùa xuân, tháng giêng.",
            "Mùa xuân, tháng giêng.",
            "Vua đi tuần.",
            "Mùa xuân, tháng giêng.",
        ]
        self.assertEqual(mark_duplicates(lines, mode="adjacent"), [False, True, False, False])
        self.assertEqual(mark_duplicates(lines, mode="global"), [False, True, False, True])

    def test_sentence_segmentation_vi_and_lzh(self) -> None:
        vi_para = "Nước có sử đã từ lâu. Nước Việt ta, sử ký các đời do các tiên hiền làm ra trước."
        vi_sents = split_into_sentences(vi_para, lang="vi")
        self.assertEqual(len(vi_sents), 2)
        self.assertEqual(vi_sents[0], "Nước có sử đã từ lâu.")

        lzh_clause = "國之有史尙矣"
        self.assertEqual(split_into_sentences(lzh_clause, lang="lzh"), ["國之有史尙矣"])

    def test_vi_segmentation_dash_list_and_hyphenated_words(self) -> None:
        text = (
            'Không thể không có chỗ đáng ngờ "đào-âm, đế-hổ". '
            "-Quang tiến Thuận lộc đại phu Nguyễn Quý Đức. "
            "-Hoằng tín đại phu Nguyễn Công Đổ."
        )
        sents = split_into_sentences(text, lang="vi")
        self.assertEqual(len(sents), 3)
        self.assertIn("đào-âm, đế-hổ", sents[0])
        self.assertTrue(sents[1].startswith("-Quang tiến"))
        self.assertTrue(sents[2].startswith("-Hoằng tín"))

    def test_vi_segmentation_closing_quote_no_space_and_protections(self) -> None:
        text = (
            'Lấy gì mà chống giữ?" Rùa vàng bèn trút chiếc móng. '
            "Cũng không hơn được.Có người hỏi về 2.622 năm và các châu v.v... "
            "Định lệnh: 1- Chớ thờ ơ. 2- Chớ lừa dối."
        )
        sents = split_into_sentences(text, lang="vi")
        self.assertEqual(
            sents,
            [
                'Lấy gì mà chống giữ?"',
                "Rùa vàng bèn trút chiếc móng.",
                "Cũng không hơn được.",
                "Có người hỏi về 2.622 năm và các châu v.v...",
                "Định lệnh: 1- Chớ thờ ơ.",
                "2- Chớ lừa dối.",
            ],
        )

    def test_rare_cjk_ext_j_and_pua_detection(self) -> None:
        raw = "帝命召汝\U000327cf勾\U000f09c7将"
        res = clean_text(raw, lang="lzh")
        self.assertIn("\U000327cf", res.rare_chars)
        self.assertEqual(res.pua_chars, ["\U000f09c7"])

    def test_tsv_escapes_embedded_newlines_in_raw_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            raw_json = tmp_path / "doc.json"
            raw_json.write_text(
                json.dumps(
                    {
                        "doc_id": "dvsktt_test_nl",
                        "section": "Test",
                        "segments": [
                            {
                                "lzh_raw": "使行人通報\n又以言詞往復\r\n得全等回京",
                                "folio_ref": "[1a*1*1]",
                                "phien_am_raw": "Sứ hành nhân...",
                            }
                        ],
                        "dich_nghia_paragraphs": [],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            out_tsv = tmp_path / "lzh.tsv"
            rep_json = tmp_path / "lzh_report.json"
            run_pipeline(
                input_path=raw_json,
                output_tsv=out_tsv,
                report_json=rep_json,
                doc_id="dvsktt_test_nl",
                lang="lzh",
                variant="original",
                fmt="dvsktt_json",
            )
            raw_bytes = out_tsv.read_bytes()
            with out_tsv.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual(len(rows), 1)
            self.assertEqual(raw_bytes.count(b"\n"), len(rows) + 1)
            self.assertIn("\\n", rows[0]["raw_text"])
            self.assertEqual(rows[0]["clean_text"], "使行人通報 又以言詞往復 得全等回京")

    def test_empty_source_document_writes_zero_report_without_tsv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            raw_json = tmp_path / "empty.json"
            raw_json.write_text(
                json.dumps(
                    {
                        "doc_id": "dvsktt_empty",
                        "section": "Test",
                        "segments": [],
                        "dich_nghia_paragraphs": [],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            out_tsv = tmp_path / "empty_lzh.tsv"
            rep_json = tmp_path / "empty_lzh_report.json"
            stats = run_pipeline(
                input_path=raw_json,
                output_tsv=out_tsv,
                report_json=rep_json,
                doc_id="dvsktt_empty",
                lang="lzh",
                variant="original",
                fmt="dvsktt_json",
            )
            self.assertEqual(stats["total_loaded"], 0)
            self.assertEqual(stats["total_exported"], 0)
            self.assertEqual(stats["pua_char_count"], 0)
            self.assertFalse(out_tsv.exists())
            self.assertTrue(rep_json.exists())

    def test_crawler_does_not_stop_early_on_duplicate_page_label_with_distinct_hash(self) -> None:
        page0 = (
            '<html><body><p class="title_hd" align="center">Kỷ Test [ 2 trang ]</p>'
            '<table><tr><td><span class="hnTextSpaced">句一</span>'
            '<a>[26a*1*1]</a><br>Câu một.</td>'
            '<td>Trang: <font color="red">26a</font></td></tr>'
            '<tr><td><u>Dịch Quốc Ngữ</u><br>Dịch một.</td></tr></table>'
            '<a href="javascript:GotoPage(0)">1</a><a href="javascript:GotoPage(1)">2</a>'
            "</body></html>"
        )
        page1 = (
            '<html><body><p class="title_hd" align="center">Kỷ Test [ 2 trang ]</p>'
            '<table><tr><td><span class="hnTextSpaced">句二</span>'
            '<a>[26a*2*1]</a><br>Câu hai.</td>'
            '<td>Trang: <font color="red">26a</font></td></tr>'
            '<tr><td><u>Dịch Quốc Ngữ</u><br>Dịch hai.</td></tr></table>'
            '<a href="javascript:GotoPage(0)">1</a><a href="javascript:GotoPage(1)">2</a>'
            "</body></html>"
        )
        resp0 = MagicMock(text=page0)
        resp1 = MagicMock(text=page1)
        session = MagicMock()
        session.get.return_value = resp0
        session.post.return_value = resp1

        with tempfile.TemporaryDirectory() as tmpdir:
            parsed, prov = crawl_chapter_all_pages(
                session=session,
                url="https://example.test/doc",
                pages_dir=Path(tmpdir) / "pages",
                page_delay=0.0,
            )
            self.assertEqual(len(parsed), 2)
            self.assertEqual([p["page_label"] for p in prov], ["26a", "26a"])
            self.assertNotEqual(prov[0]["raw_html_sha256"], prov[1]["raw_html_sha256"])

    def test_merge_parsed_pages_cross_page_guards(self) -> None:
        # 1. '..' hợp lệ ở [*1*1] -> nối
        segs_ok, _ = merge_parsed_pages([
            {"segments": [{"lzh_raw": "小而躍馬", "folio_ref": "[3b*9*16]", "phien_am_raw": "Tiểu nhi dược mã.."}], "dich_nghia_paragraphs": []},
            {"segments": [{"lzh_raw": "騰空而去", "folio_ref": "[4a*1*1]", "phien_am_raw": "đằng không nhi khứ."}], "dich_nghia_paragraphs": []},
        ])
        self.assertEqual(len(segs_ok), 1)
        self.assertEqual(segs_ok[0]["lzh_raw"], "小而躍馬騰空而去")
        self.assertEqual(segs_ok[0]["phien_am_raw"], "Tiểu nhi dược mã đằng không nhi khứ.")

        # 2. Dấu '?' hoặc '.]' ngay trước '..' -> KHÔNG nối
        segs_q, _ = merge_parsed_pages([
            {"segments": [{"lzh_raw": "𡸈爲利乎", "folio_ref": "[21b*5*9]", "phien_am_raw": "khởi vi lợi hồ?.."}], "dich_nghia_paragraphs": []},
            {"segments": [{"lzh_raw": "壬戌三十二年", "folio_ref": "[22a*1*1]", "phien_am_raw": "Nhâm Tuất, tam thập nhị niên."}], "dich_nghia_paragraphs": []},
        ])
        self.assertEqual(len(segs_q), 2)

        segs_dot_bracket, _ = merge_parsed_pages([
            {"segments": [{"lzh_raw": "恐氣力餒也", "folio_ref": "[41a*9*7]", "phien_am_raw": "khủng khí lực nỗi dã.].."}], "dich_nghia_paragraphs": []},
            {"segments": [{"lzh_raw": "壬午四年", "folio_ref": "[41b*1*1]", "phien_am_raw": "Nhâm Ngọ tứ niên."}], "dich_nghia_paragraphs": []},
        ])
        self.assertEqual(len(segs_dot_bracket), 2)

        # 3. '..' nhưng trang sau nhảy tọa độ không phải *1*1 -> KHÔNG nối
        segs_jump, _ = merge_parsed_pages([
            {"segments": [{"lzh_raw": "取交州䧺", "folio_ref": "[18a*8*1]", "phien_am_raw": "thủ Giao Châu, hùng.."}], "dich_nghia_paragraphs": []},
            {"segments": [{"lzh_raw": "李進知之", "folio_ref": "[18b*5*5]", "phien_am_raw": "Lí Tiến tri chi."}], "dich_nghia_paragraphs": []},
        ])
        self.assertEqual(len(segs_jump), 2)

        # 4. '...' (3 chấm) hoặc '…' trên Hán văn vẫn nối (không bị chặn nhầm)
        segs_ell, _ = merge_parsed_pages([
            {"segments": [{"lzh_raw": "𠱾", "folio_ref": "[3b*7*1]", "phien_am_raw": "Thời ..."}], "dich_nghia_paragraphs": []},
            {"segments": [{"lzh_raw": "正和十八年", "folio_ref": "[4a*4*1]", "phien_am_raw": "Chính Hoà thập bát niên."}], "dich_nghia_paragraphs": []},
        ])
        self.assertEqual(len(segs_ell), 1)
        self.assertEqual(segs_ell[0]["lzh_raw"], "𠱾正和十八年")

        segs_70, _ = merge_parsed_pages([
            {"segments": [{"lzh_raw": "帝即位于哀…", "folio_ref": "[1a*9*13]", "phien_am_raw": "Đế tức vị vu Ai.."}], "dich_nghia_paragraphs": []},
            {"segments": [{"lzh_raw": "牢建元元和", "folio_ref": "[1b*1*1]", "phien_am_raw": "Lao, kiến nguyên Nguyên Hoà."}], "dich_nghia_paragraphs": []},
        ])
        self.assertEqual(len(segs_70), 1)
        self.assertEqual(segs_70[0]["lzh_raw"], "帝即位于哀牢建元元和")

    def test_intra_page_folio_reordering_and_guards(self) -> None:
        # 1. Mẫu bài 64 (48a*7*1 đẩy lên đầu trang trước 48a*1*1) -> sắp lại và nối vắt trang 2 đầu
        segs_64, _ = merge_parsed_pages([
            {
                "segments": [
                    {"lzh_raw": "武耿驛奏言作乱者", "folio_ref": "[47b*9*11]", "phien_am_raw": "Vũ Cảnh dịch tấu ngôn, tác loạn giả,.."},
                ],
                "dich_nghia_paragraphs": [],
            },
            {
                "segments": [
                    {"lzh_raw": "九月崇文舘秀林", "folio_ref": "[48a*7*1]", "phien_am_raw": "Cửu nguyệt, Sùng Văn quán, Tú Lâm.."},
                    {"lzh_raw": "占人", "folio_ref": "[48a*1*1]", "phien_am_raw": "Chiêm nhân."},
                    {"lzh_raw": "秋八月盡殺之", "folio_ref": "[48a*6*1]", "phien_am_raw": "Thu bát nguyệt tận sát chi."},
                ],
                "dich_nghia_paragraphs": [],
            },
            {
                "segments": [
                    {"lzh_raw": "局儒生並得除用", "folio_ref": "[48b*1*1]", "phien_am_raw": "cục nho sinh tịnh đắc trừ dụng."},
                ],
                "dich_nghia_paragraphs": [],
            },
        ])
        self.assertEqual(len(segs_64), 3)
        self.assertEqual(segs_64[0]["lzh_raw"], "武耿驛奏言作乱者占人")
        self.assertEqual(segs_64[0]["folio_ref"], "[47b*9*11]+[48a*1*1]")
        self.assertEqual(segs_64[1]["folio_ref"], "[48a*6*1]")
        self.assertEqual(segs_64[2]["lzh_raw"], "九月崇文舘秀林局儒生並得除用")
        self.assertEqual(segs_64[2]["folio_ref"], "[48a*7*1]+[48b*1*1]")

        # 2. Mẫu bài 86 (34b*1*1 bị đẩy xuống cuối trang sau 34b*7*11) -> đưa lên đầu và nối 2 đầu
        segs_86, _ = merge_parsed_pages([
            {
                "segments": [
                    {"lzh_raw": "阮名實爲副督視", "folio_ref": "[34a*7*1]", "phien_am_raw": "Nguyễn Danh Thực vi Phó đốc thị,.."},
                ],
                "dich_nghia_paragraphs": [],
            },
            {
                "segments": [
                    {"lzh_raw": "追贈南征陣亡", "folio_ref": "[34b*1*10]", "phien_am_raw": "Truy tặng Nam chinh trận vong."},
                    {"lzh_raw": "黎榮爲户部右侍郎阮廷", "folio_ref": "[34b*7*11]", "phien_am_raw": "Lê Vinh vi Hộ bộ Hữu thị lang, Nguyễn Đình.."},
                    {"lzh_raw": "控御邊陲保安方民〇", "folio_ref": "[34b*1*1]", "phien_am_raw": "khống ngự biên thuỳ bảo an phương dân ."},
                ],
                "dich_nghia_paragraphs": [],
            },
            {
                "segments": [
                    {"lzh_raw": "正爲禮部右侍郎", "folio_ref": "[35a*1*1]", "phien_am_raw": "Chính vi Lễ bộ Hữu thị lang."},
                ],
                "dich_nghia_paragraphs": [],
            },
        ])
        self.assertEqual(len(segs_86), 3)
        self.assertEqual(segs_86[0]["lzh_raw"], "阮名實爲副督視控御邊陲保安方民〇")
        self.assertEqual(segs_86[0]["folio_ref"], "[34a*7*1]+[34b*1*1]")
        self.assertEqual(segs_86[2]["lzh_raw"], "黎榮爲户部右侍郎阮廷正爲禮部右侍郎")
        self.assertEqual(segs_86[2]["folio_ref"], "[34b*7*11]+[35a*1*1]")

        # 3. Guard bài 105: cùng cột chỉ lệch dòng (02*02 -> 02*01) -> KHÔNG đảo
        same_col = [
            {"lzh_raw": "〇卷之二", "folio_ref": "[1b*02*02]", "phien_am_raw": "Quyển chi nhị"},
            {"lzh_raw": "趙氏紀", "folio_ref": "[1b*02*01]", "phien_am_raw": "Triệu thị kỷ"},
        ]
        ordered_sc, changed_sc = normalize_intra_page_folio_order(same_col)
        self.assertFalse(changed_sc)
        self.assertEqual([s["folio_ref"] for s in ordered_sc], ["[1b*02*02]", "[1b*02*01]"])

        # 4. Guard bài 104: hai tờ khác nhau trên cùng 1 trang HTML (1a -> 1b) -> KHÔNG đảo
        multi_folio = [
            {"lzh_raw": "句甲", "folio_ref": "[1a*07*01]", "phien_am_raw": "Câu giáp."},
            {"lzh_raw": "句乙", "folio_ref": "[1b*01*01]", "phien_am_raw": "Câu ất."},
        ]
        ordered_mf, changed_mf = normalize_intra_page_folio_order(multi_folio)
        self.assertFalse(changed_mf)
        self.assertEqual([s["folio_ref"] for s in ordered_mf], ["[1a*07*01]", "[1b*01*01]"])


class TestDataPipelineEndToEnd(unittest.TestCase):
    def test_nom_interleaved_split_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            raw_file = tmp_path / "nom_interleaved.txt"
            raw_file.write_text(
                "大越史記續編序[1a*1*1]\n"
                "Đại Việt sử kí tục biên tự.\n"
                "國之有史尙矣[1a*2*1]\n"
                "Quốc chi hữu sử thượng hĩ.\n",
                encoding="utf-8",
            )
            out_lzh = tmp_path / "lzh.tsv"
            rep_lzh = tmp_path / "lzh.json"
            stats_lzh = run_pipeline(
                input_path=raw_file,
                output_tsv=out_lzh,
                report_json=rep_lzh,
                doc_id="tuc_bien_tu",
                lang="lzh",
                variant="original",
                fmt="nom_interleaved",
            )
            self.assertEqual(stats_lzh["total_exported"], 2)
            self.assertEqual(stats_lzh["total_footnotes_extracted"], 2)

            with out_lzh.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual(rows[0]["clean_text"], "大越史記續編序")
            self.assertEqual(rows[0]["prov_raw_locator"], "line:1")
            self.assertEqual(rows[1]["prov_raw_locator"], "line:3")

    def test_end_to_end_xml_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            xml_file = tmp_path / "dvsktt_sample.xml"
            xml_file.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>'
                "<doc>"
                '  <p id="p1" section="Q1">Năm Nhâm Tuất[1].</p>'
                '  <p id="p2" section="Q1">Năm Nhâm Tuất[1].</p>'
                '  <p id="p3" section="Q1">Mùa hạ, tháng tư.</p>'
                "</doc>",
                encoding="utf-8",
            )
            out_tsv = tmp_path / "out.tsv"
            report = tmp_path / "report.json"

            stats = run_pipeline(
                input_path=xml_file,
                output_tsv=out_tsv,
                report_json=report,
                doc_id="dvsktt_q1",
                lang="vi",
                variant="dich_nghia",
                fmt="xml",
                dedup_mode="adjacent",
            )

            self.assertEqual(stats["total_loaded"], 3)
            self.assertEqual(stats["duplicates_detected"], 1)
            self.assertEqual(stats["total_exported"], 2)

            with out_tsv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual(rows[0]["variant"], "dich_nghia")
            self.assertEqual(rows[0]["prov_raw_locator"], "tag:p[p1]")
            self.assertEqual(len(rows[0]["prov_source_sha256"]), 64)

    def test_build_dataset_cli_runs_without_pythonpath(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        res = subprocess.run(
            [sys.executable, "src/build_dataset.py", "--help"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("--offline", res.stdout)


if __name__ == "__main__":
    unittest.main()