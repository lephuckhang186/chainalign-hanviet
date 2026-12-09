"""Kiểm thử loader, chuẩn hóa Unicode, chú thích, ký tự hiếm, duplicate và provenance.

Chạy từ thư mục gốc repo:
    PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p "test_data.py" -v
"""

import csv
import tempfile
import unicodedata
import unittest
from pathlib import Path

from data import clean_text, mark_duplicates, split_into_sentences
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


if __name__ == "__main__":
    unittest.main()