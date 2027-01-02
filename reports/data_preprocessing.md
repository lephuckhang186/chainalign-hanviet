# Báo cáo dữ liệu và tiền xử lý Đại Việt Sử Ký Toàn Thư

## 1. Nguồn và phạm vi

Corpus lấy từ bản số hóa *Đại Việt Sử Ký Toàn Thư* (DVSKTT) của [Hội Bảo tồn Di sản chữ Nôm](https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext?uiLang=vn). Crawler duyệt cây PHP Layers Menu theo cấp bộ → kỷ (nếu có) → mục văn bản. Tên thư mục được chuyển thành ASCII, ví dụ `data/raw/dvsktt/ban_ky_toan_thu/ky_nha_tran/`.

Trên mục lục có tổng cộng **73 mục lá**, sau kiểm toán và khử trùng lặp liên tài liệu phân loại thành:
- **68 tài liệu độc nhất bàn giao** trong `data/processed/*_chainalign_input.json` và `data/manifest.json["documents"]` (đủ 100% số trang theo tiêu đề `[X trang]` và `GotoPage`).
- **4 mục trùng 100% nội dung** ở phần *Bản kỷ tục biên* (các mục `Phụ: Mạc ...` trên nguồn trỏ tới đúng cùng tập `segments` và `dich_nghia_paragraphs` với kỷ vua Lê tương ứng): `71 → 70`, `75 → 74`, `77 → 76`, `80 → 79`. Raw JSON/HTML gốc vẫn được giữ tại `data/raw/dvsktt/`; 20 tệp đầu ra xử lý của 4 mục này đã chuyển sang `data/processed/_duplicates/` và ghi nhận trong `manifest["duplicates"]`.
- **1 mục rỗng từ nguồn**: [`dvsktt_51_thieu_de` (Thiếu Đế)](https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext/51-Thieu-De?uiLang=vn) thuộc *Bản kỷ toàn thư / Kỷ nhà Trần* chỉ có `page_000.html` (47.292 B) với khung menu và `<div class="pagination">` trống, không có khối `span.hnTextSpaced` hay `Dịch Quốc Ngữ`. Pipeline ghi nhận vào `manifest["empty_from_source"]` cùng hai report `0/0` (`51_thieu_de_*_report.json`) mà không sinh TSV rỗng và không đưa vào `failed` (`failed = []`).

Nguồn lưu ba lớp văn bản: Hán văn (`lzh/original`), phiên âm Hán–Việt (`vi/phien_am`) và dịch nghĩa (`vi/dich_nghia`). Đầu vào ChainAlign ghép **Hán văn → dịch nghĩa**; phiên âm được giữ nguyên trong JSON thô.

## 2. Thống kê toàn corpus (68 tài liệu độc nhất)

Đã đối chiếu 1–1 toàn bộ **68** tệp `data/processed/*_chainalign_input.json`, **68** `*_lzh.tsv`, **68** `*_dich_nghia.tsv` và **138** `*_report.json` (68×2 + 2 report `0/0` của `51_thieu_de`) với `data/manifest.json`: **0** sai lệch về `doc_id`, SHA-256 (cả raw JSON và toàn bộ tệp đầu ra), `N`, `M`, `r`, hay số trang.

| Bộ | Độc nhất / mục lục | Số trang | N câu Hán | M câu dịch | Ký tự Hán | Ký tự dịch | r | Chú thích (vi) |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| Quyển Thủ | 7/7 | 107 | 494 | 562 | 11.954 | 63.836 | 0,1873 | 112 |
| Ngoại kỷ toàn thư | 14/14 | 178 | 1.590 | 1.664 | 28.585 | 152.385 | 0,1876 | 284 |
| Bản kỷ toàn thư | 26/27 | 846 | 7.407 | 8.265 | 137.336 | 726.460 | 0,1890 | 1.644 |
| Bản kỷ thực lục | 11/11 | 773 | 5.350 | 5.790 | 121.421 | 616.302 | 0,1970 | 856 |
| Bản kỷ tục biên | 10/14 | 448 | 3.211 | 3.375 | 70.296 | 351.950 | 0,1997 | 558 |
| **Toàn corpus** | **68/73** | **2.352** | **18.052** | **19.656** | **369.592** | **1.910.933** | **0,1934** | **3.454** |

`r` là tổng số ký tự nguồn chia tổng số ký tự đích trên các câu đã xuất (`369592 / 1910933 ≈ 0.19340919`). Độ dài đo bằng `len(text)` trong Python sau khi cắt khoảng trắng hai đầu câu (tính cả dấu câu và khoảng trắng bên trong).

| Luồng | Đoạn loader trả về | Rỗng sau làm sạch | Trùng phát hiện | Đoạn TSV xuất | Tổng `wc -l` TSV | Chú thích tách |
| :-- | --: | --: | --: | --: | --: | --: |
| Hán văn (`*_lzh.tsv`) | 18.052 | 0 | 0 | 18.052 | 18.120 | 0 |
| Dịch nghĩa (`*_dich_nghia.tsv`) | 520 | 0 | 0 | 520 | 588 | 3.454 |

Mọi tệp TSV (68 `lzh` + 68 `dich_nghia`) đều thỏa `wc -l == số bản ghi DictReader + 1` (0 ký tự xuống dòng ẩn trong ô). Con số `>21k dòng` từng được ghi nhận trước đây **không đến từ tệp TSV** (gộp cả 68 `*_lzh.tsv` chỉ có 18.120 dòng, 68 `*_dich_nghia.tsv` chỉ có 588 dòng), mà xuất phát từ **4 tệp `*_chainalign_input.json`** định dạng pretty-print `indent=2` có `wc -l >= 20000`: `57_thai_tong_cao_hoang_de` (24.382 dòng), `60_thanh_tong_thuan_hoang_de_thuong` (24.102 dòng), `79_the_tong_nghi_hoang_de` (22.272 dòng) và `61_thanh_tong_thuan_hoang_de_ha` (20.422 dòng).

### CJK hiếm (gồm Plane 3 Ext J) và vùng sử dụng riêng (PUA)

- **CJK hiếm (`detect_rare_cjk`):** dải kiểm toán đã mở rộng bao gồm **CJK Ext A–J** và Compatibility (`U+3400–U+4DBF`, `U+F900–U+FAFF`, `U+20000–U+3347F`), ghi đủ toàn bộ mã trong `unique_rare_cjk_sample` của mỗi report (**0** report bị cắt mẫu ở 50 ký tự).
  - Tổng `unique_rare_cjk_count` cộng theo từng tài liệu: **1.332** ở nguồn (`lzh`), **0** ở đích (`vi`).
  - Hợp toàn corpus (cả từ report lẫn đếm trực tiếp trên câu xuất): **311 mã duy nhất** ở nguồn, **0** ở đích.
  - Trong đó có **8 mã Plane 3 thuộc CJK Ext J (`U+323B0–U+3347F`, 105 lượt xuất hiện)**: `U+327CF` (52), `U+329ED` (34), `U+3341D` (5), `U+33070` (5), `U+33056` (4), `U+32B25` (3), `U+32F78` (1), `U+32C0C` (1). (Python 3.12 dùng bảng Unicode 15.1 nên `unicodedata` chưa có tên cho các mã Ext J này, nhưng đây là chữ Hán/Nôm hiếm thực thụ và được giữ nguyên.)
- **PUA (`category == "Co"`):** hiện đã được thống kê trực tiếp trong từng `*_report.json` qua `pua_char_count`, `pua_unique_count`, `pua_unique_sample`.
  - Trên 68 tài liệu độc nhất: **82 mã PUA duy nhất, 978 lượt xuất hiện** ở nguồn `lzh` (phổ biến nhất: `U+F0C51` 143, `U+F0C47` 136, `U+F060A` 82, `U+F0C50` 70, `U+F0C65` 47); **0** ở `target` (`vi`) và **0** ở `phien_am_raw`.

## 3. Nhật ký kiểm toán & Khắc phục

| Hạng mục kiểm toán | Trước sửa | Khắc phục đã thực hiện | Sau sửa |
| :-- | :-- | :-- | :-- |
| Thiếu trang ở `29`, `30`, `14` | `29` (1/34 trang, schema cũ), `30` (1/44 trang, schema cũ), `14` (13/14 trang do `curPg=13` trùng nhãn `26a` làm `seen_labels` ngắt sớm) | Bỏ điều kiện dừng theo `seen_labels` trong `crawler.py` (giữ `seen_hashes` + `max_pages_cap`), đối chiếu `[X trang]`; lưu bản cũ `29, 30` vào `data/raw/_archive/` và cào bù đủ `14` (14), `29` (34), `30` (44) | **68/68** mục đủ 100% trang (`2.352` trang độc nhất; `0` mục lệch `[X trang]` hoặc `GotoPage`) |
| 4 cặp tài liệu trùng 100% | 72 mục chứa 4 cặp trùng nguyên bài (`71=70`, `75=74`, `77=76`, `80=79`; lặp 1.793 câu `lzh` và 1.659 câu `vi`) | `build_dataset.py` phát hiện trùng qua `content_sha256`, giữ bản chuẩn, chuyển 20 tệp đầu ra trùng sang `data/processed/_duplicates/` và ghi vào `manifest["duplicates"]` | **68** mục độc nhất (`0` cặp trùng 100%); raw gốc của 4 mục vẫn bảo toàn |
| Xử lý mục rỗng `51_thieu_de` | Văng `FileNotFoundError` vào `manifest["failed"]` | Phân loại riêng vào `manifest["empty_from_source"]`, vẫn sinh 2 report `0/0` không tạo TSV rỗng | `failed = []`, `empty_from_source = [dvsktt_51_thieu_de]` |
| `\n` ẩn trong ô TSV | `85_huyen_tong_muc_hoang_de_lzh.tsv` dư `+8` dòng vật lý do `\n` trong `raw_text` (`row 364`) | `SegmentRecord.to_flat_dict()` thoát `\r\n`, `\r`, `\n` thành `\\n` trong `raw_text`/`clean_text`/`footnotes` | **0** lệch giữa `wc -l` và `DictReader + 1` trên toàn bộ 136 tệp TSV |
| Nối câu Hán văn vắt trang (`..` / `…`) đồng nhất 72 mục | `merge_parsed_pages()` cũ chỉ bắt `...`/`…` trên phiên âm, bỏ sót 1.708 câu vắt trang dùng `..` (gồm `dvsktt_70 sent 5`) và tạo 543 mảnh Hán `<= 2` ký tự | Bổ sung luật nối `..` kèm 2 guard trong `crawler.py`: (1) chặn khi trước ký hiệu nối có dấu kết câu `[?!。！？]` hoặc `[.?!。！？]` trước ngoặc đóng (chặn 11 ca nối sai), (2) riêng `..` yêu cầu tọa độ đầu trang sau ở `*1*1` (chặn 16 ca nhảy cột/dòng); tái dựng offline 62 JSON thô (58 độc nhất + 4 trùng) từ `*_pages/*.html` | Đồng nhất 72/72 mục dùng 1 logic; `N` giảm `19.778 → 18.070` (`-1.708`), câu `lzh <= 2` ký tự giảm `543 → 206`, `0` câu nguồn kết thúc bằng `…`/`...` (`dvsktt_70 sent 5` đã nối sạch) |
| Đảo thứ tự cột `folio_ref` trong cùng tờ mộc bản trên HTML gốc | 10/68 tài liệu độc nhất (11 trang HTML: `13` tờ `18b`, `26` tờ `21a`, `32` tờ `19a`, `34` tờ `6b`, `54` tờ `3a`, `57` tờ `29a` & `46b`, `59` tờ `63b`, `64` tờ `48a`, `66` tờ `49a`, `86` tờ `34b`) bị đảo cột ngay trên HTML gốc (VD `[48a*7*1]` đẩy lên trước `[48a*1*1]` ở bài `64`; `[34b*1*1]` đẩy xuống sau `[34b*7*11]` ở bài `86`), làm đứt 18 câu vắt trang và tách mảnh không liên tiếp | Bổ sung `normalize_intra_page_folio_order()` vào `merge_parsed_pages()` và `rebuild_raw_json_from_pages()` (`build_dataset.py --offline --rebuild-raw`): chỉ sắp xếp theo `(cột, dòng)` khi toàn trang dùng chung 1 nhãn tờ và có đảo cột nghiêm ngặt `col[i] > col[i+1]` (bảo vệ an toàn cho `104` nhiều tờ/trang và `105` gõ nhầm dòng cùng cột) | **0** lỗi đảo cột nội trang trên 68/68 tài liệu; khôi phục trọn 18/18 điểm nối vắt trang (`N`: `18.070 → 18.052`, `-18`; `lzh <= 2` ký tự: `206 → 202`; giữ nguyên `369.592` ký tự nguồn); `17/17` unit tests pass |
| Tách câu tiếng Việt (`VI_SENT_SPLIT_RE`) | Sót 34 ca sau dấu đóng ngoặc/nháy (`?" Rùa vàng`), 31 ca thiếu khoảng trắng (`được.Có`, `1).Mùa`), 80 ca danh sách số (`2-Gây`) | Bổ sung 3 nhánh regex an toàn (bảo vệ `v.v...`, `2.622`, `... 30 người.`); giữ nguyên bảo thủ không tách trước chữ thường | `0` ca sót ở cả 3 nhóm đã sửa; `16/16` unit tests pass |
| Report CJK hiếm & PUA | 3 report (`57`, `60`, `61`) bị cắt mẫu ở 50 mã; thiếu Ext J (`> U+323AF`) và chưa đếm PUA | Mở rộng `detect_rare_cjk` tới `U+3347F`, bỏ cắt 50 ký tự ở `unique_rare_cjk_sample`, thêm `pua_char_count`/`pua_unique_count`/`pua_unique_sample` | `0` report bị cắt; `311` mã hiếm khớp tuyệt đối giữa report và corpus; PUA `978` lượt / `82` mã |
| Packaging, CLI & metadata manifest | `build_dataset.py` lỗi `No module named data.pipeline` nếu thiếu `PYTHONPATH`; `pyproject.toml` thiếu dep crawl; `manifest.json` thiếu license/date/preprocessing/splits/hash output | `build_dataset.py` tự truyền `PYTHONPATH=src` vào subprocess và hỗ trợ `--offline`; thêm `[project.optional-dependencies].crawl` vào `pyproject.toml`; bổ sung đầy đủ trường metadata & 6 SHA-256/mục vào `manifest.json` | Chạy trực tiếp `.venv/bin/python src/build_dataset.py --offline` không cần `PYTHONPATH` |

## 4. Kiến trúc và quyết định tiền xử lý

| Module | Trách nhiệm |
| :-- | :-- |
| `src/data/crawler.py` | Duyệt DFS cây menu, GET trang đầu rồi POST `curPg` theo `GotoPage` và `[X trang]` trong `page_title`; chống lặp bằng `seen_hashes` và `max_pages_cap` (không dừng sớm theo `page_label`). Chuẩn hóa thứ tự cột bị đảo nội trang theo `folio_ref` qua `normalize_intra_page_folio_order()`, nối câu vắt trang qua `_should_merge_cross_page_segment()` cho `...`/`…` và `..` kèm guard dấu kết câu và tọa độ `*1*1`, và hỗ trợ tái dựng JSON thô từ HTML qua `rebuild_raw_json_from_pages()`. |
| `src/data/loaders.py` | Đọc `dvsktt_json`, `txt`, `tsv`, `xml` hoặc `nom_interleaved`; tính SHA-256 nguồn và gán `raw_locator` (`seg:i(folio)` / `para:i`). |
| `src/data/schema.py`, `src/data/__init__.py` | Định nghĩa `Provenance`, `SegmentRecord`, thoát `\n` thành `\\n` trong `to_flat_dict()` khi xuất TSV. |
| `src/data/cleaning.py`, `src/data/pipeline.py` | Chuẩn hóa NFC, xóa ký tự vô hình & `Cc` (gồm `\u009d`), tách chú thích bằng `FOOTNOTE_RE`, chuẩn hóa dấu câu Việt, dedup `adjacent`, audit CJK Ext A–J và PUA, ghi TSV + `*_report.json`. |
| `src/data/segmentation.py` | Tách câu Hán sau `。！？；` và tách câu Việt theo `VI_SENT_SPLIT_RE` (gồm dấu đóng ngoặc/nháy, mục đánh số `N-`, thiếu khoảng trắng trước chữ hoa, gạch đầu dòng liệt kê `-`), giữ `parent_segment_id` và xuất JSON đầu vào ChainAlign. |
| `src/build_dataset.py` | Điều phối dựng corpus (hỗ trợ `--offline` và `--rebuild-raw`), tự kiểm tra tính đầy đủ trang của JSON thô, tự đặt `PYTHONPATH=src` cho subprocess, phân loại `empty_from_source` và `duplicates`, bảo toàn `splits`/`gold_dataset` hiện có và xuất `data/manifest.json` đầy đủ hash và thống kê tổng. |

## 5. Tái lập và kiểm thử

Yêu cầu Python `>= 3.12`. Phần tiền xử lý lõi không cần gói ngoài (`dependencies = []`); bước crawler dùng nhóm tùy chọn `crawl` khai báo trong `pyproject.toml` (đã kiểm tra trên `.venv` với `requests 2.34.2`, `beautifulsoup4 4.15.0`):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install "requests>=2.34.2" "beautifulsoup4>=4.15.0"

# Chạy toàn bộ unit tests (17 tests)
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p "test_data.py" -v

# Tái lập toàn bộ data/processed/ và data/manifest.json OFFLINE từ snapshot thô (không cần PYTHONPATH)
.venv/bin/python src/build_dataset.py --offline

# Tái dựng lại JSON thô từ *_pages/*.html (áp dụng chuẩn hóa đảo cột folio_ref + nối vắt trang) rồi dựng lại toàn bộ data/processed/
.venv/bin/python src/build_dataset.py --offline --rebuild-raw

# Cào bù những mục thiếu trang/chưa có trên đĩa rồi dựng lại (cần mạng)
.venv/bin/python src/build_dataset.py

# Cào lẻ 1 mục theo slug
PYTHONPATH=src .venv/bin/python -m data.crawler --slug 14-Ky-nha-Ngo --page-delay 0.3
```

Kết quả chạy `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p "test_data.py" -v`:

```text
Ran 17 tests in 1.469s

OK
```

## 6. Lưu ý bàn giao & hạn chế còn lại

- **Trạng thái đồng bộ với tập Gold:** `manifest["splits"]` đã cố định (`2 dev` + `6 test`, `random_seed = 42`). Sau đợt sửa lỗi đảo cột `folio_ref`, hai tài liệu thuộc tập `test` là `dvsktt_64_uy_muc_de` (`N: 224 → 222`) và `dvsktt_86_gia_tong_my_hoang_de` (`N: 190 → 188`) đã được đồng bộ khớp hoàn toàn giữa `data/processed/`, `data/gold/*_gold.json`, `data/gold/annotation_audit.json`, `data/manifest.json` và `reports/gold_annotation.md`.
- **Các ngoại lệ đặc thù cấu trúc:**
  - `dvsktt_104_toan_thu_pham_le` (`N=48, M=12`, `r=0.1938`) có `target[4]` dài 4.479 ký tự vì bản dịch trên nguồn viết liền nhiều điều Phàm lệ không có dấu chấm kết thúc câu.
  - `dvsktt_105_ky_nien_muc_luc` (`N=121, M=196`, `r=0.1040` — thấp nhất corpus) là bảng mục lục niên biểu kèm nhiều năm dương lịch giải thích bằng tiếng Việt trong ngoặc vuông; trong đó chứa phần lớn các ca `. ` + chữ thường (`]. cộng ... năm].`) cùng 2 lỗi gõ nhầm nhãn tọa độ nguồn không phải đảo thứ tự nội dung (`[1b*02*02]` đứng trước `[1b*02*01]` trong cùng cột và `[5a*01*01]` gõ nhầm cho `[5b*01*01]` đầu trang `5b`).
  - `r` giữa các tài liệu dao động từ `0,1040` (`105_ky_nien_muc_luc`) tới `0,2225` (`61_thanh_tong_thuan_hoang_de_ha`, `N=1000, M=1041`).
- **4 đoạn thô khuyết `lzh_raw` từ HTML nguồn:** `dvsktt_57_thai_tong_cao_hoang_de` (`seg:641`, `[39a*9*18]`), `dvsktt_62_hien_tong_due_hoang_de` (`seg:5` `[1a*4*31]` và `seg:12` `[1b*3*27]`), `dvsktt_64_uy_muc_de` (`seg:36`, `[41a*6*18]`) đều có thẻ `<span class=hnTextSpaced></span>` rỗng ngay trên HTML nguồn nên được loader bỏ qua. (Ca thứ 5 trước đây ở `14_ky_nha_ngo` đã tự nối vào trang tiếp theo khi cào lại đủ 14 trang.)
- **Cắt cụt cột `Dịch Quốc Ngữ` ở cuối một số trang HTML trên `nomfoundation.org`:** Khi kiểm toán sâu các bài thuộc tập Gold, phát hiện một số trang HTML nguồn bị server cắt cụt phần cuối ô dịch nghĩa (VD: bài `14` `page_011→012`, bài `31` `page_004→005` & `page_007→008`, bài `43` tại 7 ranh giới trang); các chữ bị mất không tồn tại trong HTML gốc nên không thể khôi phục bằng tiền xử lý tự động.
- **Điều khoản nguồn:** `manifest["license_or_terms"]` ghi rõ nguồn mang bản quyền *Hội Bảo Tồn Di Sản Chữ Nôm (1999–2026)*; cần xác minh điều khoản trước khi tái phân phối dữ liệu thô/sạch ra ngoài nội bộ dự án.
