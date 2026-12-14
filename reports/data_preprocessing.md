# Báo cáo dữ liệu và tiền xử lý Đại Việt Sử Ký Toàn Thư

## 1. Nguồn và phạm vi

Corpus lấy từ bản số hóa *Đại Việt Sử Ký Toàn Thư* (DVSKTT) của [Hội Bảo tồn Di sản chữ Nôm](https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext?uiLang=vn). Crawler duyệt cây PHP Layers Menu theo cấp bộ → kỷ (nếu có) → mục văn bản. Một mục có thể chứa nhiều trang mộc bản. Tên thư mục được chuyển thành ASCII, ví dụ `data/raw/dvsktt/ban_ky_toan_thu/ky_nha_tran/`.

**72/73 mục cào và xử lý thành công**, tức có đủ hai luồng văn bản để xuất đầu vào ChainAlign. Mục còn lại, [`dvsktt_51_thieu_de` (Thiếu Đế)](https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext/51-Thieu-De?uiLang=vn), thuộc Bản kỷ toàn thư / Kỷ nhà Trần, **trống từ nguồn trong bản chụp đã lưu**: có `page_000.html` nhưng không có hai khối văn bản cần trích; JSON thô có `segments: []` và `dich_nghia_paragraphs: []`. Hai report của mục này đều ghi 0 đoạn đọc và 0 đoạn xuất. Pipeline vẫn ghi report nhưng không sinh TSV rỗng; bước xuất câu không tìm thấy `51_thieu_de_lzh.tsv`, nên manifest ghi lỗi và mục này không có JSON ChainAlign.

Bản kỷ toàn thư có 27 mục: 4 mục trực thuộc, 9 mục Kỷ nhà Lý, 13 mục Kỷ nhà Trần (12 thành công), và 1 mục Kỷ Lê Hoàng Triều. Các mục còn lại phân bố theo bảng dưới. Nguồn lưu ba lớp văn bản: Hán văn (`lzh/original`), phiên âm Hán–Việt (`vi/phien_am`) và dịch nghĩa (`vi/dich_nghia`). Bộ dữ liệu bàn giao chỉ ghép **Hán văn → dịch nghĩa**; phiên âm được giữ trong JSON thô, không tính vào thống kê đầu vào.

## 2. Thống kê toàn corpus

Đã đọc toàn bộ **72** tệp `data/processed/*_chainalign_input.json` và **146** tệp `data/processed/*_report.json` (73 mỗi luồng, gồm hai report bằng 0 của Thiếu Đế). Đối chiếu `doc_id`, đường dẫn, `N`, `M` và `r` của từng đầu vào với `data/manifest.json`; kiểm tra số phần tử trong hai mảng và tổng `len(text)` với các trường thống kê. SHA-256 của 72 JSON thô thành công khớp manifest.

| Bộ | Thành công / mục | N câu Hán | M câu dịch | Ký tự Hán | Ký tự dịch | r | Chú thích |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Quyển Thủ | 7/7 | 494 | 562 | 11.954 | 63.836 | 0,1873 | 112 |
| Ngoại kỷ toàn thư | 14/14 | 1.701 | 1.649 | 28.568 | 152.400 | 0,1875 | 284 |
| Bản kỷ toàn thư | 26/27 | 7.320 | 7.519 | 125.131 | 661.962 | 0,1890 | 1.469 |
| Bản kỷ thực lục | 11/11 | 6.001 | 5.728 | 121.421 | 616.347 | 0,1970 | 856 |
| Bản kỷ tục biên | 14/14 | 5.369 | 5.021 | 105.010 | 526.750 | 0,1994 | 927 |
| **Toàn corpus** | **72/73** | **20.885** | **20.479** | **392.084** | **2.021.295** | **0,1940** | **3.648** |

`r` là tổng số ký tự nguồn chia tổng số ký tự đích trên các câu đã xuất; toàn cục là `392084 / 2021295 ≈ 0.19397663`, không phải trung bình của 72 tỷ lệ tài liệu. Độ dài dùng `len(text)` của Python sau khi cắt khoảng trắng hai đầu câu: tính cả dấu câu và khoảng trắng bên trong, không phải số token.

| Luồng | Đoạn loader trả về | Rỗng sau làm sạch | Trùng phát hiện | Đoạn TSV xuất | Chú thích tách |
| :-- | --: | --: | --: | --: | --: |
| Hán văn | 20.885 | 0 | 0 | 20.885 | 0 |
| Dịch nghĩa | 578 | 4 | 0 | 574 | 3.648 |

`total_footnotes_extracted` đếm số lần regex bắt được dấu/chỉ báo chú thích trên các đoạn **được xuất**, không phải số chú thích độc nhất hay số nội dung chú giải tải về. Tọa độ mộc bản Hán thường đã được crawler tách vào `folio_ref`, nên không xuất hiện trong số chú thích của luồng Hán.

### CJK hiếm và vùng sử dụng riêng (PUA)

- **Từ report:** tổng `unique_rare_cjk_count` của Hán văn là **1.325** (mỗi mã chỉ đếm một lần trong mỗi tài liệu, có thể lặp giữa tài liệu); dịch nghĩa là **0**. Hợp các `unique_rare_cjk_sample` cho **289 mã khác nhau**, ví dụ `㐮`, `㫖`, `㸔`, `䏻`, `𠬠`, `𠱾`, `𥘉`, `𦾔`, `𭓇` trong report của `100_tuc_bien_tu`. Có **3 report** bị cắt mẫu ở 50 ký tự, nên 289 không phải số mã hiếm đầy đủ.
- **Đếm lại từ toàn bộ câu đã xuất:** áp đúng các dải của `detect_rare_cjk()` (`U+3400–U+4DBF`, `U+F900–U+FAFF`, `U+20000–U+323AF`) cho **297 mã khác nhau** ở nguồn và **0** ở đích.
- **PUA không nằm trong bộ đếm của report.** Quét `text` trong cả 72 JSON theo nhóm Unicode `Co` cho **82 mã PUA khác nhau, 1.060 lượt xuất hiện** ở nguồn; đích không có. Ví dụ: `U+F0C47` (147 lượt), `U+F0C51` (140), `U+F0C50` (120), `U+F060A` (83); `U+F09C7` có ở `source[35]` của `100_tuc_bien_tu`. Các ký tự này vẫn có trong văn bản đầu ra.

## 3. Kiến trúc và quyết định tiền xử lý

| Module | Trách nhiệm |
| :-- | :-- |
| `src/data/crawler.py` | Duyệt DFS cây menu, GET trang đầu rồi POST `curPg` cho các trang tiếp theo theo chỉ số `GotoPage`; dừng khi trùng nhãn/hash trang hoặc chạm giới hạn. Lưu HTML tại `<slug>_pages/page_NNN.html`, kèm hash và nhãn trang trong JSON thô theo schema hiện tại. |
| `src/data/loaders.py` | Đọc `dvsktt_json`, `txt`, `tsv`, `xml` hoặc `nom_interleaved`; tính SHA-256 của file nguồn. Loader DVSKTT lấy Hán/phiên âm từ `segments` (`seg:i(folio)` nếu có tọa độ) và dịch nghĩa từ `dich_nghia_paragraphs` (`para:i`). |
| `src/data/schema.py`, `src/data/__init__.py` | Định nghĩa `Provenance`, `SegmentRecord`, cách làm phẳng bản ghi TSV; công khai các hàm và kiểu dữ liệu dùng lại của package. |
| `src/data/cleaning.py`, `src/data/pipeline.py` | Làm sạch từng luồng, bỏ đoạn rỗng, đánh dấu và mặc định bỏ bản sao liền kề, ghi TSV và JSON kiểm toán theo luồng. |
| `src/data/segmentation.py` | Tách từng `clean_text` thành câu theo ngôn ngữ, giữ liên kết tới đoạn cha và xuất cặp tài liệu cùng thống kê. |
| `src/build_dataset.py` | Điều phối toàn bộ mục: đọc menu trực tuyến, tái dùng JSON thô nếu đã có, gọi `data.pipeline` cho hai luồng, xuất JSON câu và ghi lại manifest gồm các mục thành công/lỗi. |

**Trích và nối trang.** Crawler lấy Hán văn từ `span.hnTextSpaced`, tọa độ từ liên kết mộc bản và phiên âm từ text đi kèm. Với dịch nghĩa, crawler bỏ tiêu đề/điều hướng, đổi `<br>` thành xuống dòng và giữ text của thẻ nội tuyến như `[Chú giải]`. Nếu phiên âm cuối trang có `...` hoặc `…`, crawler nối đoạn Hán/phiên âm kế tiếp và ghép các tọa độ bằng `+`. Với dịch nghĩa, crawler bỏ C1 khi *kiểm tra* đuôi đoạn; nếu đuôi không có dấu kết thúc theo regex (`. ! ? … :`, có thể theo sau bởi dấu đóng), đoạn đầu trang sau được ghép vào.

**Làm sạch.** Chuẩn hóa NFC, bỏ BOM/ký tự vô hình đã liệt kê và ký tự điều khiển `Cc` (giữ xuống dòng/tab đến bước quy khoảng trắng). Tách các dấu chú thích khớp regex như `[Chú giải]`, `[1]`, `(1)`, `【註：…】` hoặc tọa độ `[1a*1*1]` nếu có trong text. Không xóa mọi ngoặc vuông. Với tiếng Việt, chuẩn hóa một số dấu câu toàn chiều rộng/dấu ngoặc kép cong và bỏ khoảng trắng trước dấu câu; giữ dấu câu Hán. Dedup mặc định `adjacent` so sánh text đã làm sạch của các đoạn kề nhau; `global` là tùy chọn, không dùng cho lần dựng mặc định.

**Tách câu.** Luồng Hán tách sau `。！？；`; nếu không có các dấu này thì giữ đơn vị mộc bản đã trích/nối. Luồng Việt tách tại khoảng trắng sau `. ! ? …` khi ký tự tiếp theo thuộc nhóm chữ hoa hoặc dấu mở được liệt kê. Regex hiện tại đã thêm `\-–—` vào nhóm nhìn trước: mẫu `. -Quang tiến…` tách trước dấu `-`, vẫn giữ dấu gạch ở đầu câu mới và không tách dấu nối nội từ như `đào-âm`. Trong `100_tuc_bien_tu`, `target[18]` bắt đầu bằng `-Quang tiến…`, `target[19]` bắt đầu bằng `-Hoằng tín…`; đầu ra hiện có **N = 42, M = 39**, 938/4.397 ký tự, `r = 0.2133`.

### Schema bàn giao

- **JSON thô:** định danh, tên mục, `hierarchy`, `section`, `source_url`, tiêu đề trang; `segments` gồm `lzh_raw`, `phien_am_raw`, `folio_ref`; `dich_nghia_paragraphs` là mảng chuỗi. Schema crawler hiện tại có `total_pages_crawled` và `pages` (chỉ số, nhãn, đường dẫn HTML và SHA-256). Hai JSON thô `29_thai_to_hoang_de` và `30_thai_tong_hoang_de` dùng schema cũ với `raw_html_path`/`raw_html_sha256` cấp tài liệu, không có `total_pages_crawled`.
- **TSV:** `segment_id` (`<doc_id>_<lang>_<variant>_<số thứ tự 6 chữ số>`), `lang`, `variant`, `raw_text`, `clean_text`, `footnotes` (nối bằng ` || `), `rare_chars` (chuỗi ký tự duy nhất trong đoạn), `is_duplicate`, và `prov_doc_id`, `prov_source_path`, `prov_source_sha256`, `prov_source_format`, `prov_section`, `prov_raw_locator`.
- **JSON kiểm toán:** `doc_id`, `lang`, `variant`, `input_path`, số đoạn đọc/rỗng/trùng/xuất, số chú thích, số mã CJK hiếm và mẫu tối đa 50 mã.
- **JSON ChainAlign:** `doc_id`, `N_source_sentences`, `M_target_sentences`, `total_src_chars`, `total_tgt_chars`, `corpus_char_ratio_r` (làm tròn 4 chữ số thập phân), `source`, `target`. Mỗi câu có `sent_idx` (từ 0, riêng mỗi luồng), `doc_id`, `lang`, `variant`, `text`, `char_len`, `parent_segment_id`, `prov_raw_locator`. Dùng `parent_segment_id` để quay lại TSV và lấy provenance đầy đủ.
- **Manifest:** metadata nguồn, `total_expected`, `total_processed`, `failed` và `documents`. Mỗi mục thành công lưu phân cấp, URL, đường dẫn/hash JSON thô, đường dẫn JSON đầu vào và `N_lzh`, `M_vi`, `char_ratio_r`.

## 4. Tái lập và kiểm thử

Chạy từ thư mục gốc với Python ≥ 3.12. Nếu chưa có môi trường, tạo bằng `python3 -m venv .venv` và cài `.venv/bin/python -m pip install requests beautifulsoup4` (hai dependency crawler không được khai báo trong `pyproject.toml`); môi trường đã kiểm tra có `requests` 2.34.2 và `beautifulsoup4` 4.15.0.

```bash
# Dựng toàn corpus: truy cập menu trực tuyến, dùng lại JSON thô nếu có,
# tải những mục còn thiếu và ghi lại data/processed/ cùng data/manifest.json.
PYTHONPATH=src .venv/bin/python src/build_dataset.py

# Chỉ cào một mục (có thể ghi đè snapshot của mục đó).
PYTHONPATH=src .venv/bin/python -m data.crawler --slug 100-Tuc-bien-tu --page-delay 0.3
```

Ví dụ tái lập **ngoại tuyến** từ JSON có sẵn, ghi kết quả vào thư mục riêng để không thay đổi snapshot:

```bash
PYTHONPATH=src .venv/bin/python -m data.pipeline \
  --input data/raw/dvsktt/quyen_thu/100_tuc_bien_tu.json \
  --output data/repro/100_tuc_bien_tu_lzh.tsv \
  --report data/repro/100_tuc_bien_tu_lzh_report.json \
  --doc-id dvsktt_100_tuc_bien_tu --lang lzh --variant original --format dvsktt_json

PYTHONPATH=src .venv/bin/python -m data.pipeline \
  --input data/raw/dvsktt/quyen_thu/100_tuc_bien_tu.json \
  --output data/repro/100_tuc_bien_tu_dich_nghia.tsv \
  --report data/repro/100_tuc_bien_tu_dich_nghia_report.json \
  --doc-id dvsktt_100_tuc_bien_tu --lang vi --variant dich_nghia --format dvsktt_json

PYTHONPATH=src .venv/bin/python -m data.segmentation \
  --src-tsv data/repro/100_tuc_bien_tu_lzh.tsv \
  --tgt-tsv data/repro/100_tuc_bien_tu_dich_nghia.tsv \
  --out-json data/repro/100_tuc_bien_tu_chainalign_input.json
```

Lần kiểm tra này không cào lại nguồn. Đã chạy các hàm làm sạch và tách câu tương ứng cho mục mẫu trong thư mục tạm; hai report và JSON ChainAlign tạo lại khớp từng byte với các tệp hiện có.

Lệnh unit test đã chạy:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p "test_data.py" -v
```

```text
test_cleaning_idempotency (test_data.TestDataCleaning.test_cleaning_idempotency) ... ok
test_duplicate_modes (test_data.TestDataCleaning.test_duplicate_modes) ... ok
test_dvsktt_dich_nghia_chu_giai_and_c1_control (test_data.TestDataCleaning.test_dvsktt_dich_nghia_chu_giai_and_c1_control) ... ok
test_dvsktt_han_folio_and_rare_variant (test_data.TestDataCleaning.test_dvsktt_han_folio_and_rare_variant) ... ok
test_sentence_segmentation_vi_and_lzh (test_data.TestDataCleaning.test_sentence_segmentation_vi_and_lzh) ... ok
test_unicode_nfc_and_invisible_chars (test_data.TestDataCleaning.test_unicode_nfc_and_invisible_chars) ... ok
test_end_to_end_xml_and_provenance (test_data.TestDataPipelineEndToEnd.test_end_to_end_xml_and_provenance) ... ok
test_nom_interleaved_split_and_provenance (test_data.TestDataPipelineEndToEnd.test_nom_interleaved_split_and_provenance) ... ok

----------------------------------------------------------------------
Ran 8 tests in 0.011s

OK
```

## 5. Lưu ý bàn giao

- **Cặp tài liệu, không phải cặp câu chuẩn.** `source`/`target` không chứa liên kết gold hay split đánh giá. Không ghép theo cùng `sent_idx` và không giả định 1:1: chẳng hạn `100_tuc_bien_tu` có 42/39 câu, còn `dvsktt_104_toan_thu_pham_le` có 48/12. Đánh giá căn chỉnh cần dữ liệu gán nhãn riêng.
- **Tỷ lệ độ dài thay đổi theo tài liệu.** Trong đầu ra hiện tại, `r` theo mục dao động từ khoảng 0,1040 (`dvsktt_105_ky_nien_muc_luc`) tới 0,2225 (`dvsktt_61_thanh_tong_thuan_hoang_de_ha`). Khi dùng cửa sổ tìm kiếm hoặc độ dài để lọc ứng viên, không coi tỷ lệ toàn cục là tỷ lệ cố định của mọi mục.
- **Ranh giới câu và nối trang là heuristic.** Luật tiếng Việt có thể bỏ sót ranh giới nếu sau dấu câu là chữ thường hoặc không có khoảng trắng; Hán văn không chấm câu phụ thuộc vào đơn vị mộc bản. Suite hiện có không test riêng mẫu dấu gạch hay crawler/phân trang; mẫu dấu gạch đã được kiểm tra trên đầu ra thực tế. Kiểm tra thủ công các mục nhiều liệt kê trước khi chọn giới hạn gộp câu.
- **Giữ nguyên mã hiếm và PUA khi truy vết.** Kiểm tra độ phủ tokenizer, `[UNK]` và khả năng hiển thị trước khi dùng embedding; số mã Unicode không cho biết tokenizer thực sự xử lý chúng ra sao. Không thay ký tự PUA bằng chữ phỏng đoán.
- **Dùng snapshot đã đối chiếu để so sánh thí nghiệm.** `src/build_dataset.py` luôn truy cập mục lục và có thể ghi lại đầu ra; bỏ qua crawl nếu JSON thô đã có không có nghĩa là dữ liệu nguồn đã cập nhật. Dùng danh sách `documents` và hash trong manifest, không coi mọi report là tài liệu có thể căn chỉnh. Manifest không ghi giấy phép; cần xác minh điều khoản nguồn trước khi phân phối lại corpus.
