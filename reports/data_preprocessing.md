Đã đủ 100% dữ kiện thực tế. Dưới đây là bản cập nhật hoàn chỉnh cho **`reports/data_preprocessing.md`** và **`data/manifest.json`** khớp với đúng trạng thái repo của bạn hiện tại.

---

### 1. Nội dung cập nhật `reports/data_preprocessing.md`

```markdown
# Báo cáo Giai đoạn Data Crawler, Loader & Preprocessing (`src/data`)

## 1. Nguồn dữ liệu & Phạm vi
* **Corpus:** *Đại Việt Sử Ký Toàn Thư* (DVSKTT) — Hội Bảo tồn Di sản chữ Nôm (Nom Foundation).
* **URL:** `https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext?uiLang=vn`
* **Cấu trúc phân cấp:** Cây mục lục gồm **73 mục/quyển** chia theo 5 bộ chính (*Quyển Thủ*, *Ngoại kỷ toàn thư*, *Bản kỷ toàn thư* — gồm các thư mục con *Kỷ nhà Lý*, *Kỷ nhà Trần*, *Kỷ Lê Hoàng Triều*, *Bản kỷ thực lục*, *Bản kỷ tục biên*).
* **Phân luồng dữ liệu:** Văn bản trên nguồn gốc gồm 3 lớp nội dung, được tách thành 3 luồng độc lập:
  1. `lang="lzh"`, `variant="original"`: Nguyên văn chữ Hán (đầu vào nguồn).
  2. `lang="vi"`, `variant="dich_nghia"`: Bản dịch nghĩa tiếng Việt hiện đại (đầu vào đích chính).
  3. `lang="vi"`, `variant="phien_am"`: Bản phiên âm Hán–Việt (dữ liệu phụ trợ phục vụ đối chiếu).
* **Provenance:** Toàn bộ thông tin nguồn, tham số tiền xử lý và mã băm `SHA-256` của dữ liệu thô được lưu tại `data/manifest.json`. Thư mục `data/raw/` là chỉ đọc, không ghi đè dữ liệu gốc.

## 2. Kiến trúc Module & Schema đầu ra
Mã nguồn đặt tại `src/data/` (chạy với `PYTHONPATH=src`), tài liệu hướng dẫn chạy lưu tại `reports/Hướng dẫn chạy Data Pipeline (DVSKTT).md`:

* `src/data/crawler.py`: Quét đệ quy cây menu PHP Layers Menu (đủ 73/73 mục), tải đủ các tờ mộc bản phân trang qua `POST curPg`, lưu bản chụp `.html` từng trang vào `<slug>_pages/`, tự động nối câu vắt qua trang (`1a -> 1b -> 2a`) và xuất cấu trúc thô ra file `<slug>.json`.
* `src/data/schema.py`: Định nghĩa `Provenance` và `SegmentRecord`.
* `src/data/loaders.py`: Hỗ trợ đọc đa định dạng (`dvsktt_json`, `txt`, `tsv`, `xml`, `nom_interleaved`) và tự động tính mã băm `SHA-256` của file nguồn.
* `src/data/cleaning.py`: Chuẩn hóa Unicode NFC, loại bỏ ký tự điều khiển ẩn (C0/C1), tách chú thích/ký hiệu mộc bản sang metadata, phát hiện & giữ nguyên ký tự Hán/Nôm hiếm, đánh dấu trùng lặp.
* `src/data/pipeline.py`: CLI chạy toàn bộ quy trình làm sạch, xuất file `.tsv` chuẩn hóa và file kiểm toán `*_report.json`.
* `src/data/segmentation.py`: Đọc cặp file `.tsv` sạch, tách đoạn văn thành danh sách câu nguồn/đích ($s_{0..N-1}$, $t_{0..M-1}$), tính tỷ lệ ký tự `corpus_char_ratio_r` và xuất file `*_chainalign_input.json`.

**Cấu trúc bảng `.tsv` trung gian (sau bước làm sạch):**
| Cột | Ý nghĩa |
| :--- | :--- |
| `segment_id` | Định danh duy nhất (`<doc_id>_<lang>_<variant>_<stt>`) |
| `lang`, `variant` | Ngôn ngữ (`lzh`/`vi`) và lớp văn bản (`original`/`phien_am`/`dich_nghia`) |
| `raw_text`, `clean_text` | Văn bản trước và sau khi làm sạch |
| `footnotes` | Cước chú và ký hiệu mộc bản đã tách riêng (phân cách bởi `\|\|`) |
| `rare_chars` | Danh sách ký tự CJK hiếm xuất hiện trong đoạn |
| `prov_doc_id`, `prov_source_path`, `prov_source_sha256`, `prov_source_format`, `prov_section`, `prov_raw_locator` | Thông tin truy xuất ngược chính xác về đoạn/tọa độ mộc bản trong file nguồn |

## 3. Các quyết định tiền xử lý & Xử lý nhiễu thực tế
* **Xử lý phân trang & Nối câu vắt trang:** Trên Nom Foundation, một bài được chia thành nhiều tờ mộc bản (`1a`, `1b`, `2a`...) và câu văn thường bị cắt ngang giữa hai tờ. Crawler tự động nối câu Hán/Phiên âm khi cuối trang trước có dấu `...` (và gộp tọa độ mộc bản như `[1a*7*12]+[1b*1*1]+[2a*1*1]`), đồng thời nối đoạn Dịch Quốc Ngữ khi cuối trang trước chưa có dấu kết thúc câu.
* **Chuẩn hóa Unicode (`NFC`) & Ký tự ẩn:** Đưa toàn bộ văn bản về dạng `NFC`; loại bỏ BOM (`\ufeff`), zero-width space (`\u200b`) và các ký tự điều khiển C0/C1 (ví dụ lỗi mã hóa `\u009d` xuất hiện sau cụm `"đào-âm, đế-hổ"`).
* **Tách cước chú & Ký hiệu mộc bản:** Bóc tách tọa độ mộc bản (`[1a*1*1]`, `[1a*6*3]`) vào `prov_raw_locator` / `footnotes` và tách thẻ `[Chú giải]`, `[1]`, `【註：...】` sang cột `footnotes` (chỉ ngắt dòng tại `<br>`, không làm gãy dấu chấm câu khi gặp thẻ inline `<a>[Chú giải]</a>`).
* **Ký tự Hán/Nôm hiếm:** Giữ nguyên các ký tự thuộc khối CJK Extension A–H / Compatibility trong `clean_text` và ghi nhận vào `rare_chars` để kiểm tra tỷ lệ `[UNK]` trên mô hình embedding.
* **Khử trùng lặp (`adjacent`):** Chỉ loại bỏ các dòng trùng lặp liền kề do lỗi crawl/sao chép, bảo toàn các cụm mở đầu niên hiệu lặp hợp lệ ở các đoạn sử khác nhau.

## 4. Hướng dẫn tái lập (Reproducibility)
Chạy từ thư mục gốc của repository:

```bash
# 1. Chạy bộ kiểm thử đơn vị (unittest)
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p "test_data.py" -v

# 2. Cào đủ trang một bài mẫu
PYTHONPATH=src .venv/bin/python -m data.crawler --slug 100-Tuc-bien-tu --page-delay 0.3

# 3. Làm sạch luồng Hán văn (lzh) và Dịch nghĩa (vi)
PYTHONPATH=src .venv/bin/python -m data.pipeline \
  --input data/raw/dvsktt/quyen_thu/100_tuc_bien_tu.json \
  --output data/processed/100_tuc_bien_tu_lzh.tsv \
  --report data/processed/100_tuc_bien_tu_lzh_report.json \
  --doc-id dvsktt_100_tuc_bien_tu \
  --lang lzh --variant original --format dvsktt_json

PYTHONPATH=src .venv/bin/python -m data.pipeline \
  --input data/raw/dvsktt/quyen_thu/100_tuc_bien_tu.json \
  --output data/processed/100_tuc_bien_tu_dich_nghia.tsv \
  --report data/processed/100_tuc_bien_tu_dich_nghia_report.json \
  --doc-id dvsktt_100_tuc_bien_tu \
  --lang vi --variant dich_nghia --format dvsktt_json

# 4. Tách câu và xuất file đầu vào chuẩn
PYTHONPATH=src .venv/bin/python -m data.segmentation \
  --src-tsv data/processed/100_tuc_bien_tu_lzh.tsv \
  --tgt-tsv data/processed/100_tuc_bien_tu_dich_nghia.tsv \
  --out-json data/processed/100_tuc_bien_tu_chainalign_input.json

```

## 5. Bằng chứng kiểm thử & Kết quả chạy thực tế

* **Unit Tests (`tests/test_data.py`):** `Ran 8 tests in 0.008s — OK` (kiểm tra NFC, ký tự ẩn C0/C1, tách thẻ mộc bản `[1a*6*3]`, tách `[Chú giải]`, bảo toàn chữ dị thể CJK Ext, tính lũy đẳng `clean(clean(x)) == clean(x)`, dedup `adjacent`/`global`, tách câu `vi`/`lzh`, và end-to-end XML/Interleaved).
* **Kiểm tra cấu trúc mục lục:** Quét đủ **73/73 mục** kèm phân cấp 2 tầng (*Quyển Thủ*: 7, *Ngoại kỷ toàn thư*: 14, *Bản kỷ toàn thư*: 4 + *Kỷ nhà Lý*: 9 + *Kỷ nhà Trần*: 13 + *Kỷ Lê Hoàng Triều*: 1, *Bản kỷ thực lục*: 11, *Bản kỷ tục biên*: 14).
* **Kết quả chạy thực tế trọn vẹn 12/12 trang bài mẫu `100-Tuc-bien-tu`:**

| Giai đoạn / Luồng | Đầu vào đọc | Đầu ra xuất | Chú thích tách ra | Ký tự CJK hiếm phát hiện |
| --- | --- | --- | --- | --- |
| Hán văn (`lzh` / `original`) | 42 đoạn | 42 đoạn | 0 (tọa độ mộc bản lưu ở `prov_raw_locator`) | 9 (`㐮`, `㫖`, `㸔`, `䏻`, `𠬠`, `𠱾`, `𥘉`, `𦾔`, `𭓇`) |
| Dịch nghĩa (`vi` / `dich_nghia`) | 5 đoạn | 5 đoạn | 6 (`[Chú giải]`) + xóa `\u009d` | 0 |
| Tách câu (`segmentation`) | 42 `lzh` / 5 `vi` | `N = 42`, `M = 21` | — | `total_src_chars = 938`, `total_tgt_chars = 4415`, `char_ratio_r = 0.2125` |

* **Ví dụ nối câu qua trang & làm sạch:**
* *Hán văn (`source[5]`, `seg:6([1a*7*12]+[1b*1*1]+[2a*1*1])`):* Tự động nối liền mạch 3 tờ mộc bản thành câu hoàn chỉnh 94 chữ bắt đầu bằng `迨至我朝玄宗穆皇帝臨御之𥘉...`.
* *Dịch nghĩa (`target[3]` → `target[4]`):* Tách sạch `[Chú giải]` và `\u009d`, giữ nguyên dấu chấm cuối `"đào-âm, đế-hổ".` và nối liền câu `Kịp đến triều ta, Huyền Tông Mục Hoàng Đế...` qua ranh giới trang `1a -> 1b`.



## 6. Hạn chế hiện tại & Lưu ý cho giai đoạn tiếp theo

1. **Tách câu danh sách liệt kê dùng dấu gạch ngang (`-`):** Trong `100-Tuc-bien-tu`, phần liệt kê chức danh quan lại cuối bản dịch viết liền trên cùng một đoạn bằng mẫu `. -Quang tiến...`, `. -Hoằng tín...`. Luật tách câu tiếng Việt hiện tại chưa cắt trước dấu `-` nên gom dồn `target[17..19]` (tương ứng 11, 8 và 2 câu Hán văn), cần bổ sung quy tắc xử lý danh sách liệt kê để tránh vượt ngưỡng gộp câu $k + l \le 5$ và lệch cửa sổ chéo $15\%$.
2. **Ký tự vùng Private Use Area (PUA):** Phát hiện 1 ký tự PUA (`U+F09C7` trong `source[35]`) thuộc font riêng của Nom Foundation chưa nằm trong bộ đếm `detect_rare_cjk()`; cần mở rộng bộ đếm thêm vùng PUA (`U+E000..U+F8FF`, `U+F0000..U+FFFFD`) để thống kê đầy đủ.
3. **Đặc thù lệch cấu trúc tự nhiên giữa bản gốc và bản dịch:** Bản dịch nghĩa khuyết tiêu đề đầu bài (`source[0]`: `大越史記續編序` → 1:0), lược sót 2 dòng chức danh quan lại ở cuối bài (`source[31..32]` → 2:0), và chèn thêm chú thích giải nghĩa của dịch giả trong ngoặc vuông (`[Trịnh Tạc]`, `[1533 - 1662]`, `[tháng 11]`).