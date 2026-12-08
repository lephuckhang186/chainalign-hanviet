# Báo cáo Giai đoạn Data Loader & Preprocessing (`src/data`)

## 1. Nguồn dữ liệu & Phạm vi
* **Corpus:** *Đại Việt Sử Ký Toàn Thư* (DVSKTT) — Hội Bảo tồn Di sản chữ Nôm (Nom Foundation).
* **URL:** `https://nomfoundation.org/nom-project/history-of-greater-vietnam/Fulltext?uiLang=vn`
* **Cấu trúc nguồn & Phân luồng:** Văn bản trên nguồn gốc gồm 3 lớp nội dung, được tách thành 3 luồng chuẩn hóa độc lập:
  1. `lang="lzh"`, `variant="original"`: Nguyên văn chữ Hán (đầu vào nguồn cho ChainAlign).
  2. `lang="vi"`, `variant="dich_nghia"`: Bản dịch nghĩa tiếng Việt hiện đại (đầu vào đích chính cho ChainAlign).
  3. `lang="vi"`, `variant="phien_am"`: Bản phiên âm Hán–Việt (dữ liệu phụ trợ phục vụ đối chiếu và phân tích lỗi).
* **Provenance:** Toàn bộ thông tin nguồn, tham số tiền xử lý và mã băm `SHA-256` của từng file gốc được lưu tại `data/manifest.json`.

## 2. Kiến trúc Module & Schema đầu ra
* `src/data/schema.py`: Định nghĩa `Provenance` và `SegmentRecord`.
* `src/data/loaders.py`: Hỗ trợ đọc `txt`, `tsv`, `xml` và `nom_interleaved` (tự động tách 2 dòng Hán / Phiên âm xen kẽ khi copy từ trang Nom Foundation), tự động tính `SHA-256` file gốc.
* `src/data/cleaning.py`: Chuẩn hóa Unicode, bóc tách chú thích/ký hiệu mộc bản, thống kê ký tự Hán/Nôm hiếm và đánh dấu trùng lặp.
* `src/data/pipeline.py`: CLI chạy toàn bộ quy trình tái lập, xuất file `.tsv` và file kiểm toán `*_report.json`.

**Cấu trúc bảng `.tsv` bàn giao cho bước tiếp theo:**
| Cột | Ý nghĩa |
| :--- | :--- |
| `segment_id` | Định danh duy nhất (`<doc_id>_<lang>_<variant>_<stt>`) |
| `lang`, `variant` | Ngôn ngữ (`lzh`/`vi`) và lớp văn bản (`original`/`phien_am`/`dich_nghia`) |
| `raw_text`, `clean_text` | Văn bản trước và sau khi làm sạch |
| `footnotes` | Cước chú và ký hiệu mộc bản đã tách riêng (phân cách bởi `\|\|`) |
| `rare_chars` | Danh sách ký tự CJK hiếm xuất hiện trong đoạn |
| `prov_doc_id`, `prov_source_path`, `prov_source_sha256`, `prov_source_format`, `prov_section`, `prov_raw_locator` | Thông tin truy xuất ngược chính xác về dòng/thẻ trong file raw |

## 3. Các quyết định tiền xử lý & Xử lý nhiễu thực tế
* **Chuẩn hóa Unicode (`NFC`) & Ký tự ẩn:** Đưa toàn bộ văn bản về dạng tổ hợp chuẩn `NFC`; loại bỏ BOM (`\ufeff`), zero-width space (`\u200b`) và các ký tự điều khiển C0/C1 (ví dụ lỗi mã hóa `\u009d` xuất hiện ngay sau cụm `"đào-âm, đế-hổ"` trong bản dịch nghĩa).
* **Tách cước chú & Ký hiệu mộc bản:** Bóc tách các thẻ vị trí mộc bản dạng `[1a*1*1]`, `[1a*6*3]` ở bản Hán và thẻ `[Chú giải]`, `[1]`, `【註：...】` ở bản dịch sang cột `footnotes` để không làm sai lệch biểu diễn ngữ nghĩa hoặc lệch biên câu khi gióng hàng.
* **Ký tự Hán/Nôm hiếm:** Không xóa các ký tự thuộc khối CJK Extension A–H / Compatibility; giữ nguyên trong `clean_text` và ghi nhận vào `rare_chars` để kiểm tra tỷ lệ token `[UNK]` trên LaBSE ở bước Embedding.
* **Khử trùng lặp (`adjacent`):** Chỉ loại bỏ các dòng trùng lặp liền kề do lỗi sao chép/crawl, bảo toàn các cụm mở đầu niên hiệu lặp lại hợp lệ ở các đoạn sử khác nhau.

## 4. Hướng dẫn tái lập (Reproducibility)
Chạy từ thư mục gốc của repository:

```bash
# 1. Chạy toàn bộ bộ kiểm thử đơn vị (unittest)
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p "test_data.py" -v

# 2. Chạy pipeline trên dữ liệu mẫu (ví dụ luồng Hán văn)
PYTHONPATH=src .venv/bin/python -m data.pipeline \
  --input data/raw/100_tuc_bien_tu_han_phienam.txt \
  --output data/processed/100_tuc_bien_tu_lzh.tsv \
  --report data/processed/100_tuc_bien_tu_lzh_report.json \
  --doc-id dvsktt_100_tuc_bien_tu --section 100-Tuc-bien-tu \
  --lang lzh --variant original --format nom_interleaved
```

## 5. Bằng chứng kiểm thử & Kết quả chạy thực tế

* **Unit Tests:** `Ran 7 tests in 0.012s — OK` (kiểm tra NFC, ký tự ẩn C0/C1, tách thẻ mộc bản `[1a*6*3]`, tách `[Chú giải]`, bảo toàn chữ dị thể CJK Ext, tính lũy đẳng `clean(clean(x)) == clean(x)`, dedup `adjacent`/`global`, và end-to-end XML/Interleaved).
* **Kết quả chạy thử trên mẫu thật (`100-Tuc-bien-tu`):**

| Luồng dữ liệu | Số dòng đọc | Số dòng xuất | Chú thích/Ký hiệu tách ra | Ký tự CJK hiếm phát hiện |
| --- | --- | --- | --- | --- |
| Hán văn (`lzh` / `original`) | 6 | 6 | 6 (`[1a*1*1]` ... `[1a*7*12]`) | 1 (`䏻` — U+43FB) |
| Phiên âm (`vi` / `phien_am`) | 6 | 6 | 0 | 0 |
| Dịch nghĩa (`vi` / `dich_nghia`) | 2 | 2 | 1 (`[Chú giải]`) + xóa `\u009d` | 0 |

* **Ví dụ Trước → Sau khi làm sạch:**
* *Hán văn:* `但未行鋟梓更手傳筆因循抄録不䏻無陶陰帝乕之疑[1a*6*3]` → `但未行鋟梓更手傳筆因循抄録不䏻無陶陰帝乕之疑` (`footnotes: "[1a*6*3]"`, `rare_chars: "䏻"`).
* *Dịch nghĩa:* `...không thể không có chỗ đáng ngờ "đào-âm, đế-hổ"\u009d [Chú giải].` → `...không thể không có chỗ đáng ngờ "đào-âm, đế-hổ".` (`footnotes: "[Chú giải]"`).

## 6. Lưu ý bàn giao cho giai đoạn Embedding & Seeding

1. **Cặp dữ liệu gióng hàng chính:** Nên ghép cặp `lzh` (`original`) với `vi` (`dich_nghia`) cho ChainAlign. Bản `phien_am` bám sát 1:1 theo dòng với bản Hán nhưng từ vựng Hán–Việt cổ ít xuất hiện trong không gian ngữ nghĩa hiện đại của LaBSE.
2. **Tách câu (Sentence Segmentation):** Văn bản `dich_nghia` hiện ở mức đoạn văn (paragraph, ví dụ 1 đoạn gồm 4 câu tương ứng với 5–6 dòng Hán văn trên mộc bản). Bước tiếp theo cần tách câu theo dấu câu tiếng Việt (`.`, `?`, `!`) và dấu ngắt câu Hán văn (`。`, `？`, `！`, hoặc ranh giới dòng mộc bản nếu bản Hán chưa chấm câu) trước khi sinh các span đa phân giải $k + l \le 5$.
3. **Kiểm tra `[UNK]` trên LaBSE:** Cần kiểm tra xem tokenizer của LaBSE có nhận diện được các chữ dị thể khối CJK Extension A–F như `䏻` (U+43FB) hay biến thành `[UNK]` để phục vụ phần phân tích lỗi.