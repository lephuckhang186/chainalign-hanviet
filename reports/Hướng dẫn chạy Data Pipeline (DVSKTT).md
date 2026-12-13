# Hướng dẫn chạy Data Pipeline (DVSKTT)

Module `src/data/` thực hiện 3 bước khép kín: cào dữ liệu phân cấp từ Nom Foundation, làm sạch văn bản kèm lưu vết nguồn gốc (provenance), và tách câu theo định dạng đầu vào của ChainAlign.

## 1. Cài đặt môi trường
Yêu cầu Python >= 3.12. Từ thư mục gốc của repository, kích hoạt `.venv` và cài thư viện cào web:

```bash
source .venv/bin/activate
pip install beautifulsoup4 requests

```

## 2. Chạy kiểm thử (Unit Tests)

Kiểm tra bộ test chuẩn hóa Unicode NFC, tách tọa độ mộc bản, tách chú thích và provenance:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p "test_data.py" -v

```

## 3. Quy trình xử lý dữ liệu từ đầu đến cuối

### Bước 1: Cào dữ liệu từ Nom Foundation

Crawler tự động dựng cây thư mục con (ví dụ `ban_ky_toan_thu/ky_nha_ly/`) và lưu bản chụp `.html` gốc kèm file `.json` đã bóc tách cấu trúc:

```bash
# Cào 1 bài cụ thể theo slug
PYTHONPATH=src .venv/bin/python -m data.crawler --slug 100-Tuc-bien-tu

# Hoặc cào theo tên bộ/kỷ (có giới hạn số lượng)
PYTHONPATH=src .venv/bin/python -m data.crawler --filter "Kỷ nhà Lý" --limit 2

```

*Output:* `data/raw/dvsktt/<phan_cap>/<slug>.html` và `<slug>.json`.

### Bước 2: Làm sạch & Chuẩn hóa (Cleaning)

Tách riêng luồng Hán văn (`lzh`) và Dịch nghĩa tiếng Việt (`vi`), chuẩn hóa NFC, loại bỏ ký tự điều khiển ẩn và bóc tách thẻ mộc bản `[1a*1*1]` / `[Chú giải]` sang cột metadata:

```bash
# Luồng Hán văn (source)
PYTHONPATH=src .venv/bin/python -m data.pipeline \
  --input data/raw/dvsktt/quyen_thu/100_tuc_bien_tu.json \
  --output data/processed/100_tuc_bien_tu_lzh.tsv \
  --report data/processed/100_tuc_bien_tu_lzh_report.json \
  --doc-id dvsktt_100_tuc_bien_tu \
  --lang lzh --variant original --format dvsktt_json

# Luồng Dịch nghĩa (target)
PYTHONPATH=src .venv/bin/python -m data.pipeline \
  --input data/raw/dvsktt/quyen_thu/100_tuc_bien_tu.json \
  --output data/processed/100_tuc_bien_tu_dich_nghia.tsv \
  --report data/processed/100_tuc_bien_tu_dich_nghia_report.json \
  --doc-id dvsktt_100_tuc_bien_tu \
  --lang vi --variant dich_nghia --format dvsktt_json

```

### Bước 3: Tách câu đầu vào chuẩn ChainAlign

Tách đoạn văn thành danh sách câu nguồn $s_{0..N-1}$, câu đích $t_{0..M-1}$ và tính hệ số tỷ lệ ký tự $r = \sum |s| / \sum |t|$:

```bash
PYTHONPATH=src .venv/bin/python -m data.segmentation \
  --src-tsv data/processed/100_tuc_bien_tu_lzh.tsv \
  --tgt-tsv data/processed/100_tuc_bien_tu_dich_nghia.tsv \
  --out-json data/processed/100_tuc_bien_tu_chainalign_input.json

```

## 4. Định dạng bàn giao (`*_chainalign_input.json`)

File JSON đầu ra chứa 2 mảng `source` và `target`. Mỗi phần tử gồm:

* `sent_idx`: chỉ số câu (bắt đầu từ `0`).
* `text`: nội dung câu sạch sẵn sàng đưa vào encoder (LaBSE).
* `parent_segment_id`, `prov_raw_locator`: ánh xạ ngược về đoạn và vị trí mộc bản gốc.