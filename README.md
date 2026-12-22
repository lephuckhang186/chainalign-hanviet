# ChainAlign Hán–Việt (DVSKTT)

Pipeline thu thập, làm sạch, tách câu và kiểm toán dữ liệu song ngữ Hán văn (`lzh`) – Dịch nghĩa tiếng Việt (`vi`) từ *Đại Việt Sử Ký Toàn Thư* (Hội Bảo tồn Di sản chữ Nôm) cho bài toán căn chỉnh câu ChainAlign.

## Thiết lập môi trường

Yêu cầu Python `>= 3.12`. Phần lõi tiền xử lý/tách câu dùng thư viện chuẩn (`dependencies = []`); chỉ bước cào dữ liệu (`crawler.py` / `build_dataset.py`) cần nhóm optional dependency `crawl` (`requests`, `beautifulsoup4`):

```bash
python3 -m venv .venv
# Cài nhóm phụ thuộc crawl khai báo ở [project.optional-dependencies].crawl trong pyproject.toml:
.venv/bin/python -m pip install "requests>=2.34.2" "beautifulsoup4>=4.15.0"
```

## Lệnh sử dụng

```bash
# Chạy toàn bộ unit tests
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p "test_data.py" -v

# Tái lập toàn bộ data/processed/ và data/manifest.json OFFLINE từ data/raw/dvsktt/
.venv/bin/python src/build_dataset.py --offline

# Dựng/cào bổ sung những mục còn thiếu trang (cần kết nối mạng)
.venv/bin/python src/build_dataset.py

# Cào lẻ một mục theo slug
PYTHONPATH=src .venv/bin/python -m data.crawler --slug 14-Ky-nha-Ngo --page-delay 0.3
```

Chi tiết thống kê corpus, quy ước tiền xử lý và nhật ký kiểm toán xem tại [reports/data_preprocessing.md](reports/data_preprocessing.md).

## Tái lập thí nghiệm ChainAlign

Mã thuật toán nằm trong `src/aligners/`, encoder trong `src/encoders/` và runner trong `src/paper_experiments/`. Các cấu hình EXP-01–06 nằm trong `configs/experiments/`. Xem [hướng dẫn chạy thí nghiệm](docs/specs/003-reproduce-paper-experiments/quickstart.md).

## Chạy ChainAlign với mẫu Hán–Việt

Cài nhóm phụ thuộc `labse` và chạy CLI từ thư mục gốc. Lượt chạy đầu tải mô hình LaBSE ở revision trong file TOML.

```bash
uv sync --no-install-project --extra labse
PYTHONPATH=src .venv/bin/python -m chainalign \
  --source data/test/dvsktt_source.jsonl \
  --target data/test/dvsktt_target.jsonl \
  --config configs/chainalign/parallel.toml \
  --output-dir experiments/outputs/chainalign-demo
```

Thư mục đầu ra phải là đường dẫn mới. CLI ghi `alignment.json` và `config.effective.toml`.

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p 'test_chainalign*.py' -v
```
