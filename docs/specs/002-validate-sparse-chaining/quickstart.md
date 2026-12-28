# Nghiệm thu A10 và A11 sau triển khai

Chọn runtime **CPU** trên Google Colab. Trong một cell `%%bash`, clone repo và checkout SHA chứa phần triển khai A10/A11. Thay `<commit-A10-A11>` bằng SHA thực tế sau khi triển khai.

```bash
%%bash
python -m pip install uv
git clone --branch reproduce-paper https://github.com/lephuckhang186/chainalign-hanviet /content/chainalign-hanviet
git -C /content/chainalign-hanviet checkout '<commit-A10-A11>'
```

Nếu dùng Orca Colab với bản chưa commit, đồng bộ các file triển khai sang thư mục riêng và ghi SHA commit gốc cùng SHA-256 của các file bổ sung. Dùng thư mục đồng bộ làm thư mục chạy trong các cell dưới.

Chạy mỗi khối lệnh bên dưới trong một cell `%%bash`. Ghi lại SHA commit và log kiểm thử trước khi kết thúc phiên Colab.

## Kiểm tra Chain

```bash
%%bash
cd /content/chainalign-hanviet
uv sync --python 3.12 --locked --no-install-project
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p 'test_chainalign_chaining*.py' -v
```

Mọi ca tính tay phải khớp đáp án. Kiểm tra 100 ca seed 42 và các ca biên, so điểm trong 1e-9 và kiểm tra tính hợp lệ của cả hai chuỗi. Kiểm thử độ phức tạp phải in bảng cho E = 32, 64, 128, 256. Số cặp DP lần lượt là 496, 2016, 8128 và 32640. Đối chiếu các bộ đếm của sparse Chain với phân tích trong [research.md](research.md).

## Smoke với dữ liệu có sẵn

```bash
%%bash
cd /content/chainalign-hanviet
uv sync --python 3.12 --locked --no-install-project --extra labse
PYTHONPATH=src .venv/bin/python tests/smoke_chaining_reference.py
PYTHONPATH=src .venv/bin/python -m chainalign_cli \
  --source data/test/dvsktt_source.jsonl \
  --target data/test/dvsktt_target.jsonl \
  --config configs/chainalign/parallel.toml \
  --output-dir experiments/smoke/outputs/a10-a11
```

Dùng thư mục đầu ra mới nếu chạy lại. LaBSE cần checkpoint đã cache hoặc kết nối để tải. CLI phải ghi báo cáo cho 6 dòng mỗi phía. Ca đối chứng smoke sẽ lấy cạnh ngay sau Seed, ghi số cạnh và kiểm tra điểm cùng tính hợp lệ của hai chuỗi trước Extend. Nếu số cạnh bằng 0, báo rõ cấu hình và ghi đây là ca rỗng. Mẫu này dùng để quan sát pipeline, không có tiêu chí F1.

Tải về `alignment.json`, `config.effective.toml` và bảng số đếm nếu cần lưu kết quả sau khi phiên Colab kết thúc.
