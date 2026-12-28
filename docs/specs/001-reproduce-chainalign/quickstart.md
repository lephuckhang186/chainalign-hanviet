# Quickstart nghiệm thu ChainAlign

Các lệnh ChainAlign bên dưới dùng sau khi hoàn thành triển khai. Chạy từ thư mục gốc repo với Python 3.12 và uv. Lần chạy LaBSE cần checkpoint đã cache hoặc kết nối để tải trọng số. Checkpoint LaBSE là công khai; adapter bỏ qua token Hugging Face đã lưu để tránh lỗi do credential hết hạn. Chỉ dùng CPU cho mốc nghiệm thu này.

## 1. Kiểm tra thuật toán bằng dữ liệu cố định

```bash
uv sync --locked --no-install-project
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

Đọc kết quả theo các nhóm ca sau.

| Ca | Kết quả cần thấy |
| --- | --- |
| Seed mặc định | Đủ 10 kiểu ghép ở đầu vào đủ dài. Điểm đúng ngưỡng được giữ, tọa độ đúng biên dải bị loại và top-K lấy riêng theo hàng, theo kiểu ghép. Điểm trọng số khớp số tính tay. |
| Top-K | Trên một hàng có ít nhất hai ứng viên hợp lệ, chỉ đổi K từ 10 thành 1 và quan sát ứng viên có cosine cao nhất còn lại. |
| Chain | Với cạnh kề, chồng, giao nhau, hòa điểm và tập rỗng, kiểm tra tính hợp lệ và tổng điểm so với DP đối chứng `O(E²)` chạy cùng tập cạnh. |
| Extend | Giữ neo, xử lý gap đầu, giữa, cuối và kiểm tra chỉ số tuyệt đối. Gap một phía để trống. Gap 1×1 có margin bằng 0, nên được ghép khi chi phí bỏ câu âm. |
| Chi phí bỏ câu | Giữ neo cố định và chỉ đổi `δ` trong gap 2×2 với giới hạn tổng số câu bằng 2, chỉ cho phép kiểu 1:1. Dùng vector nguồn `(1,0), (0.6,0.8)` và đích `(1,0), (0.6,-0.8)`. Với `−0.5` ghép cả đường chéo. Với `−0.1` ghép cặp đầu và bỏ câu cuối của mỗi phía. |
| Multi-chain | Thu đủ hai khối đảo vị trí. Ca xung đột khi Extend không có vị trí câu nào bị dùng lại. |
| Giao tiếp pipeline | Dùng encoder giả xác định trước. Kiểm tra báo lỗi cấu hình, dữ liệu rỗng, truy xuất vị trí và nguồn gốc cặp, và so sánh các trường ổn định qua hai lần chạy. |

Các điểm trong ca tính tay và đối chứng float64 dùng dung sai tuyệt đối `1e-9`. Điều kiện nghiệm thu chi tiết nằm trong [spec.md](spec.md).

## 2. Chạy mẫu Đại Việt Sử Ký Toàn Thư bằng LaBSE

Mẫu demo sáu dòng Hán và phiên âm Quốc ngữ đã có trong `data/test/dvsktt_source.jsonl` và `data/test/dvsktt_target.jsonl`. Mỗi dòng giữ locator trang trong trường `raw_locator`; dòng cuối là đoạn chưa hoàn chỉnh `迨至` / `Đãi chí ...`. Đây là smoke sample, chưa có gold để chấm F1. Định dạng tuân thủ [hợp đồng CLI](contracts/alignment-cli.md).

```bash
uv sync --locked --no-install-project --extra labse
PYTHONPATH=src .venv/bin/python -m chainalign_cli \
  --source data/test/dvsktt_source.jsonl \
  --target data/test/dvsktt_target.jsonl \
  --config configs/chainalign/parallel.toml --output-dir experiments/smoke/outputs/parallel

PYTHONPATH=src .venv/bin/python -m chainalign_cli \
  --source data/test/dvsktt_source.jsonl \
  --target data/test/dvsktt_target.jsonl \
  --config experiments/smoke/outputs/parallel/config.effective.toml \
  --output-dir experiments/smoke/outputs/replay
```

Để tạo một thí nghiệm riêng, sao chép cấu hình gốc thành một tệp TOML mới trong `configs/chainalign/`, sửa các giá trị cần thử rồi truyền đường dẫn mới vào `--config`.

Mở hai tệp `alignment.json`. Kiểm tra `pairs`, `unaligned` và hai bản cấu hình hiệu lực giống nhau. Đối chiếu ít nhất một cặp trả về với câu gốc và kiểm tra các vị trí còn lại đều có thể tra theo ID hoặc thứ tự. Bản ghi phải có SHA-256 đầu vào, revision LaBSE, số câu hai phía, số cặp, số câu chưa ghép và thời gian từng giai đoạn. Nếu mẫu đầy đủ mà không có cặp nào, kiểm tra lại việc ghép đoạn, tách câu và cấu hình Seed trước khi ghi nhận ca nghiệm thu đạt.
