# Hợp đồng CLI và tệp ChainAlign

## Chạy một cặp tài liệu

```text
python -m chainalign_cli --source SOURCE.jsonl --target TARGET.jsonl \
  --config CONFIG.toml \
  --output-dir DIRECTORY
```

Hai tệp UTF-8 JSONL có một đối tượng cho mỗi câu, theo thứ tự tài liệu. `text` là chuỗi bắt buộc. `sentence_id`, `segment_id` và `raw_locator` là chuỗi tùy chọn. Dòng rỗng hoặc JSON sai cấu trúc được báo cùng số dòng. Tệp 0 byte là dãy câu rỗng hợp lệ.

```jsonl
{"text":"國之有史尙矣。","sentence_id":"src-001","segment_id":"src-seg-01","raw_locator":"line:1"}
```

Tham số `--config` chọn một tệp TOML độc lập. Ba cấu hình có sẵn là `configs/chainalign/parallel.toml`, `configs/chainalign/insertion.toml` và `configs/chainalign/reordered.toml`. Tệp chứa đủ các trường trong bảng, ngoại trừ `resolutions` có thể bỏ qua để dùng mọi kiểu ghép hợp lệ. CLI cũng nhận tệp cấu hình hiệu lực đã xuất qua chính tham số này. Từ chối khóa không biết, giá trị sai kiểu, ngoài miền hoặc số không hữu hạn. Thông báo lỗi kèm trường hoặc vị trí đầu vào. CLI trả mã 0 khi hoàn tất và mã khác 0 khi thất bại. Chỉ công bố kết quả hoàn chỉnh cho lần chạy thành công. Mỗi lần chạy dùng một thư mục kết quả mới.

## Các nhóm cấu hình

| Nhóm | Trường | Giá trị mặc định và miền |
| --- | --- | --- |
| `embedding` | `model_id`, `revision` | ID model, mặc định `sentence-transformers/LaBSE`, và SHA commit bất biến. Dùng SHA LaBSE trong [research.md](../research.md) cho ba preset. |
| `embedding` | `device`, `batch_size`, `max_sequence_length`, `truncation` | Mặc định `cpu`, 16, 256, `right`. Batch là số nguyên dương. Giới hạn token là số nguyên dương, đủ chỗ cho token đặc biệt và trong giới hạn encoder. Cắt theo `left` hoặc `right`. |
| `seed` | `max_total_sentences`, `resolutions` | Mặc định 5. Bỏ qua `resolutions` để tự chọn mọi kiểu ghép hợp lệ. Giới hạn là số nguyên từ 2. Danh sách ghi đè gồm các cặp số nguyên dương khác nhau, tổng trong giới hạn. Extend luôn dùng tập đầy đủ theo giới hạn chung. |
| `seed` | `cosine_threshold`, `band_fraction`, `top_k` | Giá trị 0.3, 0.15 và 10 trong cấu hình gần song song. Miền lần lượt là `[-1,1]`, `(0,1]` và số nguyên dương. |
| `seed` | `threshold_enabled`, `band_enabled`, `top_k_enabled` | Cờ boolean điều khiển từng bộ lọc. Cả ba đều bật trong `parallel.toml`. |
| `seed` | `cosine_exponent`, `use_length_prior`, `length_exponent` | Mặc định 2, `true`, 0.5. Số mũ cosine dương và số mũ độ dài không âm. Nếu số mũ cosine không nguyên mà có cạnh cosine âm sau lọc, báo lỗi trước khi chấm cạnh. |
| `chain` | `mode`, `max_gap`, `predecessor_limit`, `min_anchors` | Mặc định `single`, 3, 200, 1. Chế độ nhận `single` hoặc `multi`. Ba giới hạn chỉ tham gia tính khi dùng multi-chain. Khoảng trống là số nguyên không âm. Hai giới hạn còn lại là số nguyên dương. |
| `extend` | `skip_cost` | Mặc định −0.5. Nhận số thực không dương. |

`insertion.toml` dùng `band_enabled=false` và `skip_cost=-0.1`. `reordered.toml` có các giá trị đó cùng `mode="multi"`. Ghi nhận float32 cho suy luận encoder và float64 cho tính điểm. Seed ngẫu nhiên được ghi nếu có bước tạo dữ liệu ngẫu nhiên, còn pipeline trên hai dãy câu cố định không cần lấy mẫu ngẫu nhiên.

Để thử riêng top-K, sao chép `parallel.toml` sang `parallel-top1.toml` rồi đổi `top_k = 1` trong bảng `[seed]`.

## Kết quả

Thư mục đầu ra có hai tệp.

- `alignment.json` chứa `schema_version`, `sentences.source`, `sentences.target`, `pairs`, `unaligned.source`, `unaligned.target` và `run`. Hai bảng câu giữ thứ tự đầu vào và có bản ghi vị trí cùng các ID hoặc provenance đã cung cấp. Các trường `unaligned` liệt kê vị trí câu chưa ghép. Mỗi cặp dùng `source` và `target` là mảng hai đầu mút nửa mở, kèm `origin` và `chain_id` bắt đầu từ 0.
- `config.effective.toml` chứa cấu hình đã điền đủ giá trị để truyền trực tiếp vào `--config`. Nếu dùng encoder, lưu SHA revision thực tế. Cả trường `run` và tệp cấu hình dùng cùng giá trị hiệu lực.

`run` ghi tên tệp cấu hình đã chọn, cấu hình hiệu lực, SHA-256 từng tệp đầu vào, phiên bản thuật toán, phiên bản Python và các thư viện liên quan, thiết bị, checkpoint thực dùng, số câu, số cạnh, số neo, số cặp, số câu chưa ghép và thời gian tính bằng giây cho embedding, Seed, Chain, Extend và toàn pipeline. Thông tin về seed ngẫu nhiên được ghi nếu áp dụng. So sánh các trường `pairs`, `unaligned` và cấu hình hiệu lực khi replay. Thời gian và thư mục xuất có thể khác giữa các lần chạy. [Mô hình dữ liệu](../data-model.md)
