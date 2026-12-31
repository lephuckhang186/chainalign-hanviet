# Hợp đồng CLI điều phối thí nghiệm

## Chạy một điều kiện

```bash
PYTHONPATH=src python -m paper_experiments.runner run \
  --config PATH_TO_CONDITION.toml \
  --manifest PATH_TO_MANIFEST.toml \
  --output-dir PATH_TO_RUN
```

`--config` xác định mã EXP, hệ thống, lựa chọn tài liệu và tham số hiệu lực. `--manifest` cung cấp văn bản, gold và thông tin nguồn. Thư mục đầu ra định danh một lượt chạy. Dùng cùng lệnh cho nghiệm thu và ma trận. Đầu vào nhỏ có thể thay số tài liệu hoặc phạm vi câu bằng TOML của ca chạy thử. Khi mở rộng ma trận, mỗi tổ hợp được ghi ra thành một TOML đầy đủ trước khi gọi runner.

Runner kiểm tra TOML và manifest, tạo đầu vào theo EXP, chuẩn bị embedding và lấy cặp gióng hàng. EXP-01–05 ghi dự đoán theo tài liệu và số đếm strict/lax để tổng hợp. EXP-06 ghi từng lượt khởi động/đo và trạng thái tài nguyên. Ghi cấu hình hiệu lực và metadata theo [mô hình dữ liệu](../data-model.md).

Thoát với mã 0 khi một điều kiện hoàn thành theo giao thức. Nếu cấu hình, dữ liệu hoặc một bước xử lý không hợp lệ, ghi trạng thái lỗi và nguyên nhân vào đầu ra khi thư mục có thể ghi, in lỗi và trả mã khác 0. Với EXP-06 vẫn lưu các lượt đã thực hiện khi gặp lỗi tài nguyên. Ca thử lỗi đạt khi runner từ chối đúng đầu vào và ghi bằng chứng phù hợp.

## Đọc cấu hình hiệu lực trước khi chạy

Dùng cùng bước đọc, kiểm tra và áp mặc định cho cả lượt chạy thực tế và đối chiếu trước benchmark. Bước đối chiếu xuất TOML hiệu lực mà chưa tải encoder hay chạy gióng hàng. So từng trường với bằng chứng P0 của cùng EXP và biến thể. Đầu vào và biến quét có thể khác trong phạm vi ghi rõ trong biên bản. Với trường khác ngoài phạm vi đó, ghi giá trị hai phía, phần cần kiểm tra lại và giữ điều kiện ở trạng thái chờ. Dùng lại bước này cho cấu hình cơ sở ở T035 và cấu hình đã mở rộng khi chạy ma trận.

## Biên gióng hàng từ embedding

Mỗi hệ thống có bước chuẩn bị embedding riêng và điểm vào gióng hàng từ embedding đã có. Dự đoán dùng chỉ số của văn bản runner cung cấp. Runner kiểm tra và quy đổi về ID của tài liệu gốc hoặc ID câu chèn để chấm, lưu kết quả và truy vết. Với EXP-06, bộ đo gọi chính điểm vào này sau khi embedding đã vào bộ nhớ, rồi dừng trước khi chấm hoặc ghi báo cáo.

## Điều phối lỗi EXP-06

Tiến trình điều phối khởi tạo bản ghi điều kiện và chạy một tiến trình đo cho điều kiện đó. Tiến trình đo báo sẵn sàng sau khi embedding ở trong bộ nhớ. Tiến trình điều phối áp timeout chuẩn bị đến mốc này và timeout riêng cho từng lượt đã bắt đầu. Cả hai giới hạn và tài nguyên áp dụng được ghi từ cấu hình hiệu lực. Tiến trình đo gửi số thứ tự, giai đoạn, thời gian và trạng thái mỗi lượt. Tiến trình điều phối xác nhận sau khi lưu bản ghi, rồi tiến trình đo mới bắt đầu lượt tiếp theo.

| Trạng thái cuối | Điều kiện ghi |
| --- | --- |
| `ok` | Hoàn tất 4 lượt khởi động và 5 lượt đo hợp lệ. |
| `timeout` | Tiến trình điều phối xác nhận hết thời hạn chuẩn bị hoặc thời hạn của lượt đang chạy. Ghi giai đoạn và giới hạn đã chạm. |
| `oom` | Có lỗi cấp phát bộ nhớ được báo rõ hoặc bằng chứng từ hệ điều hành quy được cho tiến trình đo. Ghi nguồn bằng chứng. |
| `worker_exit` | Tiến trình đo kết thúc bất thường và chỉ xác định được mã thoát hoặc tín hiệu. |
| `error` | Có lỗi xử lý được báo rõ ngoài các trạng thái trên. |

Khi gặp lỗi, kết thúc và thu dọn tiến trình đo của điều kiện, giữ các bản ghi đã lưu và ghi trạng thái cuối. Lượt bị gián đoạn có trạng thái lỗi và để trống thời gian đo. Trung vị để trống nếu thiếu mẫu đo hợp lệ. Lệnh chạy một điều kiện lỗi trả mã khác 0. Bộ điều phối ma trận ghi nhận lỗi đó rồi chạy điều kiện kế tiếp và giữ dòng trạng thái lỗi trong bảng tổng hợp.
