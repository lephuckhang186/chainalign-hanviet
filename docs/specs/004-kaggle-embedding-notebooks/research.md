# Research — Cache embedding trên Kaggle

## Mã dùng chung và nguồn cài đặt

**Decision** — Ba notebook là điểm vào mỏng của một module dùng chung. Phân phối mã từ snapshot có revision đã khóa, qua gói mã đi kèm notebook hoặc checkout revision có thể truy cập. Module cache dùng trực tiếp các package dưới `src/` và tránh phụ thuộc CLI local bị Git bỏ qua.

**Rationale** — `encoders.sentence`, `encoders.labse`, `aligners.sentalign.aligner` và `encoders.laser` đã giữ các quy tắc tạo vector của benchmark. Kiểm tra import từ checkout sạch trước khi tải model.

**Alternatives considered** — Chép quy tắc encoder vào cả ba notebook làm tăng nguy cơ lệch khi sửa một corpus. Cài package bằng cấu hình hiện tại có thể kéo PyTorch CPU hoặc tham chiếu CLI local.

## Đọc dữ liệu chuẩn hóa và giữ cache CPU

**Decision** — Đọc JSONL qua manifest Kaggle thành `Document`, lập ánh xạ ID sang chỉ số cho gold. Ghi cả hash manifest phân phối và hash manifest gốc. Dùng định danh snapshot gốc để kiểm tra cache cũ khi hash văn bản và mọi thuộc tính của mục đều khớp.

**Rationale** — Manifest phân phối và manifest gốc khác byte. Các cache hiện tại mang hash manifest gốc, nên đổi tên hoặc tính lại khóa theo manifest Kaggle sẽ làm cache cũ mất khả năng tra cứu. Cùng tên tài liệu không đủ để tái sử dụng.

**Alternatives considered** — Dùng cache SQLite làm định dạng chuyển giao sẽ thiếu metadata và checkpoint theo tài liệu. SQLite vẫn có thể phục vụ đường runner cũ.

## Checkpoint và vòng đời phiên GPU

**Decision** — Dùng NPZ và metadata đã xác minh làm đơn vị phục hồi. Ghi vào đường dẫn tạm, công bố metadata sau khi vector đã ghi xong, rồi cập nhật chỉ mục. Chép checkpoint sang đích bền vững theo tài liệu bằng một thao tác riêng có thể gọi lại. Phiên mới đọc snapshot checkpoint và chỉ tính mục còn thiếu.

**Rationale** — Thư mục ghi của phiên là chỗ tập kết. Chỉ xác nhận bền vững sau khi bản sao bên đích có checksum đúng. Ưu tiên thử tải một checkpoint nhỏ bằng tài khoản có quyền và phục hồi trước khi chạy dài. API tải toàn bộ dataset trước đây từng trả 404 dù danh sách tệp đọc được, nên đường kiểm tra phải xác nhận đọc thực tế qua phiên Kaggle được gắn dataset hoặc tải chọn lọc.

**Alternatives considered** — Dùng output dataset của lần chạy hoàn chỉnh làm đích duy nhất có thể mất tiến độ khi phiên kết thúc sớm. Cập nhật bản benchmark sau mỗi chương làm tăng số phiên bản và trộn trạng thái đang ghi với bản phát hành.

## GPU, LASER và đối chứng

**Decision** — Dùng GPU Kaggle cho LaBSE với revision và tham số gốc, ghi thiết bị, dtype và môi trường vào profile. Chạy LaBSE trước, xác minh LASER bằng adapter và tài sản sẵn có trong môi trường riêng theo spec 003. Giữ cache LASER riêng và lưu PAD cùng profile Vecalign.

**Rationale** — Generic và SentAlign dùng cách dựng và chuẩn hóa span khác nhau. Cùng profile phải đối chiếu dự đoán và điểm trên đường cache với đường tính trực tiếp. CPU–GPU có thể cho chênh lệch và cần ghi nhận riêng. LASER dùng backend, tokenizer và checkpoint đã khóa. Khả năng tăng tốc CUDA của môi trường LASER được kiểm tra ở lượt pilot.

**Alternatives considered** — Trộn cache CPU/GPU hoặc dùng chung vector PAD giữa hai model làm mất provenance. Tự thay encoder khi thiếu tài sản làm mất khả năng so kết quả.

## Tương thích đường đọc benchmark

**Decision** — Thêm adapter nhập/xuất giữa chỉ mục Kaggle và bố cục khóa của DocumentSpanCache. Giữ nguyên byte NPZ, khóa và dtype, cụ thể generic float64, SentAlign và LASER float32. Tách phiên bản phát hành Kaggle khỏi định danh nội dung corpus. Cấp cho inspect/verify đường tra cứu thuần đọc vì hàm load hiện tại có thể tạo thư mục. Mỗi khóa có một tiến trình ghi tại một thời điểm.

**Rationale** — Runner hiện dùng SQLite ở mức đầu vào encoder. Đối chứng cache theo tài liệu sẽ qua adapter đọc đã xác minh và đường gióng từ vector có sẵn. Chỉ công nhận tích hợp runner sau khi kiểm thử đường này với cấu hình thật. Ghi sai số vector CPU–GPU bên cạnh dự đoán và điểm.

**Alternatives considered** — Đưa NPZ vào tùy chọn cache SQLite hiện tại không đáp ứng hợp đồng. Hạ dtype generic có thể thay đổi kết quả.
