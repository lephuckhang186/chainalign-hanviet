# Hợp đồng notebook và cache

## Tham số

| Trường | Mặc định hoặc yêu cầu |
| --- | --- |
| `dataset_ref`, `dataset_version`, `dataset_root` | `nvtd1796/chainalign-paper-benchmarks`, phiên bản được ghi nhận, đường dẫn dataset gắn vào notebook |
| `kaggle_kernel_slug`, `private` | Slug riêng cho notebook. MVP bắt buộc `private = true`. |
| `corpus`, `selection_order`, `document_ids` | Corpus cố định theo notebook. Thứ tự chọn là `manifest`. Inspect nhận toàn bộ hoặc danh sách ID. Pilot nhận đúng một ID. Resume và verify nhận danh sách hoặc toàn bộ; danh sách rỗng bị từ chối. |
| `mode` | `inspect`, `pilot`, `resume`, `verify`. Mặc định inspect. |
| `profiles` | Mặc định LaBSE generic và LaBSE SentAlign. LASER chọn riêng. PAD thuộc các profile được Vecalign dùng. |
| `restore_root`, `output_root`, `checkpoint_destination` | `restore_root` là nguồn đọc chỉ, thường là output notebook trước đã gắn trong `/kaggle/input`. `output_root` là thư mục ghi phiên hiện tại. `checkpoint_destination` là đích ghi tùy chọn; khi để trống, dùng `output_root`. Hai đích ghi không được nằm dưới `restore_root`. |

## Đọc và ghi

- JSONL nguồn và đích có `id`, `text`. Gold có `source_ids`, `target_ids`. Chỉ dùng đường dẫn tương đối được manifest cho phép. Từ chối ID trùng, nhóm rỗng cả hai phía hoặc tham chiếu ngoài tài liệu.
- Cache xuất ở `<corpus>/embedding_cache/`. Tái sử dụng cách đặt khóa và biểu diễn NPZ của `DocumentSpanCache` cho LaBSE. Thêm LASER và PAD theo metadata tương đương với namespace riêng. File manifest chỉ ra đường dẫn chính xác của mỗi mục.
- Khôi phục đọc checklist checksum và metadata trước khi xử lý. Giữ checksum payload và kiểm đủ cặp vector/metadata. Profile lệch được báo là không tương thích với lượt hiện tại.
- Resume đọc cache output hiện tại trước, rồi tra cứu `restore_root` theo snapshot, văn bản, profile, thiết bị và span settings. Cache attach được giữ nguyên; cặp phù hợp được nhập vào output hiện tại và đọc lại trước khi đánh dấu checkpoint đã xác minh. Hỏng cục bộ được cách ly; bản restore lỗi chỉ được báo và lượt resume tính lại từ dataset.
- Danh tính profile bao gồm `actual_device` và `artifact_scope`: `pilot-prefix-N`, `full-document`, `cpu:*` hoặc `cuda:*` không dùng chung cache. Lượt resume giữ danh tính LaBSE, batch, tokenizer/truncation, phiên bản thư viện và checksum snapshot.
- Kết quả có manifest cache, báo cáo lượt chạy dạng JSON và nhật ký tiến độ theo từng tài liệu. Đầu ra pilot có thể dùng để thử phục hồi. Lượt verify báo đầy đủ mục thiếu và lỗi mà không khởi tạo model.
- Chỉ xuất bản các mục đã xác minh. Hợp nhất theo khóa mục, giữ checkpoint CPU hiện hữu và kiểm danh sách file trên đúng slug sau khi người dùng chọn phát hành.
