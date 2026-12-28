# Implementation Plan — Ba notebook tạo cache embedding trên Kaggle

**Branch** — `reproduce-paper`  
**Date** — 2026-12-22  
**Spec** — [spec.md](spec.md)

## Summary

Ba notebook đọc dataset riêng tư `nvtd1796/chainalign-paper-benchmarks`, dùng cùng mã nạp JSONL và encoder trong repo. Chốt một lượt mẫu có đối chứng trên từng corpus trước khi mở rộng. Lưu cache theo tài liệu, xác minh sau chuyển giao và khôi phục từ phiên mới.

## Technical Context

| Hạng mục | Quyết định |
| --- | --- |
| Ngôn ngữ và môi trường | Notebook Python trên Kaggle GPU. Kiểm tra Python từ 3.12 và CUDA khả dụng trước khi nạp model. Ghi phiên bản runtime thực tế. |
| Phụ thuộc | NumPy, PyTorch CUDA, Sentence Transformers, Transformers và adapter hiện có. LASER theo môi trường tách đã khóa ở spec 003. |
| Dữ liệu | 7 Text+Berg, 24 MAC-Test, 7 OPUS Books. Đọc phiên bản Kaggle đã chọn, kiểm checksum từ manifest. |
| Lưu trữ | NPZ và JSON theo tài liệu/profile, một PAD theo profile Vecalign. Đọc input đã gắn, ghi vào thư mục làm việc và xuất checkpoint sang đích bền vững. |
| Kiểm thử | Unit test với encoder giả, fixture một tài liệu/corpus, đối chứng CPU–GPU, kiểm ngắt và tiếp tục, chạy lại bằng cache đã chuyển sang phiên khác. |
| Chi phí | Encode phần thiếu theo tài liệu, giữ batch size trong profile, ghi thời gian và lượng vector. Đo tốc độ thực ở pilot trước khi đặt dự báo cho corpus. |

## Constitution Check

Trước thiết kế và sau thiết kế đều đạt. Constitution hiện là mẫu chưa thiết lập nguyên tắc dự án. Hướng dẫn repo được đáp ứng bằng việc tái sử dụng các adapter, lưu provenance, kiểm thử dữ liệu và giữ cache tạo ra ngoài Git.

## Project Structure

```text
docs/specs/004-kaggle-embedding-notebooks/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
└── contracts/notebook-cache.md

notebooks/
├── cache_textberg.ipynb
├── cache_mac_test.ipynb
└── cache_opus_books.ipynb
configs/experiments/embedding-cache/
├── textberg.toml
├── mac_test.toml
└── opus_books.toml
src/paper_experiments/
├── datasets.py
└── notebook_cache.py
src/encoders/
├── document_cache.py
├── labse.py
└── laser.py
```

TOML riêng từng corpus giữ mặc định có thể tái lập. Cell cấu hình chọn mode, ID, profile, vị trí dữ liệu và checkpoint. Module dùng chung xử lý dữ liệu, lập kế hoạch mục cache, thực thi và xuất báo cáo. Chế độ verify không khởi tạo encoder.

## Implementation Sequence

| Giai đoạn | Công việc | Điều kiện hoàn tất |
| --- | --- | --- |
| 0 — Khóa đầu vào | Đọc manifest Kaggle, chuyển ID gold, xác minh thống kê, kiểm profile CPU hiện có | Ba tổng corpus khớp và khóa phân biệt sách trùng tên ở hai cặp ngôn ngữ |
| 1 — Mã cache dùng chung | Lập kế hoạch mục, gọi encoder theo profile, bổ sung đường tra cứu thuần đọc và adapter nhập/xuất NPZ, xử lý mục ghi dở, tạo PAD và bảng tiến độ, phục hồi checkpoint | Cache hit thực hiện 0 encode cho mục đó. Lỗi của một mục giữ nguyên các mục khác |
| 2 — Notebook và cấu hình | Dựng ba notebook cùng bố cục, nạp snapshot mã đã khóa, kiểm tra môi trường và cấu hình hiệu lực | Ba notebook chạy inspect và pilot độc lập |
| 3 — Nghiệm thu LaBSE | Một tài liệu mỗi bộ, cache bật/tắt, một đối chứng CPU–GPU và thử tiếp tục từ phiên mới | Đạt SC-001, SC-003, SC-004 và SC-005 trước lượt dài |
| 4 — LASER và xuất bản | Kiểm tra tài sản LASER, tạo PAD, đọc một tài liệu bằng Vecalign, hợp nhất cache đã xác minh và chuẩn bị bản phát hành | Kiểm checksum, bảng độ phủ và đúng slug. Chỉ phát hành khi người dùng chọn thao tác này |
| 5 — Mở rộng | Chạy 38 tài liệu theo profile đã nghiệm thu, giữ checkpoint theo tài liệu | Đối chiếu 76 mục LaBSE, số vector mỗi độ dài và độ phủ theo từng corpus |

Các giai đoạn trên là kế hoạch triển khai và nghiệm thu. Phase 0/1 của Spec Kit kết thúc ở tài liệu này cùng nghiên cứu, mô hình dữ liệu, hợp đồng và quickstart. [Nghiên cứu](research.md) · [Hợp đồng](contracts/notebook-cache.md) · [Quickstart](quickstart.md)
