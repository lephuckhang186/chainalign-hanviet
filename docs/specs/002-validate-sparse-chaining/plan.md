# Kế hoạch triển khai A10 và A11

**Nhánh** `reproduce-paper` · **Đặc tả** [spec.md](spec.md)

## Tóm tắt

A10 mở rộng DP đối chứng hiện có để trả cả chuỗi neo và điểm. A11 đối chiếu hai lời giải trên các tập cạnh hiện có, đo số thao tác khi tăng số cạnh, rồi chạy thử với mẫu 6 cặp Hán–phiên âm đã lưu trong repo.

## Bối cảnh kỹ thuật

| Mục | Lựa chọn |
| --- | --- |
| Môi trường nghiệm thu | Google Colab CPU với Python 3.12 và unittest theo repo |
| Đầu vào kiểm thử | Fixture trong `tests/test_chainalign_chaining.py`, gồm ca tính tay và 100 đồ thị 20 cạnh với seed 42 |
| Đầu vào smoke | Hai JSONL trong `data/test` và cấu hình `configs/chainalign/parallel.toml` |
| Phụ thuộc | Kiểm thử Chain chạy trực tiếp trên Edge. Smoke dùng LaBSE CPU theo cấu hình hiện có |
| Mục tiêu | DP O(E²), sparse Chain O(E log E), bộ nhớ phụ O(E) cho cả hai |

## Kiểm tra nguyên tắc dự án

Constitution hiện là mẫu chưa điền. Trước và sau thiết kế, kế hoạch đáp ứng hướng dẫn repo về kiểm thử tập trung, đối chứng độc lập và khả năng tái lập. Không cần ngoại lệ.

## Cấu trúc dự án

- `src/aligners/chainalign/chaining.py` giữ đường gọi hiện tại. Thiết kế bộ đếm tùy chọn ngay trên thuật toán đang dùng để kiểm tra đúng đường chạy.
- `tests/test_chainalign_chaining.py` tái sử dụng fixture, bổ sung kiểm tra chuỗi và gọi DP đối chứng trong mã hỗ trợ kiểm thử.
- `docs/specs/002-validate-sparse-chaining/` lưu kế hoạch, quyết định, mô hình dữ liệu và hướng dẫn nghiệm thu.

## Trình tự triển khai

1. **A10** Lưu điểm và cạnh cha cho mỗi điểm kết thúc. Xét mọi cạnh đứng trước theo thứ tự nguồn, kiểm tra biên ở hai phía rồi truy vết từ điểm kết thúc tốt nhất.
2. **A11 — Độ đúng** Giữ các fixture hiện có và bổ sung các ca biên còn thiếu. Kiểm tra độc lập tính hợp lệ, tổng trọng số và điểm tối ưu của cả hai chuỗi. In chỉ số ca và tập cạnh nếu lệch.
3. **A11 — Độ phức tạp** Đếm thao tác trên bốn kích thước, ghi thông số và kết quả, kèm phân tích cận của từng giai đoạn.
4. **Smoke** Dùng bộ nạp, encoder và Seed hiện tại để lấy cạnh từ mẫu JSONL. Đối chiếu hai lời giải trên chính danh sách cạnh sinh ra, sau đó chạy CLI trên cùng hai file để kiểm tra pipeline.

## Nghiệm thu trên Colab

Chạy cả kiểm thử Chain, phép đếm thao tác và smoke trên cùng runtime CPU. Dùng bản checkout chứa commit triển khai A10/A11 và giữ dữ liệu mẫu tại `data/test/`. Ghi SHA commit, phiên bản Python và kết quả kiểm thử cùng báo cáo smoke để tái lập.
