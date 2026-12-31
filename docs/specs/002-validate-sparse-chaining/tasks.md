# Công việc triển khai A10 và A11

**Đầu vào** [Đặc tả](spec.md), [kế hoạch](plan.md), [quyết định thiết kế](research.md), [mô hình dữ liệu](data-model.md) và [hướng dẫn nghiệm thu Colab](quickstart.md).

## Giai đoạn 1 — Chuẩn bị

- [X] T001 Chuẩn bị checkout nghiệm thu trên Colab CPU theo `docs/specs/002-validate-sparse-chaining/quickstart.md`, xác nhận môi trường Python 3.12 từ `pyproject.toml` và hai file mẫu `data/test/dvsktt_source.jsonl`, `data/test/dvsktt_target.jsonl`. Khi chạy nghiệm thu cuối, dùng đúng bản có thay đổi A10/A11 và ghi SHA commit.

## Giai đoạn 2 — Nền tảng

- [X] T002 Trong `tests/test_chainalign_chaining.py`, dùng lại fixture và chuẩn bị hàm kiểm tra chung cho hai lời giải. Dùng Edge và Chain hiện có, giữ quy tắc “Khoảng nửa mở, độ dài dương, trọng số hữu hạn” và “Neo đến từ đầu vào. Cạnh trước kết thúc không muộn hơn vị trí bắt đầu của cạnh sau ở cả hai phía”. Kiểm tra không lặp cạnh và so tổng trọng số với sai số tuyệt đối 1e-9.

## Giai đoạn 3 — A10 / US1 — DP đối chứng (P1, MVP)

**Nghiệm thu độc lập** DP trả cả chuỗi và điểm đúng trên các ca tính tay, không cần Seed hay LaBSE.

- [X] T003 [US1] Trong `tests/test_chainalign_chaining.py`, thêm ca DP nối hai cạnh kề trọng số 2 và 3, chọn cạnh tốt hơn khi xung đột, xử lý tập rỗng và tập toàn trọng số âm. Kiểm tra điểm kỳ vọng và chuỗi trả về.
- [X] T004 [US1] Viết DP đối chứng độc lập trong `tests/chaining_reference.py`. Sắp theo vị trí bắt đầu nguồn, xét từng cặp tiền nhiệm, lưu điểm và cha rồi truy vết. Giữ quy tắc “Đầu vào rỗng cho điểm 0. Đầu vào khác rỗng có ít nhất một neo”.
- [X] T005 [US1] Trong `tests/test_chainalign_chaining.py`, thay hàm đối chứng chỉ trả điểm bằng lời gọi DP mới và chạy các ca nghiệm thu A10 trên Colab.

## Giai đoạn 4 — A11 / US2 — Độ đúng và độ phức tạp (P2)

**Nghiệm thu** Hai chuỗi hợp lệ, điểm lệch tối đa 1e-9 trên fixture, có số đếm trên bốn kích thước và có đối chiếu cạnh từ mẫu JSONL thật.

- [X] T006 [P] [US2] Mở rộng `tests/test_chainalign_chaining.py` để đối chiếu hai lời giải trên cùng 100 đồ thị 20 cạnh seed 42. Bổ sung ca kề biên, chồng một phía, đảo thứ tự đích, trùng tọa độ, hòa điểm, trọng số 0, âm xen dương, một cạnh và đầu vào chưa sắp xếp. Khi lỗi, ghi ID ca, tập cạnh và mức lệch hoặc điều kiện bị vi phạm.
- [X] T007 [P] [US2] Thêm số đếm tùy chọn trên đường chạy thực tế trong `src/aligners/chainalign/chaining.py` cho số lần đẩy/lấy heap và số ô Fenwick truy cập riêng theo cập nhật/truy vấn. Giữ cách gọi và kết quả của caller hiện tại.
- [X] T008 [P] [US2] Thêm bộ đếm cặp tiền nhiệm được xét trong `tests/chaining_reference.py`. Giữ kết quả DP khi bật hoặc tắt bộ đếm.
- [X] T009 [US2] Trong `tests/test_chainalign_chaining_complexity.py`, sinh cạnh 1:1 nối tiếp rồi xáo đầu vào với seed 42 cho E = 32, 64, 128, 256. Kiểm tra DP xét E(E−1)/2 cặp, đối chiếu số đếm sparse với giới hạn theo E và xuất bảng theo từng loại thao tác.
- [X] T010 [P] [US2] Thêm ca smoke trong `tests/smoke_chaining_reference.py` dùng hai JSONL hiện có trong `data/test/` và `configs/chainalign/parallel.toml`. Dùng bộ nạp, encoder và Seed hiện tại, truyền đúng cùng danh sách cạnh vào hai lời giải, ghi số cạnh, điểm và kết quả kiểm tra chuỗi trước Extend. Nếu Seed trả tập rỗng, ghi rõ đây là ca rỗng.

## Giai đoạn 5 — Nghiệm thu và ghi kết quả

- [X] T011 Chạy kiểm thử Chain, ca đối chứng smoke và CLI trên cùng Colab CPU theo `docs/specs/002-validate-sparse-chaining/quickstart.md`. Lưu SHA, phiên bản Python, log và đường dẫn `experiments/smoke/outputs/a10-a11/alignment.json` cùng cấu hình hiệu lực. Cập nhật quickstart với lệnh chạy hai file kiểm tra mới.
- [X] T012 Ghi bảng số đếm và kết quả SC-001–SC-003 vào `reports/chaining_validation.md`. Giải thích cận thời gian và bộ nhớ qua sắp xếp, chọn tiền nhiệm và truy vết. Ghi riêng quan sát thực nghiệm và lập luận cho cận tiệm cận.

## Phụ thuộc và thứ tự thực hiện

- T001 → T002 → T003 → T004 → T005. Đây là mốc MVP A10.
- Sau A10, T006, T007, T008 và T010 có thể triển khai song song vì nằm ở các file khác nhau. T009 cần T007 và T008.
- T011 cần toàn bộ phần triển khai và kiểm thử. T012 dùng kết quả T011.

## Ví dụ chia việc và chiến lược

A10 làm tuần tự vì ca nghiệm thu và điểm tích hợp dùng chung file kiểm thử. Sau khi xác nhận chuỗi DP trên ca tính tay, A11 có thể chia việc giữa mở rộng fixture, đếm thao tác và smoke trên mẫu thật. Nghiệm thu Colab hoàn tất sau khi cả ba phần đã sẵn sàng.
