# Checklist chất lượng đặc tả sáu thí nghiệm ChainAlign

**Mục đích** Kiểm tra độ đầy đủ trước khi lập kế hoạch.

**Ngày tạo** 2026-12-21

**Đặc tả** [spec.md](../spec.md)

## Chất lượng nội dung

- [x] Nội dung ở mức giao thức thí nghiệm, không quy định ngôn ngữ, framework hoặc API.
- [x] Tập trung vào nhu cầu tái lập và truy xuất kết quả.
- [x] Giải thích phép so sánh bằng dữ liệu, điều kiện và phép đo cụ thể.
- [x] Hoàn thành các mục bắt buộc.

## Độ đầy đủ của yêu cầu

- [x] Không còn điểm cần người dùng làm rõ trước khi lập kế hoạch.
- [x] Có yêu cầu kiểm tra được về dữ liệu, phép chấm, cấu hình và bằng chứng.
- [x] Có tiêu chí định lượng cho từng thí nghiệm và khả năng chạy lại.
- [x] Tiêu chí nghiệm thu độc lập với công cụ thực thi.
- [x] Cả sáu thí nghiệm có kịch bản nghiệm thu riêng.
- [x] Bao quát ca biên về null, ghép nhiều câu, dữ liệu thiếu và lỗi tài nguyên.
- [x] Phạm vi sáu thí nghiệm được xác định.
- [x] Có nguồn tham chiếu và ghi rõ giả định cần xác minh ở phase plan.

## Sẵn sàng lập kế hoạch

- [x] Mỗi yêu cầu chức năng ánh xạ được tới giao thức hoặc tiêu chí nghiệm thu.
- [x] Kịch bản bao phủ các phép so sánh chính và đầu ra cần có.
- [x] Phân biệt số liệu bài báo, kết quả đo mới và trạng thái chưa nghiệm thu.
- [x] Chi tiết thuật toán trong đặc tả chỉ mô tả các điều kiện phải tái lập.

## Ghi chú

Checklist đánh giá tài liệu đặc tả. Việc xác minh quyền truy cập benchmark, phiên bản gold và khả năng tái lập số liệu thuộc các bước sau.

### Rà soát dữ liệu, độ đo và tham số

- [x] Chỉ rõ nguồn tệp, split, hướng ngôn ngữ và phạm vi tài liệu cho sáu thí nghiệm.
- [x] Phân biệt số nhóm gold Text+Berg công khai với thống kê Bảng 5, ghi tình trạng gold đã rà soát của OPUS.
- [x] Có công thức strict/lax, quy ước null và cách gộp điểm theo benchmark.
- [x] Mỗi thí nghiệm có độ đo chính, biến thay đổi và giá trị giữ cố định.
- [x] Đánh dấu tham số công bố, giá trị repo và thông tin cần xác minh trước khi báo tái lập.

### Nghiệm thu trước thực nghiệm

- [x] Spec xác định đủ sáu nhóm thành phần cần hoàn thành và có điều kiện đạt cho từng nhóm.
- [x] Spec yêu cầu ca kiểm chứng từng phần và ca đầu cuối cho cả sáu EXP trên Colab CPU.
- [x] FR-008 và SC-009 xác định bằng chứng cần lưu, khi nào được bắt đầu ma trận và khi nào phải kiểm tra lại.
- [x] Kế hoạch và task đều áp dụng mốc P0. Checklist này xác nhận độ đầy đủ của đặc tả.
