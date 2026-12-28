# Quyết định thiết kế

## DP đối chứng

**Quyết định** Sắp theo vị trí bắt đầu ở nguồn và quét từng cặp cạnh trước–sau. Với mỗi cạnh, lấy trọng số của nó cộng với điểm tiền nhiệm hợp lệ tốt nhất hoặc 0 nếu bắt đầu chuỗi mới cho điểm tốt hơn. Lưu cha và chọn điểm kết thúc tốt nhất trong các cạnh khi đầu vào khác rỗng.

**Lý do** Khoảng câu có độ dài dương nên mọi tiền nhiệm hợp lệ đứng trước theo thứ tự nguồn. Việc quét trực tiếp làm lời giải độc lập với heap và Fenwick.

**Phương án đã xét** Vét cạn toàn bộ chuỗi tăng theo hàm mũ. DP trả cùng mục tiêu tối ưu với O(E²) thời gian và O(E) bộ nhớ phụ.

## Đếm thao tác

**Quyết định** Dùng họ cạnh 1:1 nối tiếp, đảo thứ tự đầu vào với seed 42, tại E = 32, 64, 128, 256. Đếm số cặp xét trong DP, kỳ vọng E(E−1)/2. Với sparse Chain, ghi riêng số lần đẩy/lấy heap và số ô Fenwick được truy cập khi cập nhật/truy vấn. Mỗi cạnh được đẩy một lần, lấy ra tối đa một lần, cập nhật tối đa một lần và truy vấn một lần.

**Lý do** Họ đầu vào có nhiều mốc đích phân biệt và kích hoạt cả cập nhật lẫn truy vấn. Các bộ đếm mô tả thao tác thực tế. Phân tích riêng sắp xếp, nén tọa độ, tìm kiếm nhị phân, chi phí mỗi thao tác heap/Fenwick và truy vết để giải thích cận tổng. Bảng số đếm không quy đổi các thao tác khác loại thành một số chung.

**Phương án đã xét** Đặt ngưỡng theo giây. Kết quả dễ đổi theo máy và tải nền, nên nếu đo thời gian thì chỉ báo bổ sung.

## Vai trò của dữ liệu hiện có

Dùng fixture hiện có để kiểm tra tính đúng có đáp án biết trước và dùng mẫu sáu dòng để kiểm tra khi cạnh đến từ Seed thực tế. Bốn kích thước đo được sinh trong bộ kiểm thử. Mẫu sáu dòng có kích thước cố định nên không dùng để suy ra tăng trưởng theo E.
