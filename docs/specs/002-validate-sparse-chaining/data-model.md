# Mô hình dữ liệu

| Thực thể | Trường | Quy tắc |
| --- | --- | --- |
| Edge | Khoảng nguồn, khoảng đích, cosine, trọng số | Dùng kiểu hiện có. Khoảng nửa mở, độ dài dương, trọng số hữu hạn |
| Chain | Neo có thứ tự, điểm | Neo đến từ đầu vào. Cạnh trước kết thúc không muộn hơn vị trí bắt đầu của cạnh sau ở cả hai phía |
| Ca kiểm thử | ID, danh sách cạnh, điểm kỳ vọng nếu tính tay, seed nếu sinh | Hai lời giải nhận cùng danh sách cạnh. Đầu vào rỗng cho điểm 0. Đầu vào khác rỗng có ít nhất một neo |
| Bản ghi đo | E, họ đầu vào, seed, số cặp DP, số thao tác heap, số ô Fenwick | Một dòng mỗi kích thước. Ghi chiều dài chuỗi nếu dùng để phân tích truy vết |

So điểm với sai số tuyệt đối 1e-9. Hai chuỗi tối ưu có thể khác nhau khi hòa điểm. Đối chứng là công cụ nội bộ trong bộ kiểm thử. CLI hiện có tiếp tục nhận cùng định dạng đầu vào nên không cần hợp đồng mới.
