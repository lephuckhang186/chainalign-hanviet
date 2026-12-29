# Mô hình dữ liệu

| Thực thể | Trường chính | Kiểm tra |
| --- | --- | --- |
| BenchmarkSnapshot | slug, phiên bản Kaggle, hash manifest phân phối, hash manifest gốc, corpus và thứ tự tài liệu | Phiên bản và checksum được lưu vào báo cáo |
| Document | corpus, ID, hướng ngôn ngữ, câu và ID từng phía, gold | Kiểm ID duy nhất mỗi phía, checksum JSONL, số dòng và ID gold. Ánh xạ gold sang chỉ số thứ tự câu |
| EncoderProfile | model, revision/checksum, tokenizer, batch, token limit, truncation, thiết bị, dtype, phiên bản thư viện, thiết lập span | Profile khác khi tham số ảnh hưởng kết quả khác. LaBSE generic và SentAlign giữ ngữ nghĩa ghi cache hiện có |
| CacheEntry | snapshot, ID, hash văn bản hai phía, profile, mode, max span, khóa, vector, metadata | Số hàng nhánh độ dài k là max(0,n-k+1), đúng chiều và dtype, hữu hạn, checksum khớp |
| PaddingEntry | profile Vecalign, chuỗi PAD, vector, metadata/checksum | Một vector mỗi profile, cùng chiều với span |
| Checkpoint | danh mục các mục đã ghi, trạng thái truyền, đường dẫn tương đối, checksum | Chỉ tính vào độ phủ sau xác minh. Lưu dấu bản sao bền vững ở ngoài phiên |
| RunReport | chế độ, tham số hiệu lực, bộ và ID đã chọn, hit/miss, lỗi, thời gian, kết quả đối chứng | Tách số đã encode, đã kiểm và đã lưu bền vững |

Một snapshot có nhiều tài liệu. Một tài liệu có nhiều mục cache theo profile và mode. Profile thay đổi giữ kết quả cũ trong nhánh riêng.

Trạng thái mục đi từ **thiếu → đang tính → đã ghi → đã xác minh → đã sao lưu**. Mục thiếu metadata hoặc sai checksum có trạng thái **lỗi**, được cách ly khỏi chỉ mục hợp lệ và có thể tính lại từ nguồn. Mục đã xác minh trong bản khôi phục là **hit** nếu khóa khớp.
