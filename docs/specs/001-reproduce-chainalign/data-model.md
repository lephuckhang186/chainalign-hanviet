# Mô hình dữ liệu ChainAlign

| Thực thể | Trường và liên hệ | Điều kiện hợp lệ |
| --- | --- | --- |
| Câu | Văn bản, vị trí theo thứ tự trong dãy, `sentence_id` tùy chọn, `segment_id` và `raw_locator` tùy chọn. Hai dãy nguồn và đích thuộc cùng một cặp tài liệu. | Giữ nguyên thứ tự và văn bản đầu vào. Từ chối câu chỉ có khoảng trắng. ID câu đã cung cấp duy nhất trong mỗi phía. Nhiều câu có thể cùng xuất phát từ một đoạn. |
| Span | Phía, `start`, `end` và độ dài `end-start`. Khoảng nửa mở, bắt đầu từ 0. | `0 ≤ start < end ≤ số câu`. Mọi câu trong span liên tiếp. |
| Kiểu ghép | `(k,l)` là độ dài span nguồn và đích. | Hai độ dài là số nguyên dương và tổng nằm trong giới hạn cấu hình. |
| Kho vector span | Mỗi phía và độ dài có một ma trận, mỗi hàng tương ứng với vị trí bắt đầu của span. Dùng chung giữa Seed và Extend. | Vector có cùng số chiều, hữu hạn và khác vector không trước khi chuẩn hóa. Kiểu ghép thiếu câu ở một phía được bỏ qua. |
| Cạnh Seed | Span nguồn, span đích, cosine và trọng số. Bốn đầu mút định danh cạnh. | Điểm hữu hạn. Tập cạnh có thể dùng trùng câu giữa các ứng viên. |
| Chuỗi neo | Dãy các cạnh được chọn và tổng trọng số. Thứ tự chuỗi multi-chain theo lượt thu. | Neo liên tiếp thỏa điều kiện kết thúc trước hoặc bằng vị trí bắt đầu ở hai phía. Các chuỗi có thể đảo thứ tự với nhau và có tập vị trí neo rời nhau. |
| Khoảng trống | Hai khoảng giới hạn vùng DTW trong tài liệu, có thể chạm biên tài liệu ở chế độ một chuỗi. | Chạy DTW khi cả hai khoảng có câu. Span ghép phải nằm trong khoảng tương ứng. |
| Cặp kết quả | Khoảng nguồn và đích, nguồn gốc `anchor` hoặc `extend`, `chain_id` theo lượt thu, và tham chiếu câu qua vị trí trong bảng câu của từng phía. | Sắp theo vị trí nguồn. Mỗi vị trí câu xuất hiện trong tối đa một cặp. |
| Kết quả dóng hàng | Các cặp, bảng tham chiếu câu theo vị trí và hai danh sách vị trí chưa ghép. | Các vị trí đã ghép và chưa ghép tạo thành phân hoạch toàn bộ câu ở mỗi phía. |
| Cấu hình hiệu lực | Các nhóm `embedding`, `seed`, `chain`, `extend`; giá trị seed ngẫu nhiên nếu dùng. | Đọc từ tệp TOML được chọn và xuất toàn bộ giá trị hiệu lực dưới dạng TOML, bao gồm cờ bật hoặc tắt từng bộ lọc. Mô tả trường và miền hợp lệ nằm trong [hợp đồng CLI](contracts/alignment-cli.md). |
| Bản ghi lần chạy | Cấu hình hiệu lực, SHA-256 từng tệp đầu vào, định danh phiên bản thuật toán, thư viện, môi trường, checkpoint và revision thực tế, số lượng kết quả và thời gian. | Có đủ thông tin nhập lại cấu hình, kiểm tra đúng dữ liệu và đối chiếu các kết quả từ hai lần chạy. |

Luồng dữ liệu đi từ câu sang span và vector, rồi từ cạnh Seed sang neo. Extend thêm cặp trong khoảng được neo giới hạn. Các vị trí còn lại sau khi hợp nhất là câu chưa ghép. Nếu không có neo, toàn bộ câu được ghi là chưa ghép theo quy ước đã nêu trong [research.md](research.md).
