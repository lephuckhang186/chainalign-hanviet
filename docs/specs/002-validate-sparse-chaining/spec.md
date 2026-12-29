# Đặc tả A10 và A11 — Đối chứng bước Chain

**Trạng thái** Sẵn sàng lập kế hoạch

**Phạm vi** Chain một chuỗi từ tập cạnh sau Seed. A10 hoàn thiện DP đối chứng hiện chỉ trả điểm trong bộ kiểm thử. A11 kiểm tra cả kết quả và tốc độ tăng chi phí của Chain. Các ca này dùng trực tiếp danh sách cạnh và chạy độc lập với embedding, Seed, Extend và multi-chain.

## Kịch bản sử dụng và kiểm thử

### A10 — Khôi phục chuỗi tối ưu bằng exhaustive DP (P1)

Người tái lập cần một lời giải độc lập để xác định điểm tối ưu và xem các cạnh tạo ra điểm đó trên đầu vào nhỏ.

1. Với hai cạnh kề có trọng số 2 và 3, DP trả cả hai cạnh theo thứ tự và tổng điểm 5.
2. Với hai cạnh xung đột có trọng số 2 và 3, DP trả cạnh có trọng số 3.
3. Với tập rỗng, kết quả là chuỗi rỗng có điểm 0. Với tập khác rỗng mà mọi trọng số âm, kết quả là chuỗi khác rỗng có điểm tối ưu theo hợp đồng Chain hiện tại.

### A11 — Kiểm tra độ đúng và độ phức tạp (P2)

Người tái lập cần xác định Chain thưa có đạt cùng điểm tối ưu và xác minh mức tăng chi phí theo số cạnh.

1. Chạy hai phương pháp trên cùng tập cạnh. So điểm với dung sai tuyệt đối và kiểm tra riêng tính hợp lệ của từng chuỗi. Khi có nhiều nghiệm tối ưu, chấp nhận các chuỗi hợp lệ khác nhau có cùng điểm tối ưu.
2. Tăng số cạnh trên các đầu vào tổng hợp có thể tái tạo. Ghi số phép toán theo kích thước đầu vào và giải thích cận thời gian, bộ nhớ. Báo thời gian quan sát riêng nếu đo.

### Trường hợp biên

- Cạnh kề đúng biên ở cả hai phía, chồng ở một phía, đảo thứ tự ở đích và nhiều cạnh cùng tọa độ.
- Đồng điểm, trọng số bằng 0, trọng số âm xen dương, tập chỉ có trọng số âm, một cạnh, tập rỗng và đầu vào chưa sắp xếp.

## Yêu cầu

### Yêu cầu chức năng

- **FR-001 (A10)** DP đối chứng phải xét đầy đủ các cạnh tiền nhiệm, độc lập với cơ chế chọn tiền nhiệm của Chain thưa, và trả chuỗi neo kèm tổng điểm tối ưu.
- **FR-002 (A10)** Mọi neo phải thuộc đầu vào và không dùng lại một cạnh. Hai neo liên tiếp hợp lệ khi điểm kết thúc của neo trước không vượt điểm bắt đầu của neo sau ở cả nguồn và đích. Tổng điểm phải bằng tổng trọng số neo trong dung sai quy định.
- **FR-003 (A11)** Bộ kiểm thử phải gồm ca có đáp án tính tay và ca sinh từ seed cố định. Khi lỗi, phải tái tạo được danh sách cạnh và xác định mức sai lệch hoặc điều kiện hợp lệ bị vi phạm.
- **FR-004 (A11)** Gói bằng chứng độ phức tạp phải phân tích số thao tác và bộ nhớ theo số cạnh E, kiểm tra tăng trưởng bằng số đếm thao tác trên ít nhất bốn kích thước, và ghi họ đầu vào cùng thông số sinh dữ liệu. Cận cần đối chiếu là thời gian O(E²) cho exhaustive DP, O(E log E) cho Chain thưa và bộ nhớ phụ O(E) cho mỗi phương pháp.

### Thực thể chính

- **Cạnh ứng viên** Gồm khoảng câu nguồn, khoảng câu đích và trọng số.
- **Chuỗi neo** Danh sách cạnh hợp lệ theo thứ tự ở hai phía, kèm tổng điểm.
- **Kết quả đối chứng** Ghi đầu vào hoặc thông số tái tạo, điểm hai phương pháp, kết quả kiểm tra chuỗi và số đếm thao tác nếu là ca độ phức tạp.

## Tiêu chí thành công

- **SC-001** 100% ca tính tay trả đúng điểm kỳ vọng và chuỗi hợp lệ, kể cả tập rỗng và tập toàn trọng số âm.
- **SC-002** Ít nhất 100 ca nhỏ sinh từ seed cố định và toàn bộ trường hợp biên đều có chuỗi hợp lệ ở hai phương pháp. Sai lệch điểm tuyệt đối tối đa là 1e-9 trên dữ liệu kiểm thử đã chọn.
- **SC-003** Có bảng số đếm trên ít nhất bốn mức E tăng dần cho cả hai phương pháp. Phân tích cận bao quát cả sắp xếp, chọn tiền nhiệm và truy vết. Kết luận nêu rõ bằng chứng đo được và lập luận cho cận tiệm cận.

## Giả định

- Giữ quy ước đầu vào khác rỗng phải trả chuỗi khác rỗng như Chain hiện tại.
- Dung sai 1e-9 dùng cho so sánh kết quả trên fixture. Quy tắc chấp nhận đồng điểm dựa trên điểm và tính hợp lệ của chuỗi.
- Dùng số đếm thao tác để kiểm tra tăng trưởng có thể lặp lại. Thời gian chạy thực tế chỉ bổ sung ngữ cảnh.
