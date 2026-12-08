# TV04: Extension, tích hợp pipeline và đánh giá. Hướng tiếp cận

Tài liệu dành cho nhóm trưởng làm slide báo cáo giảng viên. Nội dung là **hướng làm** của phần TV04: bài toán, phương pháp, cách đánh giá, thiết kế thí nghiệm và hướng cải tiến. Không trình bày tiến độ. Nguồn: ChainAlign (WMT 2026, §3.3, §4, §8, Algorithm 4).

## 1. Vị trí trong ChainAlign

ChainAlign chạy theo ba pha **Seed → Chain → Extend**.

| Pha | Việc | Phụ trách |
|---|---|---|
| Seed | Sinh cặp ứng viên bằng embedding LaBSE, các kiểu ghép `k:l` với `k + l ≤ 5` | TV2 |
| Chain | Chọn chuỗi anchor không giao nhau có tổng trọng số lớn nhất (Fenwick Tree) | TV3 |
| **Extend** | **Dóng hàng các khoảng trống còn lại giữa các anchor** | **TV04** |
| **Đánh giá** | **Strict/Lax P/R/F1, coverage, benchmark, phân tích lỗi** | **TV04** |

TV04 cũng ghép ba pha và dữ liệu của TV1 thành một pipeline chạy từ đầu đến cuối.

## 2. Bài toán của pha Extend

Chain chỉ giữ các vị trí có bằng chứng tương đồng cao, nên những vị trí còn lại trở thành **khoảng trống (gap)** giữa hai anchor liên tiếp. Ví dụ: anchor `H2↔V2` và `H5↔V6` để lại gap gồm `H3, H4` và `V3, V4, V5`.

Paper ghi nhận với dữ liệu gần song song, anchor phủ khoảng 95% và gap thường chỉ 1–2 câu (chú thích 2, trang 188). Vì vậy gap nhỏ, và sai sót trong gap **không lan sang vùng khác**, khác với các phương pháp ép một đường đi từ đầu đến cuối văn bản.

**Mục tiêu:** dóng hàng đúng trong gap, cho phép bỏ qua câu không có đối ứng (chú thích, câu thừa), và giữ nguyên mọi anchor.

## 3. Phương pháp

Với mỗi gap có câu ở cả hai phía, dùng **DTW cục bộ nhiều độ phân giải**:

1. **Tách gap:** trước anchor đầu, giữa hai anchor liên tiếp, sau anchor cuối. Gap chỉ có câu ở một phía không cần dóng hàng, các câu đó là câu chưa dóng hàng.
2. **Điểm ghép (công thức 2):** `d(i,j) = cos(s_i, t_j) − ½ (trung bình hàng + trung bình cột)`. Trừ trung bình để giảm điểm của những câu giống nhiều câu khác, tức giảm hiệu ứng *hubness* của không gian embedding. Chỉ còn tín hiệu riêng của cặp câu.
3. **Quy hoạch động (công thức 3):** `F(i,j)` là tổng điểm tốt nhất sau khi xử lý `i` câu nguồn và `j` câu đích đầu tiên của gap. Mỗi bước là ghép `k:l` (`k + l ≤ 5`, cộng điểm ghép), hoặc bỏ một câu nguồn, hoặc bỏ một câu đích (cộng phạt `δ`). Truy vết từ ô cuối để lấy các cặp.
4. **Hợp nhất:** xen kẽ anchor và cặp mới theo thứ tự văn bản nguồn.

**Ví dụ minh họa.** Gap `H3, H4` / `V3, V4, V5`, `δ = −0.5`, điểm giả lập `H3↔V3 = 0.8`, `H4↔V5 = 0.7`. Đường tốt nhất là ghép `H3↔V3`, bỏ `V4`, ghép `H4↔V5`, tổng `0.8 − 0.5 + 0.7 = 1.0`. Câu `V4` được ghi là chưa dóng hàng.

**Tham số:** `δ = −0.5` là mặc định của paper cho dữ liệu chủ yếu song song. Paper dùng `δ = −0.1` khi biết có nhiều nội dung không song song (§4.5).

**Độ phức tạp:** mỗi gap cần O(g·h) thời gian, g và h là số câu hai phía. Vì gap nhỏ nên chi phí không đáng kể. Phần tốn nhất của cả hệ thống là tính embedding (§3.4).

**Điểm mạnh:** chính xác (quy hoạch động tối ưu trong gap), tự xử lý chèn/xóa nội dung nhờ phép bỏ câu, và không làm đổi anchor đã chọn.

**Giới hạn:** Extend không sửa được anchor sai của Chain. Nếu Chain thiếu cặp đúng thì Extend chỉ cứu được trong phạm vi gap. Paper cũng nêu bảng điểm phụ thuộc chất lượng encoder.

## 4. Phương pháp đánh giá

Theo §4.2 của paper:

| Thước đo | Một cặp dự đoán đúng khi |
|---|---|
| **Strict** | trùng chính xác một cặp gold |
| **Lax** | giao với một cặp gold ở cả hai phía |

Ví dụ của paper: gold là một cặp `2:2`, dự đoán là hai cặp `1:1`. Strict tính là hai sai, Lax tính là hai đúng. Chênh lệch giữa Strict và Lax cho biết lỗi nằm ở **ranh giới tách/gộp** hay ở **sai nội dung**.

Quy ước:
- Báo Precision, Recall và F1 cho cả hai thước đo.
- Cặp null (`1:0`, `0:1`) không tính vào Recall (Table 5 của paper).
- Mọi hệ thống dùng **cùng test set, gold và script chấm**. Không dùng test set để chọn tham số.
- Gộp nhiều tài liệu bằng cách cộng số đếm. Khi báo cáo phải ghi rõ gộp cách nào.
- Bổ sung coverage (tỷ lệ câu được dóng hàng), runtime và peak memory. Runtime ghi rõ có tính thời gian embedding hay không.

## 5. Thiết kế thí nghiệm

| Mã | Câu hỏi nghiên cứu | So sánh | Ưu tiên |
|---|---|---|---|
| EXP01 | ChainAlign nguyên bản cho kết quả thế nào trên Hán–Việt? | Strict/Lax F1 trên tập test | P0 |
| EXP02 | So với các phương pháp hiện có? | ChainAlign với Bertalign, SentAlign, Vecalign | P0 |
| EXP09 | Extend đóng góp bao nhiêu? | Chỉ anchor với anchor + Extend | P0 |
| Runtime | Chi phí tính toán? | Thời gian và bộ nhớ, tách embedding | P0 |
| Phân tích δ | `δ` ảnh hưởng thế nào? | quét `δ` trên tập dev | P1 |

**Giả thuyết cần kiểm chứng** (chưa phải kết quả):
- Thêm Extend tăng Recall và coverage so với chỉ anchor, vì các câu ở gap được xét lại.
- Lax cao hơn Strict nhiều thì phần lớn lỗi là lỗi ranh giới, đúng xu hướng paper báo cáo (Lax ≥ 0.96 ở mọi hệ thống).
- `δ` tối ưu cho Hán–Việt có thể khác `−0.5` do bản dịch thêm giải thích và chú thích.

## 6. Tích hợp với các thành viên

Phát triển song song bằng dữ liệu giả lập, sau đó thay bằng module thật.

| Nhận từ | Cái nhận | Việc cần thống nhất |
|---|---|---|
| TV1 | Câu nguồn (Hán), câu đích (Việt), gold, chia dev/test | Tách câu, định dạng gold, chỉ số câu |
| TV2 | Cách lấy cosine giữa embedding của các nhóm câu | Giao diện embedding cho span nhiều câu |
| TV3 | Chuỗi anchor | Định dạng anchor, tọa độ `[start, end)`, xử lý multi-chain |

Đầu ra: danh sách cặp dóng hàng và danh sách câu chưa dóng hàng, theo định dạng `AlignmentResult` đã nêu trong kế hoạch nhóm. Đầu ra này đi thẳng vào module đánh giá.

## 7. Phân tích lỗi

Dùng các nhóm lỗi trong guideline Hán–Việt (`OMISSION`, `ADDITION`, `MISSING`) cùng các nhóm kỹ thuật:
- **Gap extension error:** cặp sai do DTW chọn sai trong gap (TV04).
- **Lỗi ranh giới:** đúng nội dung nhưng tách/gộp khác gold (hiệu Lax trừ Strict).
- **Lỗi nhiều–nhiều** (`n:m`): làm cùng TV3.
- **Liên hệ với dữ liệu:** đối chiếu câu sai với ký tự Hán hiếm và chú thích mà TV1 đã đánh dấu, để biết lỗi do dữ liệu hay do mô hình.

## 8. Thách thức riêng với Hán văn cổ và hướng cải tiến

**Thách thức.** Paper chỉ đánh giá cặp ngôn ngữ châu Âu và Trung–Anh, chỉ với encoder LaBSE, và tự nêu hạn chế này (§8). Hán văn cổ và tiếng Việt hiện đại khác nhau về độ dài, cấu trúc câu và từ vựng. Bản dịch có thể thêm giải thích, nên `δ`, ngưỡng và chất lượng embedding đều cần kiểm tra lại.

**Hướng cải tiến đề xuất** (cần thử nghiệm, chưa có kết quả):
1. **Chọn `δ` trên tập dev** thay vì dùng cố định `−0.5`, rồi chốt trước khi chạy test.
2. **Thử encoder khác** cho điểm ghép của Extend (BGE-M3, multilingual-e5) cùng TV2.
3. **Dùng bản phiên âm Hán–Việt** như cầu nối đối chiếu, vì bản này bám sát từng dòng với bản Hán và gần tiếng Việt hơn. Đây là ý tưởng thăm dò.

## 9. Rủi ro

- Chưa có ground truth Hán–Việt và dữ liệu chưa tách câu thì chưa thể đo thật. Phụ thuộc vào TV1.
- Kết quả của Extend phụ thuộc vào anchor của TV3 và điểm của TV2.
- Gold nhỏ làm số liệu dao động. Cần báo kèm số cặp được chấm.
- Chưa có script chấm gốc của paper, nên con số của nhóm có thể lệch nhẹ khi so với bảng của paper.

## 10. Gợi ý bố cục slide (4–5 slide)

1. **Vị trí của Extend** trong Seed–Chain–Extend, và vì sao cần pha này.
2. **Cách hoạt động:** ví dụ gap 2 Hán, 3 Việt, kèm công thức (2) và (3).
3. **Cách đánh giá:** Strict và Lax, ví dụ `2:2` thành hai `1:1`.
4. **Thí nghiệm và giả thuyết:** EXP01, EXP02, EXP09, runtime.
5. **Thách thức Hán–Việt và hướng cải tiến.**
