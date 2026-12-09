# Phân tích paper ChainAlign

Trong bài báo *ChainAlign: Cross-Lingual Sentence Alignment via Sparse Co-linear Chaining*, Owen N. Goldner và Connor C. Gramazio trình bày cách dóng hàng câu giữa một tài liệu và bản dịch. [Goldner & Gramazio, 2026](https://aclanthology.org/2026.wmt-main.11/)

## Bài toán

Khi dóng hàng ở cấp câu, hệ thống tìm những nhóm câu cùng diễn đạt một nội dung trong văn bản nguồn và bản dịch. Một câu có thể ứng với một câu, nhiều câu hoặc không có câu tương ứng. Một cặp dóng hàng cũng có thể gồm nhiều câu ở cả hai phía. Bản dịch có thể đổi thứ tự các đoạn.

ChainAlign chọn những cặp có đủ bằng chứng về sự tương ứng và để trống các đoạn còn lại. [Goldner & Gramazio, 2026, tr. 183-185](https://aclanthology.org/2026.wmt-main.11/)

## Đầu vào và đầu ra

| Thành phần | Mô tả |
|---|---|
| Đầu vào | Hai tài liệu đã được tách thành câu: chuỗi câu nguồn `s₁,...,sₙ` và chuỗi câu đích `t₁,...,tₘ`. |
| Biểu diễn nội bộ | LaBSE mã hóa câu và các span gồm nhiều câu liên tiếp. |
| Đầu ra | Các cặp span nguồn-đích được dóng hàng, chẳng hạn một câu nguồn với hai câu đích, cùng những câu bị bỏ trống nếu không tìm thấy kết quả phù hợp. |

ChainAlign bắt đầu sau khi cả hai văn bản đã được tách câu. Một span là một nhóm câu liên tiếp mà mô hình nối lại để mã hóa. Cặp span có độ dài `(k, l)` với `k, l ≥ 1` và `k + l ≤ 5`, nên mô hình có thể xét các kiểu ghép như 1:1, 1:4 và 2:3. [Goldner & Gramazio, 2026, tr. 185-188](https://aclanthology.org/2026.wmt-main.11/)

## Khoảng trống nghiên cứu

Nhiều hệ thống dóng hàng dùng bộ mã hóa đa ngôn ngữ để chấm điểm cặp câu. Sau đó, chúng tìm một đường đi phủ cả hai tài liệu và tiến theo thứ tự câu ở mỗi phía. Cách này phù hợp với bản dịch sát. Khi bản dịch thêm, lược bỏ hoặc gộp câu, đường đi vẫn phải xử lý vùng đó, kể cả khi một phía thiếu đoạn tương ứng. Nếu hai đoạn đổi chỗ, một đường đi đơn điệu chỉ có thể đi qua một trong hai cặp đúng. Quyết định ở vùng khó có thể làm lệch các cặp ở phía sau.

Các hệ thống này dùng quy hoạch động, Dynamic Time Warping (DTW) hoặc thuật toán tìm đường đi ngắn nhất. Giới hạn hay chia nhỏ vùng tìm kiếm giúp giảm chi phí nhưng vẫn giữ điều kiện đơn điệu. Bài báo cũng đề cập một hướng gần với ChainAlign, trong đó hệ thống lọc để chọn điểm neo bằng heuristic. Cách lọc đó có thể bỏ qua tập điểm neo tốt nhất theo hàm mục tiêu.

ChainAlign chọn trước các điểm neo có tổng trọng số lớn nhất, với điều kiện các nhóm câu được chọn không chồng lấn và giữ thứ tự. Chuỗi neo có thể bỏ trống những vùng thiếu cặp tương ứng. DTW xử lý từng khoảng trống cục bộ, còn biến thể multi-chain cho phép dóng các đoạn bị đảo thứ tự bằng nhiều chuỗi neo. [Goldner & Gramazio, 2026, tr. 183-186, 190-192](https://aclanthology.org/2026.wmt-main.11/)

## Pipeline của ChainAlign

Hai danh sách câu đi vào Seed theo thứ tự xuất hiện trong văn bản. Seed đề xuất các cặp span, Chain chọn một số cặp làm điểm neo, còn Extend giữ nguyên các neo và dóng phần còn lại.

```mermaid
flowchart TD
    A["Văn bản nguồn và bản dịch đã tách câu"] --> B["Seed · Tạo span và mã hóa bằng LaBSE"]
    B --> C["Seed · Tính cosine, lọc và gán trọng số"]
    C -->|"Cạnh ứng viên"| D{"Cấu hình chaining"}
    D -->|"Một chuỗi"| E["Chain · Quét cạnh và truy vấn cây Fenwick"]
    D -->|"Nhiều chuỗi"| F["Multi-chain · Tìm các khối giữ thứ tự"]
    E -->|"Chuỗi mốc"| G["Extend · Dóng các khoảng trống bằng DTW cục bộ"]
    F -->|"Mốc của từng khối"| G
    B -.->|"Dùng lại vector của các span"| G
    G --> H["Các cặp span nguồn và đích đã dóng"]
```

Ví dụ dưới đây lấy bốn câu Hán và đánh số từ 1. Trong bản Việt giả định, người dịch tách câu thứ hai thành hai câu rồi chèn thêm một lời chú. Thuật toán nhận hai danh sách câu, còn cách ghép trong bảng là kết quả mong muốn để đối chiếu. Các cặp minh họa chưa được chấm bằng LaBSE.

| Câu nguồn | Phần tương ứng trong bản Việt giả định |
|---|---|
| S1 天地玄黃。 | T1 Trời đất huyền hoàng. |
| S2 宇宙洪荒。 | T2 Vũ trụ thuở sơ khai rộng lớn. T3 Khắp nơi còn hoang vu. |
| S3 日月盈昃。 | T4 Mặt trời, mặt trăng có lúc đầy, lúc khuyết, lúc nghiêng. |
| *(lời chú chỉ có trong bản Việt)* | T5 Người dịch giữ thứ tự các hình ảnh trong nguyên tác. |
| S4 辰宿列張。 | T6 Các vì sao được bày khắp bầu trời. |

### 1. Seed tạo và chấm điểm ứng viên

**Đầu vào.** Hai dãy gồm N câu nguồn và M câu đích, mỗi câu có văn bản và vị trí trong tài liệu.

**Đầu ra.** Danh sách cạnh `(src_start, src_end, tgt_start, tgt_end, w)` cho Chain và các vector span cho Extend. Mỗi cạnh mô tả một cặp span ứng viên và trọng số của cặp.

1. Tại mỗi vị trí trong hai tài liệu, lấy các span dài từ một đến bốn câu, tùy số câu còn lại. Nối câu trong từng span bằng dấu cách rồi dùng LaBSE để lấy một vector cho cả nhóm.
2. Lập một ma trận cosine cho mỗi cặp độ dài `(k, l)` thỏa `k, l ≥ 1` và `k + l ≤ 5`. Trong ma trận 1:2, ô `(i, j)` so sánh câu nguồn thứ i với hai câu đích bắt đầu tại j.
3. Với văn bản gần song song, dùng dải lọc vị trí để chỉ xét các cặp có độ lệch tương đối dưới 15% chiều dài tài liệu. Trong mỗi hàng của từng ma trận, bỏ các ô có cosine dưới 0,3 rồi giữ tối đa 10 ô có điểm cao nhất.
4. Tính trọng số cho các cặp còn lại. Gọi `cₛ, cₜ` là số ký tự của hai span và `r` là tổng số ký tự nguồn chia cho tổng số ký tự đích. Đặt `q = min(cₛ, r·cₜ) / max(cₛ, r·cₜ)` và tính `w = cosine² × √log₂(1 + q)`. Bình phương cosine làm các cặp có điểm cao dễ cạnh tranh với nhiều cặp điểm thấp. Hệ số độ dài đạt mức cao nhất khi hai span dài tương xứng sau khi quy đổi.

Các khoảng chỉ số dùng quy ước nửa mở. Ví dụ, `[2, 4)` chứa câu số 2 và 3. Sau khi lọc từng ma trận, Seed gộp các cạnh vào cùng một danh sách. Nhiều cạnh trong danh sách có thể dùng chung một câu. [Thuật toán 2, tr. 196](https://aclanthology.org/2026.wmt-main.11.pdf#page=14)

Với câu S2, Seed có thể đề xuất ghép với T2 ở ma trận 1:1 và với nhóm T2, T3 ở ma trận 1:2. LaBSE mã hóa T2 và T3 thành một vector sau khi nối hai câu. Nếu cả hai đề xuất qua bộ lọc, chúng cùng đi vào Chain.

### 2. Chain chọn các mốc giữ đúng thứ tự

**Đầu vào.** Các cạnh Seed giữ lại, mỗi cạnh có hai khoảng chỉ số và một trọng số.

**Đầu ra.** Chuỗi neo có tổng trọng số lớn nhất trong tập ứng viên. Các neo giữ đúng thứ tự và không dùng chung câu ở cả hai phía. Những câu nằm ngoài các neo được chuyển sang Extend.

1. Sắp xếp các cạnh theo vị trí bắt đầu ở nguồn, rồi theo vị trí bắt đầu ở đích. Với mỗi cạnh e, thuật toán tính điểm tốt nhất của một chuỗi kết thúc tại e.
2. Khi xét e, chuyển các cạnh có `src_end ≤ e.src_start` từ hàng đợi ưu tiên vào cây Fenwick. Nhờ điều kiện này, cạnh trước và e có thể nằm liền kề nhưng không dùng chung câu nguồn.
3. Trong cây Fenwick, chỉ xét các cạnh có `tgt_end ≤ e.tgt_start` và lấy điểm chuỗi cao nhất v. Nếu e bắt đầu một chuỗi mới thì v bằng 0. Ghi `dp[e] = w(e) + v`, lưu cạnh đứng trước để truy vết rồi đưa e vào hàng đợi theo vị trí kết thúc ở nguồn.
4. Từ cạnh có `dp` cao nhất, lần theo các cạnh đã lưu rồi đảo thứ tự kết quả để đọc chuỗi từ đầu tài liệu.

Giả sử S2 ghép với T2 được 0,68 điểm và ghép với nhóm T2, T3 được 0,84 điểm. Đây là trọng số minh họa. Hai ứng viên dùng chung S2 nên Chain chỉ có thể chọn một. Nếu cả hai đều nối được với cùng các mốc trước và sau, cặp 0,84 cho tổng điểm cao hơn. Nếu chọn cặp đó khiến chuỗi mất một mốc phía sau, phương án dùng cặp 0,68 vẫn có thể thắng. Cây Fenwick giúp tìm chuỗi đứng trước có điểm cao nhất trong số những chuỗi đã kết thúc đủ sớm ở cả hai phía. [Thuật toán 3, tr. 197](https://aclanthology.org/2026.wmt-main.11.pdf#page=15)

### 3. Extend dóng các câu giữa những mốc đã chọn

**Đầu vào.** Chuỗi neo, số câu N và M, vector span đã tính ở Seed và mức phạt bỏ qua một câu.

**Đầu ra.** Các cặp span theo chỉ số của tài liệu gốc, gồm neo và các cặp tìm thêm trong khoảng trống. Thuật toán để trống những câu đã bỏ qua.

1. Xét phần trước neo đầu tiên, giữa hai neo liên tiếp và sau neo cuối cùng. Nếu chỉ một phía còn câu, để trống các câu đó. Với khoảng còn câu ở cả hai phía, gọi số câu nguồn là g và số câu đích là h.
2. Dùng lại vector span để tính ma trận cosine trong khoảng trống cho từng kiểu ghép. Với mỗi ô, lấy cosine trừ đi nửa tổng của trung bình hàng và trung bình cột. Cách chấm này giảm điểm của những câu có cách diễn đạt chung và giống nhiều câu khác.
3. Chạy DTW trên lưới của khoảng trống. Ô `F(i, j)` lưu điểm tốt nhất sau khi xử lý i câu nguồn và j câu đích. Từ `F(0, 0) = 0`, thuật toán xét ba cách đi tiếp gồm ghép k câu với l câu, bỏ qua một câu nguồn hoặc bỏ qua một câu đích. Mỗi ô giữ tổng điểm cao nhất. Bỏ qua một câu làm giảm điểm 0,5 trong cấu hình song song. Với thí nghiệm chèn nội dung, tác giả dùng mức phạt −0,1 và tắt bộ lọc vị trí ở Seed.
4. Truy vết từ `F(g, h)` để lấy các cặp ghép trong khoảng trống. Đổi chỉ số cục bộ về chỉ số trong tài liệu rồi chèn các cặp vào giữa các neo. [Thuật toán 4, tr. 198](https://aclanthology.org/2026.wmt-main.11.pdf#page=16)

Giả sử Chain đã ghép S2 với nhóm T2, T3 và S4 với T6. Khoảng giữa hai neo còn S3 ở nguồn và T4, T5 ở đích. Trên lưới cục bộ, bước từ (0,0) đến (1,1) ghép S3 với T4, rồi bước đến (1,2) bỏ qua lời chú T5. Đường đi thẳng từ (0,0) đến (1,2) ghép S3 với cả T4 lẫn T5. DTW cộng điểm ghép và mức phạt bỏ câu để chọn đường đi. Nếu phương án đầu có điểm cao hơn, Extend chỉ thêm cặp S3 với T4 vào khoảng này và giữ cặp S4 với T6 làm neo.

### Biến thể multi-chain khi bản dịch đảo thứ tự

**Đầu vào.** Tập cạnh có trọng số từ Seed, giới hạn khoảng cách G và số cạnh đứng trước tối đa h được xét cho mỗi cạnh.

**Đầu ra.** Nhiều chuỗi neo giữ thứ tự bên trong và không dùng chung vị trí câu. Thứ tự giữa các chuỗi có thể khác nhau ở hai tài liệu.

Multi-chain thay bước chọn một chuỗi bằng cách tìm nhiều chuỗi cục bộ.

1. Duyệt các cạnh theo thứ tự nguồn. Với mỗi cạnh, xét ngược tối đa h cạnh. Trong số cạnh thỏa điều kiện thứ tự và khoảng cách G ở cả hai phía, lưu cạnh đứng trước cho điểm chuỗi cao nhất.
2. Bắt đầu từ cạnh chưa dùng có điểm chuỗi cao nhất và truy vết để lấy một chuỗi. Đánh dấu vị trí các câu đã dùng rồi lặp lại trên phần còn lại.
3. Chạy Extend bên trong từng chuỗi và bỏ các cặp ghép thêm nếu chúng dùng vị trí đã thuộc về chuỗi khác.

Nếu bản Việt chuyển đoạn về các vì sao lên trước đoạn về mặt trời và mặt trăng, bản dịch của S4 sẽ đứng trước bản dịch của S3. Hai đường nối cắt nhau vì S3 vẫn đứng trước S4 ở bản nguồn. Một chuỗi đơn điệu chỉ giữ được một cặp. Multi-chain có thể đặt hai cặp vào hai chuỗi nếu cả hai ứng viên qua bộ lọc ở Seed.

Khi xáo trộn thứ tự các tài liệu đích của Text+Berg, tác giả tắt bộ lọc vị trí, đặt G bằng 3, h bằng 200 và cho phép chuỗi chỉ có một neo. Strict F1 đạt 0,927 với multi-chain và 0,721 với một chuỗi. [Mục 4.6, tr. 190 và 191](https://aclanthology.org/2026.wmt-main.11.pdf#page=9)

## Kết quả thực nghiệm và giới hạn

### Dữ liệu và cách chấm điểm

| Tập dữ liệu | Văn bản và cặp ngôn ngữ | Số câu nguồn / đích | Số cặp chuẩn được chấm | Tỷ lệ cặp gồm nhiều câu ở ít nhất một phía |
|---|---|---:|---:|---:|
| Text+Berg | 7 bài viết của Câu lạc bộ Alpine Thụy Sĩ, tiếng Đức và tiếng Pháp, dóng hàng thủ công | 991 / 1.011 | 916 | 21,0% |
| MAC | 24 chương từ 6 tiểu thuyết tiếng Trung và bản dịch tiếng Anh, dóng hàng thủ công | 4.799 / 6.573 | 4.345 | 39,5% |
| OPUS Books | 7 sách thuộc hai cặp Đức/Anh và Anh/Tây Ban Nha, dóng ở cấp câu bằng máy rồi được người rà soát | 14.467 / 17.242 | 13.765 | 23,9% |

Một cặp chuẩn có thể ghép nhiều câu, chẳng hạn hai câu nguồn với một câu đích. Text+Berg còn có 58 trường hợp chỉ một phía có câu. Tác giả loại các trường hợp đó khỏi mẫu số của recall. [Mục 4.1 và 4.2](https://aclanthology.org/2026.wmt-main.11.pdf#page=7), [Bảng 5 và 6](https://aclanthology.org/2026.wmt-main.11.pdf#page=14)

Tác giả dùng cùng một chương trình để chấm các hệ thống. Precision là tỷ lệ dự đoán đúng trong số cặp hệ thống trả về, còn recall là tỷ lệ cặp chuẩn được tìm thấy. F1 là trung bình điều hòa của hai tỷ lệ. Theo tiêu chí strict, một cặp chỉ đúng nếu khớp chính xác nhóm câu ở cả hai phía. Theo tiêu chí lax, nhóm câu dự đoán chỉ cần có câu chung với cùng một cặp chuẩn ở mỗi phía. Nếu đáp án có một cặp 2:2, hai dự đoán 1:1 bên trong có thể đạt tiêu chí lax và đều trượt tiêu chí strict. [Mục 4.2](https://aclanthology.org/2026.wmt-main.11.pdf#page=7)

### So sánh với các hệ thống dóng hàng

Kết quả ghi theo thứ tự strict F1 / lax F1, trên thang từ 0 đến 1. Điểm OPUS là trung bình của bảy cuốn sách. Các cấu hình dùng LaBSE, riêng Vecalign có thêm một cấu hình dùng LASER. [Bảng 1](https://aclanthology.org/2026.wmt-main.11.pdf#page=8), [kết quả từng sách ở Bảng 7](https://aclanthology.org/2026.wmt-main.11.pdf#page=15)

| Hệ thống | Text+Berg | MAC | OPUS Books |
|---|---:|---:|---:|
| Vecalign (LASER) | 0,904 / 0,990 | 0,853 / 0,984 | 0,851 / 0,976 |
| Vecalign (LaBSE) | 0,863 / 0,989 | 0,879 / 0,996 | 0,863 / 0,979 |
| SentAlign | 0,932 / 0,989 | 0,846 / 0,973 | 0,867 / 0,962 |
| Bertalign | 0,936 / 0,989 | 0,899 / 0,993 | 0,871 / 0,975 |
| ChainAlign | 0,941 / 0,992 | 0,903 / 0,998 | 0,881 / 0,979 |

ChainAlign có strict F1 cao nhất trên cả ba tập. Trên OPUS, mô hình hơn Bertalign 0,010 và chênh lệch có ý nghĩa thống kê. Chênh lệch nhỏ hơn trên Text+Berg và MAC, với p lần lượt là 0,15 và 0,12 sau 10.000 lượt lấy mẫu lại theo tài liệu. Khi làm tròn đến ba chữ số, ChainAlign và Vecalign (LaBSE) cùng đạt lax F1 là 0,979 trên OPUS. [Bảng 1](https://aclanthology.org/2026.wmt-main.11.pdf#page=8)

### Đóng góp của từng thành phần và đối chứng với DTW

Tác giả đo strict F1 trên hai tập dóng thủ công sau mỗi lần thêm một thành phần vào cấu hình cơ sở. Trong mọi cấu hình, Extend đều xét các kiểu ghép có tối đa 5 câu tính cả hai phía. Thay đổi ở hàng thứ hai chỉ mở rộng tập ứng viên ở Seed. [Bảng 2](https://aclanthology.org/2026.wmt-main.11.pdf#page=8)

| Cấu hình tích lũy | Text+Berg | MAC |
|---|---:|---:|
| Seed dùng 1:1, 2:1, 1:2 và chấm bằng cosine | 0,915 | 0,807 |
| Thêm tất cả kiểu span có k + l ≤ 5 | 0,930 | 0,874 |
| Bình phương cosine khi tính trọng số | 0,940 | 0,888 |
| Thêm hệ số tỷ lệ độ dài ký tự | 0,941 | 0,903 |

Trên MAC, mở rộng các kiểu ghép ở Seed làm strict F1 tăng từ 0,807 lên 0,874, mức tăng lớn nhất trong các bước thử. Đây cũng là tập có tỷ lệ cặp nhiều câu cao nhất. Nếu Seed thiếu ứng viên kiểu 1:3, Chain có thể chốt cặp 1:2 và Extend sẽ giữ ranh giới của cặp đã chọn. [Mục 4.4](https://aclanthology.org/2026.wmt-main.11.pdf#page=7)

Để so sánh cách chọn cặp, tác giả giữ nguyên hàm trọng số cạnh và chạy DTW trên toàn lưới câu. DTW đạt strict F1 là 0,922 trên Text+Berg, 0,897 trên MAC và 0,876 trên OPUS. ChainAlign cao hơn lần lượt 0,019, 0,006 và 0,005. [Bảng 2 và chú thích](https://aclanthology.org/2026.wmt-main.11.pdf#page=8)

### Khả năng xử lý nội dung chèn và đảo thứ tự

| Thí nghiệm | Cách tạo dữ liệu và cấu hình | Kết quả strict F1 |
|---|---|---|
| Chèn nội dung vào một phía | Lấy câu từ tài liệu Text+Berg thứ bảy chèn vào phía nguồn của sáu tài liệu còn lại. Tỷ lệ chèn từ 0% đến 60%, tại giữa văn bản hoặc vị trí 1/4. ChainAlign tắt band và dùng mức phạt bỏ câu −0,1. | Khi chèn 60% ở giữa, ChainAlign giảm từ 0,950 xuống 0,920. SentAlign giảm từ 0,941 xuống 0,934, Bertalign từ 0,949 xuống 0,709 và Vecalign (LaBSE) từ 0,874 xuống 0,812. Khi chèn 60% tại vị trí 1/4, ChainAlign đạt 0,929. |
| Đảo thứ tự các tài liệu | Nối bảy tài liệu Text+Berg theo thứ tự gốc ở phía nguồn và hoán vị thứ tự tài liệu ở phía đích. So sánh một chuỗi với nhiều chuỗi trên cùng đầu vào gồm 991 câu nguồn và 1.011 câu đích. | Một chuỗi đạt 0,721. Nhiều chuỗi đạt 0,927, gần mức 0,941 khi dóng riêng từng tài liệu. |

Hệ số độ dài nhạy với lượng câu chèn thêm ở một phía. Khi bỏ hệ số này, mức giảm strict F1 của ChainAlign ở tỷ lệ chèn 60% giữa văn bản thu hẹp từ 0,030 xuống 0,008. Điểm 0,927 trong thí nghiệm đảo thứ tự đo khả năng dóng lại khi các khối tài liệu đổi chỗ. [Mục 4.5 và 4.6](https://aclanthology.org/2026.wmt-main.11.pdf#page=8), [Bảng 8](https://aclanthology.org/2026.wmt-main.11.pdf#page=15)

### Thời gian chạy và độ nhạy của thuật toán

- Hình 4 đo thời gian chạy sau khi đã có embedding. Kích thước đầu vào là trung bình nhân của số câu nguồn và đích. Tác giả dùng AMD EPYC 7R13 với 8 vCPU và 16 GB RAM, lấy trung vị 5 lượt đo sau 4 lượt khởi động. ChainAlign mất 0,04 giây ở khoảng 200 câu và 14,1 giây ở khoảng 14.000 câu. Vecalign mất lần lượt 0,23 và 14,7 giây. ChainAlign chậm hơn Bertalign khoảng 1,4 lần do tính trước 10 ma trận tương đồng. Chọn chuỗi tốn O(E log E) với E ứng viên. Tính tương đồng tốn O(NM) với N câu nguồn và M câu đích. [Mục 3.4](https://aclanthology.org/2026.wmt-main.11.pdf#page=6), [Hình 4 và mục 4.7](https://aclanthology.org/2026.wmt-main.11.pdf#page=9)
- Khi tác giả tắt đồng thời ngưỡng cosine, dải lọc vị trí và top-K, strict F1 thay đổi trong phạm vi 0,004. Ban đầu, tác giả chọn ngưỡng 0,3 trên Text+Berg và MAC. Khi dùng các tài liệu tách riêng hoặc dùng OPUS để chọn lại ngưỡng, điểm chênh tối đa 0,002 so với số đã báo cáo. [Mục 3.4 và 4.2](https://aclanthology.org/2026.wmt-main.11.pdf#page=6)
- Trên Text+Berg và MAC, ChainAlign có xu hướng tách một nhóm câu thành quá nhiều cặp nhỏ. Tăng mức phạt theo khoảng cách giữa các neo làm số lỗi tách giảm từ 36 xuống 18, đồng thời làm tăng lỗi gộp. Strict F1 thay đổi tối đa 0,004. Hai tập đạt điểm cao nhất ở hai mức phạt khác nhau. [Mục 5](https://aclanthology.org/2026.wmt-main.11.pdf#page=10)

### Giới hạn đối với đồ án Hán Việt

Tác giả đánh giá ChainAlign với LaBSE trên bốn cặp ngôn ngữ. Trong số đó, MAC ghép tiểu thuyết tiếng Trung với bản dịch tiếng Anh. Đồ án Hán Việt cần tự đo chất lượng dóng hàng trên Hán văn cổ và tiếng Việt, cũng như ảnh hưởng của cách tách câu và độ phù hợp của ngưỡng cosine 0,3. Nhãn ban đầu của OPUS do máy tạo nên thiên về cặp 1:1. Tác giả dùng OPUS để so sánh hệ thống và dùng hai tập dóng thủ công để đo đóng góp của từng thành phần. Các số liệu trong mục này do tác giả bài báo công bố. [Mục 4.1](https://aclanthology.org/2026.wmt-main.11.pdf#page=7), [mục 8](https://aclanthology.org/2026.wmt-main.11.pdf#page=11)

## Tài liệu tham khảo

Goldner, O. N., & Gramazio, C. C. (2026). *ChainAlign: Cross-Lingual Sentence Alignment via Sparse Co-linear Chaining*. Proceedings of the Eleventh Conference on Machine Translation, 183-198. Association for Computational Linguistics. [ACL Anthology](https://aclanthology.org/2026.wmt-main.11/)

Báo cáo có sử dụng AI để hỗ trợ viết từ PDF bài báo và trang ACL Anthology. Cần rà soát nội dung và trích dẫn theo quy định của môn học trước khi nộp.
