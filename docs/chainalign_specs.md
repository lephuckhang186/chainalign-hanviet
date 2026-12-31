# Đặc tả cấu hình ChainAlign

Đặc tả này dùng để tái lập ChainAlign của Goldner và Gramazio. Các giá trị mặc định lấy từ Bảng 4. Quy tắc triển khai lấy từ Thuật toán 2, 3 và 4. Cấu hình multi-chain lấy từ thí nghiệm đảo thứ tự ở Mục 4.6. [Bảng 4](https://aclanthology.org/2026.wmt-main.11.pdf#page=13), [giả mã Seed](https://aclanthology.org/2026.wmt-main.11.pdf#page=14), [giả mã Chain](https://aclanthology.org/2026.wmt-main.11.pdf#page=15), [giả mã Extend](https://aclanthology.org/2026.wmt-main.11.pdf#page=16), [mục 4.6](https://aclanthology.org/2026.wmt-main.11.pdf#page=9)

## 1. Cấu hình theo chế độ

| Tham số | Văn bản gần song song | Thí nghiệm chèn nội dung | Thí nghiệm đảo thứ tự |
|---|---|---|---|
| Encoder | LaBSE | LaBSE | LaBSE |
| Tổng số câu tối đa mỗi cặp span | 5 | 5 | 5 |
| Ngưỡng cosine `τ` | 0,3 | 0,3 | 0,3 |
| Top-K theo hàng và độ phân giải | 10 | 10 | 10 |
| Dải đường chéo `b` | 0,15 | Tắt | Tắt |
| Chọn chuỗi | Một chuỗi, cây Fenwick | Một chuỗi, cây Fenwick | Multi-chain, quy hoạch động giới hạn khoảng cách |
| Mức phạt mỗi câu bỏ qua trong Extend `δ` | −0,5 | −0,1 | Mục 4.6 không ghi riêng. Nếu áp dụng cấu hình không song song của Phụ lục A thì dùng −0,1 |
| Khoảng cách tối đa `G` mỗi phía | — | — | 3 câu |
| Số cạnh đứng trước được xét tối đa `h` | — | — | 200 cạnh |
| Số neo tối thiểu mỗi chuỗi | — | — | 1 |

Các cấu hình trong bảng dùng công thức trọng số đầy đủ ở mục Seed. Trong thí nghiệm chèn nội dung, tác giả còn chạy một biến thể bỏ hệ số tỷ lệ độ dài. [Mục 4.5 và Bảng 3](https://aclanthology.org/2026.wmt-main.11.pdf#page=8), [Bảng 4](https://aclanthology.org/2026.wmt-main.11.pdf#page=13)

## 2. Embedding và Seed

**Đầu vào.** Hai dãy đã tách câu, gồm `N` câu nguồn và `M` câu đích. Trong giả mã, chỉ số bắt đầu từ 0 và span dùng khoảng nửa mở `[start, end)`.

| Thành phần | Giá trị và cách áp dụng |
|---|---|
| Encoder | `sentence-transformers/LaBSE`. Nối các câu trong span bằng một dấu cách rồi mã hóa toàn bộ span. |
| Độ dài span | Tạo vector cho span liên tiếp dài 1 đến 4 câu. Xét mọi cặp `(k, l)` với `k ≥ 1`, `l ≥ 1` và `k + l ≤ 5`. Mười cặp là `(1,1), (1,2), (2,1), (1,3), (2,2), (3,1), (1,4), (2,3), (3,2), (4,1)`. |
| Điểm trước lọc | Cosine giữa vector span nguồn và đích. Với độ phân giải `(k, l)`, ma trận có `Nₖ = N − k + 1` hàng và `Mₗ = M − l + 1` cột khi hai phía có đủ câu. |
| Dải đường chéo | Khi bật, giữ ô có `abs(i/Nₖ − j/Mₗ) < b`, với `b = 0.15`. Phần mô tả dùng `N, M` để giải thích dải, còn Thuật toán 2 dùng kích thước ma trận theo từng độ phân giải. Đặc tả này theo giả mã. |
| Ngưỡng cosine | Giữ ô có điểm `C[i,j] ≥ 0.3`. Áp dụng trên cosine trước khi bình phương và nhân hệ số độ dài. |
| Top-K | Giữ tối đa 10 ô có cosine cao nhất trong mỗi hàng nguồn của từng độ phân giải sau khi lọc dải và ngưỡng. Thuật toán 2 dùng lọc theo hàng. Mục 3.1 đề cập lọc top-K hai chiều như một tùy chọn. |

Với mỗi ô còn lại, gọi `c_s` và `c_t` là tổng số ký tự các câu thuộc hai span. Gọi `r` là tổng số ký tự nguồn chia cho tổng số ký tự đích trên đầu vào. Các tổng này cộng độ dài từng câu theo giả mã. Tính trọng số như sau.

```text
q = min(c_s, c_t * r) / max(c_s, c_t * r)
length_factor = log2(1 + q) ** 0.5
weight = cosine ** 2 * length_factor
```

Số mũ cosine là `2`, số mũ của hệ số độ dài là `0.5`. Trong biến thể bỏ hệ số độ dài, đặt `length_factor = 1`. Đầu ra của Seed là các cạnh `(src_start, src_end, tgt_start, tgt_end, weight)`. Các vector span được dùng lại ở Extend. [Mục 3.1](https://aclanthology.org/2026.wmt-main.11.pdf#page=3), [phương trình 1](https://aclanthology.org/2026.wmt-main.11.pdf#page=4), [Thuật toán 2](https://aclanthology.org/2026.wmt-main.11.pdf#page=14)

## 3. Chọn chuỗi neo

### Một chuỗi với cây Fenwick

- Sắp cạnh theo `(src_start, tgt_start)`. Với cạnh hiện tại, chỉ đưa vào cây những cạnh trước đã kết thúc ở nguồn, tức `prev.src_end ≤ current.src_start`.
- Truy vấn điểm lớn nhất trong tiền tố của cây theo đầu mút đích, với `prev.tgt_end ≤ current.tgt_start`. Hai span liền kề được phép dùng chung đầu mút. Dùng điểm trước bằng 0 khi bắt đầu chuỗi mới.
- Điểm chuỗi bằng tổng trọng số cạnh, tức hệ số phạt khoảng cách giữa neo `λ = 0`. Lưu cạnh trước để truy vết từ cạnh có điểm cao nhất. Đầu ra là một chuỗi neo giữ thứ tự và không chồng lấn ở hai phía. [Thuật toán 3](https://aclanthology.org/2026.wmt-main.11.pdf#page=15), [mục 5](https://aclanthology.org/2026.wmt-main.11.pdf#page=10)

### Nhiều chuỗi cho văn bản đảo thứ tự

- Thay truy vấn Fenwick bằng cách xét ngược tối đa `h = 200` cạnh trước mỗi cạnh hiện tại. Cạnh đứng trước phải tương thích về thứ tự và có khoảng cách đến cạnh hiện tại không quá `G = 3` câu ở mỗi phía. Khoảng cách là số câu nằm giữa hai span.
- Truy vết từ cạnh chưa dùng có điểm cao nhất, đánh dấu các vị trí đã dùng rồi lặp lại để lấy nhiều chuỗi. Độ dài tối thiểu của chuỗi là một neo. Các chuỗi có thể khác thứ tự giữa hai văn bản.
- Chạy Extend bên trong từng chuỗi và loại các cặp ghép thêm xung đột với vị trí câu đã thuộc chuỗi khác. [Mục 4.6](https://aclanthology.org/2026.wmt-main.11.pdf#page=9)

## 4. Extend bằng DTW cục bộ

**Đầu vào.** Chuỗi neo, vector span, số câu hai phía và mức phạt bỏ câu. Giả mã cho chế độ một chuỗi xét khoảng trước neo đầu, giữa các neo và sau neo cuối. DTW chạy khi khoảng còn câu ở cả hai phía. Câu trong khoảng chỉ có một phía được để trống.

| Thành phần | Giá trị và cách áp dụng |
|---|---|
| Kiểu ghép | Dùng cùng 10 độ phân giải `k + l ≤ 5` như Seed, với span nằm trọn trong khoảng đang xử lý. |
| Điểm ghép | Tính ma trận cosine mới trong khoảng trống cho từng độ phân giải. Điểm mỗi ô bằng `cosine − 0.5 × (trung_bình_hàng + trung_bình_cột)`. Hệ số `0.5` ở đây dùng để lấy trung bình và có vai trò khác số mũ của hệ số độ dài ở Seed. |
| Phạm vi tìm kiếm | DTW chạy trên toàn lưới cục bộ của khoảng trống, không áp dụng dải, ngưỡng cosine hay top-K của Seed. |
| Bước bỏ câu | `(1, 0)` bỏ một câu nguồn và `(0, 1)` bỏ một câu đích. Mỗi bước cộng `δ = −0.5` ở chế độ gần song song hoặc `δ = −0.1` ở cấu hình không song song của Phụ lục A. |
| Khởi tạo và truy vết | Đặt `F(0,0) = 0` và các ô khác ban đầu là `−∞`. Tại mỗi ô, lấy điểm lớn nhất từ bước ghép span hoặc bước bỏ câu hợp lệ. Truy vết từ cuối lưới và đổi các cặp ghép về chỉ số tài liệu. |

**Đầu ra.** Các cặp tìm thêm được xen vào giữa những neo đã chọn. Câu đi qua bước bỏ câu không có cặp trong đầu ra. [Mục 3.3](https://aclanthology.org/2026.wmt-main.11.pdf#page=5), [Thuật toán 4](https://aclanthology.org/2026.wmt-main.11.pdf#page=16)

## 5. Các cấu hình đối chứng trong bài báo

| Thí nghiệm | Thay đổi so với cấu hình chính |
|---|---|
| Ablation kiểu ghép | Cấu hình cơ sở chỉ dùng `(1,1), (2,1), (1,2)` ở Seed và dùng cosine trực tiếp làm trọng số. Extend vẫn dùng đủ 10 kiểu ghép. Sau đó thêm lần lượt đủ kiểu ghép cho Seed, bình phương cosine và hệ số tỷ lệ độ dài. |
| DTW toàn lưới | Dùng DTW trên toàn lưới tài liệu với cùng hàm trọng số cạnh ở phương trình 1. |
| Độ nhạy của bộ lọc | Tác giả thử tắt ngưỡng cosine, dải đường chéo và top-K cùng lúc. Mục 4.2 cũng ghi nhận khoảng ngưỡng cosine từ 0,20 đến 0,30 cho kết quả ổn định trong các phép đo tương ứng. |
| Phạt khoảng cách trong Chain | Thử trừ `λ × (g_s + g_t)` khi nối hai neo, với `g_s` và `g_t` là số câu nằm giữa chúng. Điểm đạt đỉnh gần `λ = 0.005` trên Text+Berg và `λ = 0.05` trên MAC. Cấu hình chính dùng `λ = 0`. |

[Mục 3.4](https://aclanthology.org/2026.wmt-main.11.pdf#page=6), [mục 4.2](https://aclanthology.org/2026.wmt-main.11.pdf#page=7), [Bảng 2](https://aclanthology.org/2026.wmt-main.11.pdf#page=8), [mục 5](https://aclanthology.org/2026.wmt-main.11.pdf#page=10)

## 6. Chi tiết cần ghi lại khi tái lập

Bài báo nêu tên encoder và giả định đầu vào đã tách câu. Các mục phương pháp và Phụ lục A không chỉ định revision của checkpoint, batch size, độ dài token tối đa, chính sách cắt chuỗi hay cách phá hòa khi cosine hoặc điểm chuỗi bằng nhau. Giả mã Extend cũng truy cập neo đầu và cuối mà không mô tả trường hợp Chain trả về chuỗi rỗng. Nếu bản tái lập cần quyết định các trường hợp này, ghi giá trị hoặc quy tắc đã dùng cùng kết quả thực nghiệm. [Mục 3.1](https://aclanthology.org/2026.wmt-main.11.pdf#page=3), [Phụ lục A](https://aclanthology.org/2026.wmt-main.11.pdf#page=13)
