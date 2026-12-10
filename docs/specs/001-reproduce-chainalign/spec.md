# Feature Specification — Tái hiện thuật toán ChainAlign

**Nhánh hiện tại** `reproduce-paper`<br>
**Ngày tạo** 2026-12-10<br>
**Trạng thái** Sẵn sàng lập kế hoạch<br>
**Yêu cầu** Chia ChainAlign thành các phần nhỏ, xác định đầu vào, hành vi cần tái hiện và cách nghiệm thu từng phần. Cho phép thay đổi cấu hình và siêu tham số giữa các lần chạy để tái lập và làm thí nghiệm.

## User Scenarios & Testing

### 1. Dóng hàng hai văn bản bằng một chuỗi neo (P1)

Nhóm dự án muốn đưa vào hai dãy câu đã tách và nhận các cặp dóng hàng có thể đối chiếu về câu gốc.

**Giá trị** Đây là pipeline chính của bài báo. Có thể nghiệm thu bằng dữ liệu nhỏ với vector và điểm đã biết, rồi chạy từ văn bản thật với LaBSE.

1. **Cho** hai dãy câu và vector đã biết, **khi** chạy Seed, **thì** mỗi kiểu ghép trả các cạnh đúng theo thứ tự lọc và công thức trọng số, kể cả ứng viên ghép nhiều câu.
2. **Cho** tập cạnh gồm cạnh liền kề, cạnh chồng và cạnh giao nhau, **khi** chạy Chain, **thì** chuỗi trả về hợp lệ và đạt cùng tổng điểm tối ưu với quy hoạch động vét cạn trên chính tập cạnh đó.
3. **Cho** chuỗi neo cố định cùng khoảng trống hai phía và một phía, **khi** chạy Extend, **thì** kết quả giữ nguyên neo, khôi phục chỉ số gốc, ghép theo đường đi tối ưu trong khoảng trống và liệt kê được các câu bị bỏ qua.
4. **Cho** một trích đoạn Hán–Việt đã tách câu, **khi** chạy từ văn bản với cấu hình LaBSE, **thì** nhóm nhận được cặp dóng hàng và có thể truy về câu nguồn, câu đích và giai đoạn đã tạo cặp.

### 2. Chạy lại và thay đổi cấu hình thí nghiệm (P2)

Người làm thí nghiệm muốn chạy lại một cấu hình đã lưu hoặc thay đổi một yếu tố trên cùng đầu vào.

**Giá trị** Nhóm có thể kiểm tra tác động của từng thay đổi và xác định cấu hình đã tạo ra một kết quả.

1. **Cho** điểm Seed và cấu hình chuẩn, **khi** chỉ đổi top-K từ 10 thành 1, **thì** mỗi hàng của từng kiểu ghép giữ tối đa một cạnh và bản ghi hai lần chạy thể hiện đúng giá trị đã dùng.
2. **Cho** một khoảng trống cố định có đường ghép và đường bỏ câu cạnh tranh, **khi** chỉ đổi chi phí bỏ câu, **thì** điểm và đường đi khớp với giá trị mới. Tập cạnh Seed và chuỗi neo giữ nguyên trong phép thử này.
3. **Cho** dữ liệu, cấu hình hiệu lực và môi trường thực thi đã ghi lại, **khi** chạy lại, **thì** thu được cùng cặp dóng hàng, cùng câu chưa ghép và cùng cấu hình hiệu lực.

### 3. Dóng hàng hai văn bản có khối đảo thứ tự (P3)

Nhóm muốn bật multi-chain để giữ được các cặp đúng trong từng khối khi thứ tự giữa các khối thay đổi.

**Giá trị** Có thể kiểm tra biến thể §4.6 trên các cạnh tạo sẵn, độc lập với chất lượng embedding.

1. **Cho** hai khối có các cạnh đúng đảo thứ tự giữa nguồn và đích, **khi** bật multi-chain, **thì** hệ thống tìm được cả hai khối. Mỗi chuỗi giữ thứ tự nội bộ.
2. **Cho** hai chuỗi với khoảng trống có thể sinh cặp dùng lại câu đã thuộc chuỗi khác, **khi** chạy Extend, **thì** kết quả giữ các neo đã chọn và loại cặp mở rộng có xung đột. Mỗi câu xuất hiện trong tối đa một cặp.

### Edge Cases

- Một phía hoặc cả hai phía rỗng trả về danh sách cặp rỗng và xác định toàn bộ câu còn lại là chưa ghép. Câu chỉ có khoảng trắng bị báo lỗi cùng vị trí để tránh làm lệch chỉ số và tính tỷ lệ độ dài trên đầu vào không hợp lệ.
- Kiểu ghép dài hơn số câu có sẵn ở một phía được bỏ qua. Hai span kề nhau được phép nối khi đầu mút kết thúc của span trước bằng vị trí bắt đầu của span sau.
- Cosine bằng ngưỡng được giữ. Độ lệch bằng biên dải bị loại. Hòa điểm tại top-K, khi chọn neo hoặc khi truy vết DTW tuân theo quy tắc cố định và được ghi lại.
- Không có cạnh Seed thì Chain trả chuỗi rỗng. Mặc định của bản tái lập là báo các câu chưa ghép nếu không có neo ở cả hai chế độ. Phụ lục A bỏ ngỏ trường hợp này.
- Khoảng trống chỉ có câu ở một phía để các câu đó chưa ghép. Bước DTW chỉ được đi từ trạng thái hợp lệ trong lưới.

## Requirements

### Functional Requirements

#### A. Đầu vào và embedding (§3.1)

- **FR-001** — Nhận hai dãy câu theo thứ tự của một cặp tài liệu đã tách câu. Biểu diễn mỗi span liên tiếp bằng khoảng nửa mở `[start, end)` bắt đầu từ 0 và bảo toàn liên hệ với định danh câu hoặc đoạn gốc nếu có.
- **FR-002** — Tạo đủ span cần cho các kiểu ghép của Seed và Extend. Nối nội dung các câu trong từng span bằng một dấu cách rồi mã hóa cả span bằng LaBSE ở cấu hình bài báo. Với giới hạn mặc định, mỗi phía có span dài từ 1 đến 4 câu nếu đủ dữ liệu.
- **FR-003** — Cho phép kiểm tra Seed và Extend bằng vector có sẵn và Chain bằng cạnh có sẵn. Trong lần chạy từ văn bản, Extend dùng lại vector đã tính của đúng span. [Mục 3.1 và Phụ lục A](https://aclanthology.org/2026.wmt-main.11.pdf#page=3)

#### B. Seed — sinh và chấm điểm ứng viên (Thuật toán 2)

- **FR-004** — Với mỗi kiểu ghép `(k,l)` hợp lệ, tính cosine giữa span nguồn dài `k` và span đích dài `l`. Mặc định xét cả 10 kiểu có `k,l ≥ 1` và `k+l ≤ 5`, gồm 1:1, 1:n, n:1 và n:m.
- **FR-005** — Trong từng kiểu ghép, nếu bật dải vị trí thì chỉ giữ `|i/N_k − j/M_l| < b`, với `N_k` và `M_l` là số span hợp lệ của hai phía ở kiểu ghép đó. Lọc tiếp theo cosine `≥ τ`, rồi giữ tối đa K cột có cosine cao nhất trên mỗi hàng nguồn.
- **FR-006** — Tính trọng số sau khi lọc. Gọi `r` là tổng độ dài ký tự nguồn chia tổng độ dài ký tự đích của cặp đầu vào. Với độ dài span `c_s,c_t` bằng tổng độ dài các câu thành phần, tính `q = min(c_s,r·c_t) / max(c_s,r·c_t)` và `w = cosine^p × log₂(1+q)^a`. Khi tắt hệ số độ dài, dùng hệ số 1. Trả tập cạnh gồm hai span, cosine và trọng số để đối chiếu. [Phương trình 1 và Thuật toán 2](https://aclanthology.org/2026.wmt-main.11.pdf#page=14)

#### C. Chain — chọn một chuỗi neo tối ưu (Thuật toán 3)

- **FR-007** — Quét cạnh theo vị trí bắt đầu ở nguồn rồi ở đích. Một cạnh đứng trước chỉ đủ điều kiện khi đầu mút kết thúc của nó không vượt vị trí bắt đầu của cạnh hiện tại ở cả hai phía.
- **FR-008** — Tái hiện phép truy vấn cực đại tiền tố bằng cây Fenwick với các đầu mút đích đã xếp hạng, chỉ đưa vào truy vấn các cạnh đã đủ điều kiện ở phía nguồn. Cộng trọng số hiện tại với điểm tốt nhất truy vấn được hoặc 0 nếu bắt đầu chuỗi. Lưu cạnh trước, truy vết từ điểm cao nhất và trả chuỗi theo thứ tự nguồn.
- **FR-009** — Kiểm chứng trên các tập cạnh nhỏ bằng quy hoạch động xét đầy đủ quan hệ đứng trước trên cùng tập cạnh. So sánh tổng điểm và tính hợp lệ. Hai chuỗi khác nhau có thể cùng đạt điểm tối ưu. [Thuật toán 3](https://aclanthology.org/2026.wmt-main.11.pdf#page=15)

#### D. Extend — dóng hàng trong khoảng trống (Thuật toán 4)

- **FR-010** — Xác định khoảng trống trước neo đầu, giữa hai neo và sau neo cuối ở chế độ một chuỗi. Với mỗi khoảng trống hai phía, xét các kiểu ghép nằm trọn trong khoảng, lấy cosine rồi tính điểm ghép bằng cosine trừ trung bình của hai giá trị gồm trung bình hàng và trung bình cột trong chính ma trận cục bộ của kiểu ghép. Xét toàn bộ lưới cục bộ.
- **FR-011** — Tìm đường đi DTW có tổng điểm cao nhất từ đầu đến cuối khoảng trống. Bước ghép tiêu thụ `k,l` câu và cộng điểm ghép. Bước bỏ câu tiêu thụ đúng một câu ở một phía và cộng chi phí `δ`. Truy vết để lấy các bước ghép và đổi chỉ số cục bộ về chỉ số tài liệu.
- **FR-012** — Gộp neo và cặp mở rộng theo thứ tự nguồn. Kết quả cho biết cặp đến từ Chain hay Extend và những vị trí câu chưa được ghép ở mỗi phía. Mỗi câu có tối đa một cặp. [Thuật toán 4](https://aclanthology.org/2026.wmt-main.11.pdf#page=16)

#### E. Multi-chain — dóng các khối đảo thứ tự (§4.6)

- **FR-013** — Ở chế độ multi-chain, dùng quy hoạch động giới hạn số cạnh đứng trước được xét `h` và khoảng cách tối đa `G` trên từng phía. Cặp neo liên tiếp vẫn phải thỏa điều kiện thứ tự và không chồng lấn trong một chuỗi.
- **FR-014** — Truy vết từ cạnh có điểm tốt nhất trong số các điểm bắt đầu còn hợp lệ. Nếu gặp cạnh chồng lên vị trí đã được chuỗi khác nhận, dừng trước cạnh đó. Chỉ nhận phần vừa truy vết nếu đủ số neo tối thiểu, rồi đánh dấu các vị trí của chuỗi là đã dùng. Xét mỗi điểm bắt đầu tối đa một lần. Các chuỗi có thể giao nhau về thứ tự giữa hai phía, với điều kiện mỗi vị trí câu được một chuỗi sử dụng tối đa một lần.
- **FR-015** — Mở rộng chỉ trong khoảng giữa các neo của từng chuỗi. Giữ các neo, loại cặp Extend xung đột với vị trí đã được chuỗi khác sử dụng và áp dụng thứ tự xử lý cố định khi hai cặp Extend tranh cùng vị trí. [Mục 4.6](https://aclanthology.org/2026.wmt-main.11.pdf#page=9)

#### F. Cấu hình có thể thay đổi và tái sử dụng

- **FR-016** — Lưu mỗi cấu hình khởi đầu và mỗi biến thể thí nghiệm thành một tệp TOML riêng trong thư mục `configs/chainalign/`. Cho phép chọn tệp cấu hình theo lần chạy mà không cần sửa mã nguồn. Mặc định Seed và Extend dùng cùng tập kiểu ghép. Cho phép giới hạn riêng các kiểu ghép Seed để chạy ablation với `(1,1),(1,2),(2,1)` trong khi Extend vẫn dùng đủ 10 kiểu.
- **FR-017** — Có ba cấu hình khởi đầu có thể chạy lại. Các giá trị chung là LaBSE, giới hạn 5, `τ=0.3`, `K=10`, `p=2`, `a=0.5` và bật hệ số độ dài. Các giá trị khác biệt nằm trong bảng thứ hai.
- **FR-018** — Kiểm tra cấu hình trước khi dóng hàng. Giới hạn tổng số câu là số nguyên từ 2. Các kiểu ghép khai báo riêng phải có độ dài dương ở cả hai phía và tuân theo giới hạn đó. Khi bật, ngưỡng cosine thuộc `[-1,1]`, dải thuộc `(0,1]` và top-K là số nguyên dương. `p` là số thực dương, `a` là số thực không âm, `δ` là số thực không dương. `G` là số nguyên không âm, còn `h` và số neo tối thiểu là số nguyên dương. Thông báo lỗi phải chỉ ra tên và giá trị vi phạm. Nếu số mũ cosine không nguyên và bộ lọc giữ lại cạnh cosine âm, báo lỗi trước khi tính trọng số cạnh đó.
- **FR-019** — Với mỗi lần chạy, lưu toàn bộ giá trị hiệu lực sau khi áp dụng mặc định và ghi đè, định danh hoặc dấu vân tay dữ liệu, phiên bản thuật toán, checkpoint và revision thực tế của encoder, thiết lập có ảnh hưởng đến embedding và seed ngẫu nhiên nếu được sử dụng. Cho phép dùng lại bản ghi để chạy với cùng đầu vào và thiết lập. Ghi rõ quy tắc phá hòa, chính sách khi không có neo và sai khác so với giả mã.

| Thành phần | Giá trị cần cấu hình |
| --- | --- |
| Embedding | Tên và revision encoder, thiết lập giới hạn token và cắt chuỗi nếu có ảnh hưởng đến đầu ra |
| Kiểu ghép | Giới hạn tổng số câu `k+l` và tập kiểu ghép Seed tùy chọn |
| Lọc Seed | Ngưỡng cosine `τ`, dải `b`, top-K theo hàng và khả năng tắt từng bộ lọc |
| Trọng số Seed | Số mũ cosine `p`, bật hoặc tắt hệ số độ dài và số mũ `a` |
| Chain | Chế độ một hoặc nhiều chuỗi. Khi dùng nhiều chuỗi có thêm `G`, `h`, số neo tối thiểu |
| Extend | Chi phí bỏ qua một câu `δ` |
| Phép thử ngẫu nhiên | Seed khi sinh hoặc xáo trộn dữ liệu thí nghiệm |

| Cấu hình | Dải Seed | Chain | `δ` | Thiết lập multi-chain |
| --- | --- | --- | --- | --- |
| Gần song song | 0.15 | Một chuỗi | −0.5 | — |
| Chèn nội dung | Tắt | Một chuỗi | −0.1 | — |
| Đảo thứ tự | Tắt | Nhiều chuỗi | −0.1 theo mặc định dự án | `G=3`, `h=200`, tối thiểu 1 neo |

Các cấu hình dựa trên Bảng 4 và §4.6. Chi phí `δ` của cấu hình đảo thứ tự lấy từ thiết lập không song song ở Phụ lục A vì §4.6 không nêu giá trị riêng. [Bảng 4](https://aclanthology.org/2026.wmt-main.11.pdf#page=13) · [Mục 4.6](https://aclanthology.org/2026.wmt-main.11.pdf#page=9)

### Key Entities

- **Cặp tài liệu và câu** — Hai dãy câu đã tách, giữ thứ tự và có thể mang định danh từ dữ liệu đầu vào.
- **Span và embedding** — Khoảng câu liên tiếp của một phía cùng vector đại diện.
- **Cạnh ứng viên và neo** — Cặp span có cosine và trọng số. Cạnh được chọn vào chuỗi trở thành neo.
- **Khoảng trống và kết quả dóng hàng** — Vùng chưa được neo xử lý, tập cặp đầu ra và vị trí câu chưa ghép.
- **Bản ghi lần chạy** — Cấu hình hiệu lực, nguồn dữ liệu và phiên bản cần để chạy lại kết quả.

## Success Criteria

### Measurable Outcomes

- **SC-001** — Bộ kiểm tra Seed xác nhận đủ 10 kiểu ghép mặc định trên đầu vào đủ dài. Mọi cạnh trong các ca kiểm thử qua đúng điều kiện dải, ngưỡng và top-K, với trọng số khớp giá trị tính tay trong dung sai đã công bố.
- **SC-002** — 100% ca kiểm thử Chain có cùng tổng điểm tối ưu với quy hoạch động đối chứng trong dung sai đã công bố. 100% neo trả về tuân thủ điều kiện thứ tự và không chồng lấn ở cả hai phía.
- **SC-003** — Bộ kiểm tra Extend bao phủ khoảng trước, giữa và sau neo, khoảng một phía, cùng ít nhất một đường ghép nhiều câu và một đường bỏ câu. Mọi ca khớp các cặp, câu chưa ghép và chỉ số gốc dự kiến.
- **SC-004** — Trên ca đảo hai khối, multi-chain thu được toàn bộ cặp đúng đã cài trong dữ liệu kiểm tra. Ca xung đột Extend trả về 0 vị trí câu bị dùng lại.
- **SC-005** — Chạy lại ít nhất hai lần với cùng đầu vào, cấu hình và môi trường cho cùng cặp và cùng câu chưa ghép. Hai phép thử đổi riêng top-K và chi phí bỏ câu cho kết quả dự kiến và mỗi bản ghi thể hiện đúng giá trị hiệu lực.
- **SC-006** — Hoàn thành ít nhất một lần chạy từ văn bản Hán–Việt đã tách câu bằng LaBSE. Với mọi cặp trả ra, người đọc truy được câu ở cả hai phía và đối chiếu được cặp thuộc Chain hay Extend. Lần chạy ghi số câu hai phía, số cặp, số câu chưa ghép và thời gian xử lý.

## Assumptions

- Phạm vi bắt đầu từ hai dãy câu và kết thúc ở kết quả dóng hàng có thể chạy lại. Dữ liệu Đại Việt Sử Ký Toàn Thư dùng cho một lần chạy thử. Đầu ra tiền xử lý hiện có là dữ liệu đoạn và cần được xác nhận đã tách thành câu trước khi đưa vào thuật toán.
- Phạm vi kiểm chứng gồm đối chiếu từng bước thuật toán và chạy thử đầu cuối. Tạo gold, đánh giá F1, tái tạo bảng benchmark, chạy baseline DTW toàn tài liệu, thí nghiệm phạt khoảng cách giữa các neo, dóng hàng đồng thời ba ngôn ngữ trở lên, và fine-tune encoder nằm ngoài phạm vi.
- Cấu hình chuẩn theo giả mã Phụ lục A khi phần diễn giải và giả mã khác mức chi tiết, cụ thể là chuẩn hóa dải theo độ phân giải và lấy top-K theo hàng nguồn. Cấu hình chuẩn của một chuỗi tối đa hóa tổng trọng số cạnh, với phạt khoảng cách giữa neo bằng 0.
- Dừng multi-backtrack trước cạnh xung đột là quy ước của bản tái lập. Bài báo mô tả việc đánh dấu vị trí đã dùng nhưng chưa quy định cách xử lý khi truy vết gặp cạnh chồng. Quy tắc phá hòa, xử lý xung đột và trường hợp không có neo phải được ghi lại và kiểm tra bằng ca nhỏ. [Phụ lục A](https://aclanthology.org/2026.wmt-main.11.pdf#page=13) · [Mục 4.6](https://aclanthology.org/2026.wmt-main.11.pdf#page=9)
