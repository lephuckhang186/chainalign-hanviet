# Đặc tả tái lập sáu thí nghiệm của ChainAlign

**Nhánh hiện tại** `reproduce-paper`

**Ngày tạo** 2026-12-21

**Trạng thái** Sẵn sàng lập kế hoạch

**Đầu vào yêu cầu** Cài đặt, kiểm tra và nghiệm thu các thành phần cần thiết trước khi tái lập sáu thí nghiệm trong bài ChainAlign.

## Kịch bản sử dụng và kiểm thử

Người tái lập hoàn thành và kiểm chứng các thành phần, chạy thử tích hợp và lưu bằng chứng nghiệm thu. Sau khi đạt mốc nghiệm thu, người tái lập chạy EXP-01 đến EXP-06 để tạo bảng hoặc hình đối chiếu với bài báo. Các số ở mục **Mốc bài báo** là kết quả tác giả công bố.

### Phạm vi tái lập thuật toán

Triển khai trong `src/paper_experiments/` các thuật toán cần thiết để thực hiện sáu thí nghiệm. Người thực hiện đọc bài báo và mã nguồn được công bố của từng hệ thống, ghi lại các bước, công thức, điều kiện biên và tham số trước khi cài đặt. Tái sử dụng pipeline ChainAlign hiện có khi đáp ứng giao thức thí nghiệm và đối chiếu với bài báo. Có thể dùng thư viện encoder đã công bố để tạo embedding.

| Thuật toán | Nội dung cần tái lập và xác nhận |
| --- | --- |
| ChainAlign | Seed tạo span đa độ phân giải và cạnh, Chain chọn chuỗi neo, Extend gióng phần còn lại. Có cấu hình ablation và multi-chain cho dữ liệu đảo thứ tự. |
| Bertalign | Hai lượt gióng hàng, gồm tìm neo và tìm đường trong vùng giới hạn bởi neo, cùng các kiểu ghép và quy tắc chấm điểm của phiên bản đối chiếu. |
| SentAlign | Tạo ứng viên, tính điểm và tìm đường gióng hàng theo phương pháp và cấu hình được công bố, gồm chia nhỏ tài liệu và xử lý câu không ghép khi áp dụng. |
| Vecalign | Xây biểu diễn đa độ phân giải và dóng hàng coarse-to-fine bằng dynamic programming. Hỗ trợ hai cấu hình encoder LaBSE và LASER theo điều kiện thí nghiệm. |
| DTW toàn lưới | Tìm đường tối ưu trên toàn lưới, tính cùng trọng số cạnh đã chọn, hỗ trợ bước ghép và bỏ câu. |

Mỗi bản tái lập cần chỉ ra nguồn đối chiếu, phần đã thực hiện, giá trị tham số, khác biệt và giới hạn đã biết. So kết quả trung gian và đầu ra cuối với mã nguồn gốc có phiên bản khóa trên dữ liệu nhỏ, bao gồm ca ghép nhiều câu và câu không ghép. Khi mã nguồn gốc không chạy được hoặc mô tả chưa đủ để xác định kết quả, lưu điều kiện chưa xác minh và bằng chứng đã kiểm tra. Chỉ ghi nhận một cấu hình đã tái lập khi các bước và kiểm chứng tương ứng hoàn thành.

### Mốc nghiệm thu trước thực nghiệm (P0)

Người thực hiện cần chứng minh đường chạy từ dữ liệu đến kết quả hoạt động trên đầu vào nhỏ trước khi dành tài nguyên cho ma trận benchmark. Tiếp tục từ các thành phần đã có và dùng các ca kiểm thử hiện có làm bằng chứng khi chúng khớp phiên bản đang nghiệm thu.

| Thành phần | Điều kiện đạt trước khi chạy benchmark |
| --- | --- |
| Nhập dữ liệu, gold và manifest | Đọc cả Text+Berg, MAC-Test và bảy cặp sách OPUS đã chọn. Kiểm tra đủ tài liệu, đúng hướng ngôn ngữ, 100% chỉ số gold hợp lệ, và tổng số câu, nhóm gold hai phía, nhóm null khớp bản dữ liệu đã khóa. Ghi chênh lệch so với Bảng 5. |
| Encoder và tham số | LaBSE và LASER đều chạy trên văn bản mẫu. Mỗi cấu hình ghi rõ phiên bản thuật toán, checkpoint hoặc checksum encoder, cách tạo span và giá trị thực dùng. Kiểm tra cấu hình sai bị từ chối và mỗi tham số thay đổi trong thí nghiệm tác động đúng bước. Xem [bảng tham số](parameters.md) để phân biệt giá trị xác nhận từ nguồn với lựa chọn của dự án. |
| Năm thuật toán gióng hàng | ChainAlign, Bertalign, SentAlign, Vecalign và DTW toàn lưới trả đầu ra hợp lệ và đạt các ca kiểm chứng ở SC-008. Bộ ca phải phủ single-chain, multi-chain, bốn mức ablation và cả hai encoder của Vecalign. Kiểm tra chỉ số trong phạm vi, thứ tự theo quy tắc từng thuật toán và không dùng lại câu khi giao thức cấm. |
| Bộ chấm và tổng hợp | Đối chiếu giá trị tính tay cho strict/lax precision, recall, F1, nhóm null, ghép nhiều câu và mẫu số 0. Kiểm tra phép gộp micro theo corpus và macro theo sách bằng đầu vào cho hai cách gộp ra kết quả khác nhau. |
| Chèn và đảo tài liệu | Kiểm tra đồng nhất ở mức chèn 0%, bảo toàn ID gold khi chèn cắt qua một nhóm, và hai khối đảo thứ tự. Đối chiếu ánh xạ chỉ số ở cả hai phía và kiểm tra mọi câu xuất hiện đúng theo quy tắc biến đổi. |
| Điều phối và đo runtime | Chạy được từng điều kiện từ cấu hình thực tế, ghi dự đoán, bảng điểm, thông tin môi trường và trạng thái lỗi. Kiểm tra trước rằng đồng hồ bắt đầu sau khi có embedding, thu 4 lượt khởi động và 5 lượt đo, và chỉ xuất trung vị khi đủ mẫu hợp lệ. |

1. **Kiểm tra từng thành phần.** Dùng ca có đáp án tính tay hoặc đầu ra từ bản tham chiếu đã khóa. Ghi đầu vào, kết quả kỳ vọng, kết quả thực tế và dung sai đã chốt trước đối với số thực. Kiểm tra cả ca thành công và ca lỗi dữ liệu hoặc cấu hình có thể tái tạo.
2. **Chạy thử tích hợp trên Colab CPU.** Chạy đầu cuối ít nhất một ca nhỏ cho mỗi EXP qua cùng lối chạy sẽ dùng cho benchmark. Bộ ca tích hợp phải đi qua cả năm thuật toán, LaBSE, LASER, biến đổi chèn, đảo thứ tự và bộ đo runtime. Dùng đầu vào nhỏ có gold cho các ca chấm điểm. Kiểm tra một lần chạy lại từ cùng cấu hình và manifest cho cùng dự đoán và điểm đối với ca xác định. Thời gian chạy được ghi theo từng lượt.
3. **Ghi trạng thái nghiệm thu.** Mỗi thành phần và ca tích hợp có trạng thái `đạt`, `không đạt` hoặc `chưa kiểm chứng`, cùng mã nguồn, phiên bản, cấu hình hiệu lực, dữ liệu, lệnh, log và đầu ra. Các khác biệt với bài báo về phiên bản dữ liệu hoặc tham số phải được ghi cạnh điều kiện bị ảnh hưởng. Nếu một kiểm tra bắt buộc không đạt hoặc thiếu bằng chứng, mốc vẫn mở. Sửa nguyên nhân và chạy lại các kiểm tra bị ảnh hưởng trước khi bắt đầu ma trận đầy đủ.

**Giới hạn của bằng chứng.** Kết quả chạy thử xác nhận độ đúng trên ca kiểm chứng và khả năng chạy đầu cuối. F1 và thời gian trên toàn benchmark được đánh giá riêng ở EXP-01 đến EXP-06. Khi dùng bản công khai khác số liệu bài báo, biên bản ghi bản dữ liệu thực dùng và giới hạn đối chiếu.

### EXP-01 · So sánh chất lượng gióng hàng (P1)

- **Câu hỏi** ChainAlign đạt chất lượng thế nào so với các hệ thống đã công bố trên cùng dữ liệu?
- **Đầu vào** Text+Berg, MAC và đúng bảy sách OPUS Books có cặp chuẩn đã qua rà soát. Giữ nguyên ranh giới câu và tài liệu của bộ chuẩn.
- **Điều kiện chạy** Năm cấu hình gồm ChainAlign, Bertalign, SentAlign và Vecalign với LaBSE, cùng Vecalign với LASER. Khóa cùng revision LaBSE cho các hệ thống dùng LaBSE và ghi cách mã hóa cụ thể của từng hệ thống. Các hệ thống nhận cùng câu nguồn, câu đích và gold trong mỗi tập.
- **Đầu ra** Strict/lax precision, recall và F1 theo tài liệu và theo corpus. Bảng chính có 5 hệ thống × 3 corpus × 2 loại F1. OPUS lấy trung bình đều F1 của bảy sách và xuất thêm bảng riêng từng sách. Nếu đối chiếu kết luận ý nghĩa thống kê, dùng bootstrap ghép cặp theo tài liệu với 10.000 mẫu và ghi seed cùng chênh lệch ước lượng.
- **Mốc bài báo** ChainAlign đạt strict/lax F1 lần lượt 0,941/0,992, 0,903/0,998 và 0,881/0,979 trên Text+Berg, MAC và OPUS. [Mục 4.2–4.3 và Bảng 1](https://aclanthology.org/2026.wmt-main.11.pdf#page=8) · [Bảng 7](https://aclanthology.org/2026.wmt-main.11.pdf#page=15)
- **Nghiệm thu độc lập** Khi năm cấu hình được chấm trên cùng manifest, đủ 30 ô F1 và 35 bản ghi sách × hệ thống có thể truy về dự đoán và gold. Xác minh thứ hạng bằng giá trị chưa làm tròn. Báo hòa ở độ chính xác công bố nếu hai số làm tròn bằng nhau.

### EXP-02 · Ablation tích lũy các thành phần Seed (P2)

- **Câu hỏi** Mở rộng kiểu ghép, bình phương cosine và hệ số độ dài đóng góp bao nhiêu vào strict F1?
- **Đầu vào** Text+Berg và MAC. Cùng dữ liệu, bộ embedding đã tính cho span dài từ 1 đến 4 câu, bộ lọc Seed, Chain và Extend trong cả bốn cấu hình. Extend luôn xét mọi kiểu ghép có tổng số câu không quá 5.

| Biến thể | Kiểu ghép ở Seed | Số mũ cosine | Hệ số tỷ lệ độ dài | Text+Berg | MAC |
| --- | --- | ---: | --- | ---: | ---: |
| A0 | 1:1, 2:1, 1:2 | 1 | Tắt | 0,915 | 0,807 |
| A1 | Tất cả kiểu với k + l ≤ 5 | 1 | Tắt | 0,930 | 0,874 |
| A2 | Như A1 | 2 | Tắt | 0,940 | 0,888 |
| A3 | Như A1 | 2 | Bật, số mũ 0,5 | 0,941 | 0,903 |

Hai cột cuối là mốc strict F1 của bài báo. [Mục 4.4, Bảng 2](https://aclanthology.org/2026.wmt-main.11.pdf#page=8)

- **Đầu ra** Tám điểm strict F1, chênh lệch giữa các hàng kế tiếp và số cạnh theo kiểu ghép để kiểm tra điều kiện Seed thực tế.
- **Nghiệm thu độc lập** Mỗi cặp hàng liền nhau chỉ đổi yếu tố đã chỉ định. Cấu hình A3 và lượt ChainAlign của EXP-01 trên cùng corpus phải cho cùng kết quả khi chạy cùng môi trường và đầu vào.

### EXP-03 · So sánh với DTW toàn lưới (P2)

- **Câu hỏi** Khi giữ cùng hàm chấm cạnh, lựa chọn đường đi toàn lưới cho chất lượng khác thế nào so với Seed → Chain → Extend?
- **Đầu vào** Cùng ba benchmark, gold, LaBSE đã khóa revision và các embedding span tương ứng.
- **Điều kiện chạy** So ChainAlign đầy đủ với DTW tối ưu đường đi từ (0,0) đến (N,M). Nhánh DTW xét các bước ghép k:l với k,l ≥ 1 và k + l ≤ 5 trên toàn lưới, cùng các bước bỏ câu ở một phía. Dùng cùng hàm trọng số ở phương trình 1 cho các bước ghép của DTW và các cạnh Seed tương ứng. Nhánh DTW toàn lưới không áp dụng ba bộ lọc Seed (band, ngưỡng cosine và top-K). Mặc định của dự án cho DTW là δ = −0,5 cho mỗi bước bỏ một câu. Khi điểm bằng nhau, ưu tiên bước ghép theo thứ tự (k,l) tăng dần rồi bỏ câu nguồn rồi bỏ câu đích. Nếu có cấu hình baseline gốc, dùng giá trị đã xác minh và ghi lại khác biệt. Lưu định nghĩa đường đi và điểm từng loại bước để đối chiếu với nguồn gốc.
- **Đầu ra** Strict F1 cho cả hai hệ trên mỗi corpus, hiệu ChainAlign trừ DTW và dự đoán cuối có thể chấm lại.
- **Mốc bài báo** DTW đạt 0,922 / 0,897 / 0,876, ChainAlign đạt 0,941 / 0,903 / 0,881 theo thứ tự Text+Berg / MAC / OPUS. [Bảng 2](https://aclanthology.org/2026.wmt-main.11.pdf#page=8) · [Mục 5](https://aclanthology.org/2026.wmt-main.11.pdf#page=9)
- **Nghiệm thu độc lập** Một ca nhỏ có thể liệt kê các đường đi phải cho cùng điểm tối ưu với DTW, có bước ghép và bước bỏ câu. Trên benchmark, đường đi kết thúc ở (N,M), điểm bước ghép khớp hàm trọng số chung và có đủ sáu điểm strict F1. Kết quả A10/A11 kiểm tra chuỗi trên tập cạnh Seed và được lưu với tên đối chứng thuật toán riêng.

### EXP-04 · Chèn nội dung vào một phía (P2)

- **Câu hỏi** Mức suy giảm strict F1 khi có thêm câu không tương ứng ở nguồn là bao nhiêu? Hệ số tỷ lệ độ dài ảnh hưởng thế nào?
- **Đầu vào** Sáu tài liệu Text+Berg để chấm. Lấy câu tiếng Đức của tài liệu 007 làm nguồn chèn và giữ tài liệu đó ngoài tập chấm. Giữ nguyên câu phía đích và quan hệ gold của các câu gốc.
- **Điều kiện chạy** Chèn vào vị trí 1/4 và 1/2 của từng nguồn. Tỷ lệ câu chèn tính trên số câu nguồn ban đầu, với các mức 0%, 10%, 20%, 30%, 40%, 50%, 60%. Chạy Vecalign LaBSE, SentAlign, Bertalign, ChainAlign đầy đủ và ChainAlign tắt hệ số độ dài. Hai biến thể ChainAlign đều tắt band và đặt δ = −0,1 ở mọi mức, kể cả 0%. Giữ skip và null mặc định cho các baseline.
- **Biến đổi gold** Lưu ID các câu đã chèn, vị trí chèn và ánh xạ chỉ số cũ → mới. Chỉ cập nhật vị trí của câu gốc. Câu chèn có gold rỗng ở đích. Nếu chèn cắt qua một nhóm gold nhiều câu, giữ nhóm theo ID câu và ghi cách chuẩn hóa để scorer không tự nhận câu chèn là gold.
- **Đầu ra** Bảng 2 vị trí × 7 tỷ lệ × 5 biến thể, đồ thị strict F1 và hiệu F1(60%) − F1(0%) cho từng vị trí. Lưu số câu thực chèn của từng tài liệu và tỷ lệ thực đạt.
- **Mốc bài báo** ChainAlign tại 60% đạt 0,920 ở giữa và 0,929 ở vị trí 1/4. Khi tắt hệ số độ dài, mức giữa giảm 0,008 từ mốc 0%. [Mục 4.5 và Bảng 3](https://aclanthology.org/2026.wmt-main.11.pdf#page=8) · [Bảng 8](https://aclanthology.org/2026.wmt-main.11.pdf#page=15)
- **Nghiệm thu độc lập** Tại 0%, hai vị trí cho cùng dữ liệu và strict F1 của từng hệ. Tại các mức còn lại, xác minh số câu thêm, bảo toàn ID gold của câu gốc và chấm đủ 70 ô kết quả. Ghi quy tắc làm tròn và danh sách ID câu chèn trước khi chạy.

### EXP-05 · Đảo thứ tự các khối tài liệu (P2)

- **Câu hỏi** Multi-chain phục hồi được bao nhiêu cặp chuẩn khi thứ tự tài liệu thay đổi ở đích?
- **Đầu vào** Nối cả bảy tài liệu Text+Berg. Nguồn theo thứ tự 001–007, đích theo thứ tự **003, 001, 005, 002, 007, 004, 006**. Sau khi nối vẫn có 991 câu nguồn, 1.011 câu đích. Cập nhật gold theo vị trí mới ở cả hai phía và giữ ID tài liệu gốc.
- **Điều kiện chạy** Chạy single-chain và multi-chain trên cùng đầu vào đảo khối. Dùng cùng encoder, band tắt và δ = −0,1 theo cấu hình văn bản không song song. Multi-chain dùng G = 3, tối đa h = 200 tiền nhiệm và tối thiểu 1 neo mỗi chuỗi. Hai lượt chia sẻ các tham số Seed và dữ liệu đầu vào. Mốc thứ ba chạy ChainAlign song song trên từng tài liệu gốc rồi tổng hợp theo giao thức Text+Berg.
- **Đầu ra** Ba điểm strict F1, số chuỗi, cặp theo ID tài liệu và số câu bị dùng lại. Có thể vẽ các cặp lên lưới nguồn–đích để thấy khối nào được phục hồi.
- **Mốc bài báo** 0,721 với single-chain, 0,927 với multi-chain và 0,941 khi chạy từng tài liệu. [Mục 4.6 và chú thích 9](https://aclanthology.org/2026.wmt-main.11.pdf#page=9)
- **Nghiệm thu độc lập** Hoán vị đúng thứ tự, bảo toàn tập ID gold và số câu. Các cặp trong từng chuỗi giữ thứ tự ở hai phía, cả kết quả không lặp câu, và bảng chứa ba điều kiện để so độ tăng strict F1.

### EXP-06 · Đo thời gian và khả năng mở rộng (P3)

- **Câu hỏi** Thời gian của phần gióng hàng thay đổi thế nào khi tăng kích thước tài liệu?
- **Đầu vào** Dùng các cặp tài liệu và quy tắc lấy mẫu của Hình 4 nếu xác định được. Khóa một manifest cho các mốc gần 200, 1.000, 5.000, 10.000 và 14.000 câu theo √(N × M), với N và M là số câu ở hai phía. Nếu không có manifest gốc, khai báo quy tắc chọn bản thay thế, ghi N và M thực tế và đánh dấu số liệu là phép đo thay thế.
- **Điều kiện chạy** So ChainAlign, Bertalign, Vecalign và SentAlign trên cùng đầu vào và tài nguyên CPU trong một phiên đo. Chuẩn bị embedding trước khi bấm giờ. Tính thời gian xử lý từ embedding đã có đến cặp gióng hàng, gồm tính tương đồng và tìm cặp. Đo thời gian thực của 5 lượt sau 4 lượt khởi động cho từng hệ thống và kích thước. Ghi CPU, vCPU, RAM, số luồng, giới hạn tài nguyên và phiên bản hệ thống.
- **Đầu ra** Mọi mẫu thời gian, trung vị, trạng thái từng lượt và đồ thị thời gian theo √(N × M) với trục thời gian logarit. Nếu hết bộ nhớ hoặc quá thời gian chờ đã khai báo, ghi trạng thái cùng mức kích thước. Chỉ báo trung vị khi đủ năm lượt hợp lệ.
- **Mốc bài báo** Tác giả đo trên AMD EPYC 7R13 với 8 vCPU và 16 GB RAM. SentAlign gặp giới hạn bộ nhớ ở đầu vào trên 5.000 câu. [Mục 4.7, Hình 4](https://aclanthology.org/2026.wmt-main.11.pdf#page=9)
- **Nghiệm thu độc lập** Mỗi tổ hợp hệ thống × kích thước có thời gian hoặc trạng thái lỗi có thể kiểm tra. Đối chiếu xu hướng và thứ hạng với Hình 4. So sánh trực tiếp số giây khi điều kiện phần cứng và đầu vào tương đương.

### Trường hợp biên

- Tập chuẩn có cặp 1:n, n:1, n:m hoặc một phía rỗng. Giữ nhóm câu chuẩn và áp dụng cùng quy tắc chấm cho mọi hệ thống.
- Dữ liệu thiếu tài liệu, số câu không khớp hoặc gold không truy về được câu. Dừng điều kiện bị ảnh hưởng và ghi lý do. Chạy trên bản thay thế phải ghi rõ nguồn và loại so sánh.
- Các dự đoán nhỏ có thể cùng khớp lax với một cặp gold lớn. Kiểm tra precision theo từng cặp dự đoán và recall theo từng cặp gold để mỗi cặp chuẩn chỉ được tính một lần trong recall.
- Hệ thống không trả cặp hoặc hết tài nguyên. Báo rõ mẫu số trống và áp dụng quy ước chấm đã khóa trước. Trường hợp hết tài nguyên ghi thành trạng thái riêng.

## Yêu cầu

### Yêu cầu chức năng

- **FR-001 · Dữ liệu và nguồn gốc.** Manifest phải ghi nguồn, phiên bản, giấy phép, ID và hướng ngôn ngữ, thứ tự tài liệu, hàm băm, tiền xử lý, số câu và số cặp chuẩn. Đối chiếu với bảng kích thước bên dưới trước khi chấm và ghi rõ chênh lệch gold Text+Berg giữa bản công khai và Bảng 5.
- **FR-002 · Bộ chấm chung.** Strict yêu cầu khớp tập ID câu ở cả hai phía. Lax yêu cầu giao nhau ở cả hai phía với cùng một cặp chuẩn. Loại gold một phía rỗng khỏi mẫu số recall. Áp dụng công thức, chính sách null, quy tắc mẫu số 0 và cách gộp trong mục Độ đo bên dưới. Đối chiếu scorer với phiên bản của tác giả nếu có.
- **FR-003 · Cấu hình độc lập.** Lưu mỗi cấu hình thành một file TOML trong thư mục cấu hình riêng. Ghi các giá trị mặc định và giá trị thực dùng, gồm encoder/revision, kiểu ghép, bộ lọc, hàm trọng số, skip, chế độ Chain và tham số riêng cho từng thí nghiệm. Khóa phiên bản các baseline và ghi cách ghép câu thành span, giới hạn token và chính sách cắt. Mỗi bảng phải truy ngược được tới đúng file cấu hình.
- **FR-004 · Ma trận chạy.** Thực hiện đủ các cặp corpus/hệ thống trong EXP-01, bốn bậc ablation trong EXP-02, hai chiến lược của EXP-03, mọi mức chèn trong EXP-04, ba điều kiện của EXP-05 và các mốc kích thước của EXP-06 như mô tả ở trên.
- **FR-005 · Bằng chứng tái lập.** Mỗi lượt chạy phải lưu mã thí nghiệm, revision mã, manifest, cấu hình hiệu lực, seed hoặc quy tắc cố định, thông tin môi trường, lệnh chạy, trạng thái và đầu ra thô. Báo cáo nêu độ lệch so với mốc, nguồn của mỗi giả định và các yếu tố không xác nhận được. Giữ số liệu quan sát kể cả khi khác bài.
- **FR-006 · Kết quả độc lập.** Mỗi thí nghiệm có bảng hoặc hình riêng, trạng thái của các điều kiện và liên kết đến bằng chứng. Không điều chỉnh cấu hình theo điểm test để ép kết quả trùng bài. Nếu dùng Colab CPU, ghi loại máy và giới hạn thực tế cho mỗi lượt.
- **FR-007 · Tái lập thuật toán.** Cài đặt và kiểm chứng năm thuật toán trong bảng phạm vi, kèm các biến thể encoder và cấu hình được yêu cầu. Mỗi thuật toán phải nhận cùng đơn vị câu, trả các cặp gióng hàng truy về được đầu vào, và có ca đối chiếu độc lập với kết quả tính tay hoặc bản gốc khóa phiên bản. Ghi kết quả đối chiếu và mọi khác biệt trước khi tính điểm benchmark.
- **FR-008 · Nghiệm thu trước thực nghiệm.** Chỉ bắt đầu ma trận chính thức EXP-01 đến EXP-06 sau khi toàn bộ kiểm tra bắt buộc của mốc P0 đạt trên bộ thành phần, dữ liệu và cấu hình đã khóa. Nếu thay đổi mã, cấu hình hoặc dữ liệu sau khi đạt, kiểm tra lại phần bị ảnh hưởng và cập nhật bằng chứng trước khi dùng phiên bản mới.

### Dữ liệu chuẩn cần đối chiếu

| Corpus | Cặp ngôn ngữ | Tài liệu | Câu nguồn / đích | Cặp gold có hai phía | Gold null |
| --- | --- | ---: | ---: | ---: | ---: |
| Text+Berg | Đức → Pháp | 7 | 991 / 1.011 | 916 | 58 |
| MAC | Trung → Anh | 24 chương từ 6 tiểu thuyết | 4.799 / 6.573 | 4.345 | 0 |
| OPUS Books | Đức → Anh và Anh → Tây Ban Nha | 7 | 14.467 / 17.242 | 13.765 | 0 |

Đối chiếu [dự án Text+Berg gốc](https://textberg.ch/), [tập Text+Berg được ChainAlign dẫn](https://github.com/bfsujason/bertalign/tree/main/text%2Bberg), [nguồn MAC](https://github.com/bfsujason/mac), [OPUS Books được ChainAlign dẫn](https://opus.nlpl.eu/legacy/Books.php) và [Bảng 5–7 của bài](https://aclanthology.org/2026.wmt-main.11.pdf#page=14). OPUS cần đúng bản gold đã rà soát cho Alice, Verwandlung và Prozess ở DE–EN, cùng Alice, Sense & Sensibility, Robinson Crusoe và Verwandlung ở EN–ES.

### Tệp nguồn, đơn vị chạy và chia tập

| Dữ liệu | Chọn tệp và đơn vị chạy | Vai trò |
| --- | --- | --- |
| Text+Berg | Ghép cùng ID `001`–`007` trong `text+berg/de/`, `text+berg/fr/` và `text+berg/gold/` của Bertalign. Tệp văn bản có một câu mỗi dòng. Tệp gold chứa hai danh sách chỉ số câu, bắt đầu từ 0 ở từng tài liệu. | EXP-01/02/03 chạy từng tài liệu. EXP-04 chấm `001`–`006`, dùng `007` làm nguồn chèn. EXP-05 dùng cả 7 tài liệu với hai thứ tự đã định. |
| MAC | Chọn 24 mục từ `test/meta_data.tsv` và gold đồng thuận từ `test/intertext/`. Dùng câu tiếng Trung ở nguồn, tiếng Anh ở đích, giữ thứ tự và đơn vị của từng mục trong metadata. | EXP-01/02/03 dùng MAC-Test. MAC-Dev là split phát triển riêng, chỉ dùng để kiểm tra chuyển đổi hoặc nếu có nghiên cứu chọn tham số đã công bố trước. |
| OPUS Books | Khóa đủ bảy mục theo cặp ngôn ngữ và tên sách. Mỗi mục cần có câu nguồn, câu đích và bản gold đã rà soát ở cấp câu tương ứng với Bảng 7. | EXP-01/03 chạy theo sách. Dữ liệu OPUS phổ thông có thể xác định đầu sách, còn nguồn và phiên bản của bản gold đánh giá cần xác minh trước khi báo kết quả tái lập. |
| Dữ liệu đo runtime | Khóa manifest đầu vào ở từng mốc. Lưu ID tài liệu theo thứ tự, khoảng câu hoặc quy tắc cắt, cặp ngôn ngữ, N, M và √(N × M). Mọi hệ thống nhận cùng câu ở mỗi mốc. | EXP-06 dùng manifest Hình 4 nếu lấy được. Nếu tự chọn đầu vào thì khóa manifest trước khi đo và ghi rõ nguồn thay thế trong đồ thị. |

Nguồn đối chiếu tệp và split. [Text+Berg trong Bertalign](https://github.com/bfsujason/bertalign/tree/main/text%2Bberg) · [metadata MAC-Test](https://github.com/bfsujason/mac/blob/main/test/meta_data.tsv) · [gold đồng thuận MAC-Test](https://github.com/bfsujason/mac/tree/main/test/intertext) · [Bảng 7, danh sách sách OPUS](https://aclanthology.org/2026.wmt-main.11.pdf#page=15)

Đã kiểm tra số dòng không rỗng trong tệp nguồn, đích và đếm riêng từng loại nhóm gold ở bản Text+Berg công khai. Manifest dùng cho lượt tái lập vẫn phải khóa commit và hàm băm file.

| ID | Câu Đức | Câu Pháp | Gold hai phía | Gold null |
| --- | ---: | ---: | ---: | ---: |
| 001 | 137 | 155 | 110 | 18 |
| 002 | 293 | 274 | 243 | 25 |
| 003 | 95 | 100 | 86 | 3 |
| 004 | 107 | 112 | 99 | 3 |
| 005 | 36 | 40 | 33 | 2 |
| 006 | 126 | 131 | 117 | 1 |
| 007 | 197 | 199 | 170 | 6 |
| Tổng bản công khai | 991 | 1.011 | 858 | 58 |

**Chênh lệch gold Text+Berg.** Tệp công khai của Bertalign có 916 nhóm tổng cộng, gồm 858 nhóm hai phía và 58 nhóm null. Bảng 5 của ChainAlign ghi 916 nhóm được chấm và 58 nhóm null. Hai nguồn khớp số câu ở cả hai phía. Cần xác minh tác giả dùng gold khác hay quy ước báo cáo khác trước khi coi hai bộ gold là tương đương. Có thể chạy các điều kiện Text+Berg của EXP-01 đến EXP-05 trên bản công khai. Ghi rõ phiên bản và dùng mẫu số thực từ gold đang chấm. Đánh dấu phép đối chiếu với F1 gốc là chưa xác minh về gold. [Gold công khai](https://github.com/bfsujason/bertalign/tree/main/text%2Bberg/gold) · [Thống kê bài báo](https://aclanthology.org/2026.wmt-main.11.pdf#page=14)

**Quy tắc nhập dữ liệu.** Giữ ID theo tài liệu, phía ngôn ngữ và chỉ số câu gốc. Kiểm tra phạm vi chỉ số của mọi cặp gold, số câu và số nhóm gold trước khi chạy. Giữ các nhóm nhiều câu, kể cả gold dài hơn chiều rộng tối đa mà hệ thống hỗ trợ. Khi đổi chỉ số để chèn hoặc nối tài liệu, lưu ánh xạ hai chiều. Mọi phương pháp dùng chung bản văn bản đã chuẩn hóa. Các tập đánh giá không tham gia chọn tham số.

**Quy tắc chèn của dự án.** Với N câu nguồn ban đầu, chèn `floor(f × N)` câu sau đúng `floor(q × N)` câu đầu. Lấy một tiền tố của cùng tài liệu 007 cho mọi mức, đồng nghĩa mức chèn thấp dùng lại đoạn đầu của mức cao. Gán ID riêng cho câu chèn tại từng tài liệu, tạo gold null 1:0 và giữ ID mọi câu cũ. Trong EXP-04 với bản Text+Berg công khai, ở 0% có 794 câu nguồn, 812 câu đích, 688 nhóm gold hai phía và 52 nhóm gold null. Mỗi mức chèn giữ nguyên 688 nhóm gold hai phía. Mức 60% của tài liệu 002 cần 175 câu, nằm trong 197 câu nguồn của tài liệu 007. Công thức làm tròn và cách chọn tiền tố là quy ước dự án vì bài báo mô tả tỷ lệ, vị trí và tài liệu cho nhưng chưa xác nhận danh sách câu chèn. [Mục 4.5](https://aclanthology.org/2026.wmt-main.11.pdf#page=8)

### Độ đo và cách tổng hợp

Gọi một cặp là hai tập ID câu `(S,T)`. Chuẩn hóa thứ tự ID trong mỗi phía, gộp bản ghi trùng và loại cặp rỗng cả hai phía. So khớp trong cùng đơn vị chấm. Với EXP-04/05, ID sau biến đổi phải truy về đúng tài liệu và câu gốc.

| Độ đo | Cách tính |
| --- | --- |
| Strict match | S của dự đoán bằng S của gold và T của dự đoán bằng T của gold. |
| Lax match | S và T đều có giao khác rỗng với hai phía của **cùng một cặp gold**. Cặp strict cũng được tính là khớp lax, kể cả một cặp null khớp chính xác khi tính precision. |
| Precision (P) | Số cặp dự đoán khớp ít nhất một cặp gold chia cho số cặp dự đoán hợp lệ. Cặp null được hệ thống xuất tường minh được tính theo quy tắc trên. Trạng thái câu chưa ghép chỉ được đổi thành dự đoán null nếu giao thức chuẩn hóa đã xác định trước cho mọi hệ thống. |
| Recall (R) | Số cặp gold **có hai phía** được ít nhất một cặp dự đoán hai phía tìm thấy chia cho tổng số gold có hai phía. Mỗi cặp gold chỉ tính một lần. |
| F1 | `2 × P × R / (P + R)`. Tính riêng cho strict và lax. Khi mẫu số bằng 0, trả 0 và lưu mẫu số để phân biệt ca mẫu số trống với kết quả có thể chấm. |

Ví dụ nếu gold có một cặp 2:2 và một cặp 1:1 khác, còn hệ thống chỉ trả hai cặp 1:1 nằm bên trong cặp 2:2, strict F1 bằng 0. Lax precision bằng 1, lax recall bằng 1/2 và lax F1 bằng 2/3. Áp dụng chính sách null và mẫu số 0 theo cách chấm công khai của Bertalign cho bản tái lập. Chỉ thay bằng giao thức của ChainAlign khi xác nhận được mã gốc và lưu chênh lệch. [Mục 4.2 của bài](https://aclanthology.org/2026.wmt-main.11.pdf#page=7) · [Bộ chấm công khai của Bertalign](https://github.com/bfsujason/bertalign/blob/main/bertalign/eval.py)

| Thí nghiệm | Độ đo chính | Đơn vị tổng hợp và đầu ra |
| --- | --- | --- |
| EXP-01 | Strict F1 và lax F1 | Lưu P/R/F1 theo đơn vị. Text+Berg và MAC mặc định cộng tử số và mẫu số riêng cho P, R qua tài liệu rồi tính F1 (micro). OPUS tính P/R/F1 từng sách, sau đó lấy trung bình đều của 7 giá trị F1 (macro). |
| EXP-02 | Strict F1 | Dùng cách gộp của EXP-01 cho Text+Berg và MAC. Báo hiệu giữa hai bậc liên tiếp và số cạnh từng kiểu ghép. |
| EXP-03 | Strict F1 | Áp dụng cùng bộ chấm và cách gộp benchmark của EXP-01. Báo chênh lệch ChainAlign trừ DTW toàn lưới. |
| EXP-04 | Strict F1 và mức suy giảm | Gộp trên sáu tài liệu cho mỗi vị trí × tỷ lệ × hệ thống. Báo F1(60%) − F1(0%) cùng vị trí và hệ thống. Điểm phần trăm bằng chênh lệch trên thang 0–1 nhân 100. |
| EXP-05 | Strict F1 | Chấm từng lượt đảo khối như một cặp tài liệu đã nối, có gold quy đổi tương ứng. Mốc chạy riêng từng tài liệu dùng cách gộp EXP-01. Báo mức tăng của multi-chain so với single-chain và số câu bị dùng lại. |
| EXP-06 | Giây theo thời gian thực | Mỗi điểm là trung vị 5 lượt sau 4 lượt khởi động, theo √(N × M). Bắt đầu khi embedding đã có và dừng khi đã xác định cặp gióng hàng, trước khi ghi báo cáo. Lưu 5 mẫu gốc, lần lỗi và giới hạn thời gian/bộ nhớ. |

Cách gộp micro cho Text+Berg và MAC dựa trên bộ chấm tham chiếu, cần đối chiếu nếu tìm được script ChainAlign. Giá trị F1 công bố theo thang 0–1 với ba chữ số thập phân, dùng giá trị đầy đủ để tính hiệu.

### Tham số và cấu hình

**Giá trị gốc của ChainAlign.** Những giá trị dưới đây lấy từ Bảng 4, phụ lục A và mục multi-chain. Cờ bật/tắt và quy tắc phá hòa được ghi riêng theo biến thể.

| Nhóm | Tham số | Giá trị dùng |
| --- | --- | --- |
| Encoder | Model | LaBSE cho ChainAlign. |
| Seed | Ngưỡng cosine | Bật mặc định, τ = 0,30. Giữ điểm bằng ngưỡng. |
| Seed | Band | Bật với dữ liệu song song, b = 0,15. Dùng vị trí chuẩn hóa theo số span mỗi phía, giữ ứng viên khi chênh lệch nhỏ hơn b. Tắt khi có chèn hoặc đảo khối. |
| Seed | Top-K | Bật, K = 10 trên mỗi hàng nguồn và từng kiểu ghép, sau lọc band/ngưỡng. |
| Seed/Extend | Giới hạn span | k,l ≥ 1 và k + l ≤ 5, cho 10 kiểu ghép. Encoder tạo span liên tiếp dài 1–4 câu mỗi phía. |
| Trọng số | Số mũ cosine và hệ số độ dài | α = 2, hệ số độ dài bật với β = 0,5. Khi tắt hệ số độ dài, nhân với 1. |
| Chain | Chế độ | Single-chain mặc định. Multi-chain ở EXP-05 dùng G = 3 câu ở mỗi phía, h = 200 cạnh tiền nhiệm và tối thiểu 1 neo mỗi chuỗi. Ba tham số multi-chain chỉ có hiệu lực khi chạy chế độ multi. |
| Extend | Chi phí skip | δ = −0,5 với band bật và δ = −0,1 với band tắt trong các điều kiện ChainAlign quy định. |

Công thức trọng số chung là `w = cosine^α × L`. Khi bật hệ số độ dài, `L = log₂(1 + min(cs, r×ct)/max(cs, r×ct))^β`. Trong mỗi cặp đầu vào, `r` là tổng số ký tự nguồn chia cho tổng số ký tự đích, còn `cs` và `ct` là tổng số ký tự của các câu trong từng span. EXP-04 tính lại `r` sau khi chèn. [Phương trình 1 và thuật toán Seed](https://aclanthology.org/2026.wmt-main.11.pdf#page=14) · [Bảng 4](https://aclanthology.org/2026.wmt-main.11.pdf#page=13) · [Mục 4.6](https://aclanthology.org/2026.wmt-main.11.pdf#page=9)

**Giá trị hiện có của dự án.** Ba cấu hình ChainAlign trong repo dùng `sentence-transformers/LaBSE` revision `836121a0533e5664b21c7aacc5d22951f2b8b25b`, CPU, batch 16, tối đa 256 token và cắt bên phải. Ghép câu trong span bằng một dấu cách. Khi top-K có điểm bằng nhau, ưu tiên chỉ số đích nhỏ hơn. Các giá trị này mô tả repo và phải được ghi vào cấu hình hiệu lực. [Cấu hình song song](../../../configs/chainalign/parallel.toml) · [Cấu hình chèn](../../../configs/chainalign/insertion.toml) · [Cấu hình đảo khối](../../../configs/chainalign/reordered.toml)

| Điều kiện | Cấu hình và biến thay đổi | Giá trị giữ cố định |
| --- | --- | --- |
| EXP-01 | ChainAlign dùng cấu hình song song. Baseline có 4 cấu hình encoder–hệ thống, trong đó Vecalign có hai file riêng cho LaBSE và LASER. | Cùng input, gold, bộ chấm và revision LaBSE ở các hệ dùng LaBSE. Giữ cách tạo span đúng từng baseline và ghi lại. |
| EXP-02 | 4 file A0–A3. A0 dùng đúng 3 kiểu Seed, raw cosine và tắt hệ số độ dài. A1 chỉ mở rộng kiểu, A2 chỉ đổi α = 2, A3 chỉ bật hệ số độ dài β = 0,5. | Cấu hình song song cho mọi hàng. Giới hạn chung k + l ≤ 5 giữ nguyên để Extend luôn xét đủ 10 kiểu. |
| EXP-03 | 2 cấu hình gồm ChainAlign đầy đủ và DTW toàn lưới. DTW dùng δ = −0,5 theo mặc định dự án và xét cùng 10 kiểu ghép. | Chung dữ liệu, LaBSE, cách tính cosine, α = 2, hệ số độ dài bật với β = 0,5 và bộ chấm. DTW không dùng tập ứng viên đã lọc của Seed. |
| EXP-04 | 5 biến thể hệ thống. ChainAlign dùng cấu hình chèn và thêm một biến thể tắt hệ số độ dài. Hai vị trí q = 0,25/0,5 và 7 mức f từ 0 đến 0,60 bước 0,10. | ChainAlign single-chain, band tắt, δ = −0,1, τ = 0,30 và K = 10 ở cả hai biến thể. Ba baseline dùng cấu hình LaBSE và giữ skip/null mặc định. |
| EXP-05 | 3 cấu hình. Single-chain đảo khối dùng cấu hình chèn. Multi-chain đảo khối dùng cấu hình đảo khối. Mốc tài liệu riêng dùng cấu hình song song. | Hai lượt đảo khối chung hoán vị, gold, encoder, Seed, band tắt và δ = −0,1. |
| EXP-06 | 4 cấu hình hệ thống, ChainAlign dùng cấu hình song song làm mặc định dự án nếu không lấy được cấu hình đo gốc. SentAlign giữ ngưỡng chia tài liệu mặc định theo bản được khóa. | Chung đầu vào và giới hạn tài nguyên. LaBSE theo thiết lập mặc định của dự án nếu không xác minh được cấu hình embedding của Hình 4. 4 lượt khởi động, 5 lượt đo hợp lệ và loại thời gian chạy encoder khỏi timer. |

**Khóa tham số baseline trước khi chạy.** Dùng các repo gốc của từng hệ thống. Ghi commit, checkpoint/revision encoder hoặc checksum cho LASER, cách tạo span, giới hạn kiểu ghép, tham số tìm kiếm, skip/null và ngưỡng chia tài liệu nếu có. Nếu bài báo chỉ nói “mặc định”, ghi số thực từ phiên bản đã khóa và đánh dấu quyết định tái lập. Mỗi biến thể lưu riêng thành TOML trong thư mục cấu hình. Các mức chèn, vị trí và kích thước dùng tham số thí nghiệm được lưu cùng mỗi lượt. [Bertalign](https://github.com/bfsujason/bertalign) · [SentAlign](https://github.com/steinst/SentAlign) · [Vecalign](https://github.com/thompsonb/vecalign)

### Key Entities

- **Đơn vị benchmark** Một tài liệu, chương hoặc sách với danh sách ID câu có thứ tự ở hai phía và tập cặp gold.
- **Điều kiện thí nghiệm** Mã EXP, corpus, biến thể, tham số cố định và yếu tố thay đổi. Nếu biến đổi dữ liệu, kèm ánh xạ ID và chỉ số.
- **Lượt chạy** Liên kết điều kiện, cấu hình hiệu lực và kết quả thô. Kết quả gồm cặp dự đoán, điểm đánh giá hoặc mẫu thời gian tùy thí nghiệm.
- **Biên bản nghiệm thu** Gắn phiên bản mã, cấu hình và dữ liệu với kết quả từng kiểm tra bắt buộc. Biên bản lưu các sai khác, trạng thái và bằng chứng để xác định có thể bắt đầu ma trận benchmark hay chưa.

## Tiêu chí thành công

### Kết quả đo được

| Mã | Điều kiện nghiệm thu |
| --- | --- |
| SC-001 | EXP-01 có đủ 30 ô F1 chính và 35 bản ghi sách × hệ thống. Điều kiện thiếu dữ liệu phải ghi rõ và được tính là chưa nghiệm thu. |
| SC-002 | EXP-02 có 8 điểm strict F1 và 6 chênh lệch giữa các hàng liền nhau, với một thay đổi đã định tại mỗi bước. |
| SC-003 | EXP-03 có 6 điểm strict F1, 3 chênh lệch và ca kiểm chứng đường DTW tính được đáp án. |
| SC-004 | EXP-04 có 70 ô strict F1 và bảng suy giảm từ 0% đến 60%. Ánh xạ gold kiểm tra được ở mọi mức chèn. |
| SC-005 | EXP-05 có 3 điểm strict F1. Hai lượt trên đầu vào đảo khối dùng cùng gold và kết quả không dùng lại câu. |
| SC-006 | EXP-06 có bản ghi cho mọi tổ hợp dự kiến, 4 lượt khởi động và 5 lượt đo hợp lệ cho mỗi điểm trung vị, cùng trạng thái các trường hợp vượt tài nguyên. |
| SC-007 | Mỗi kết quả công bố truy được tới dữ liệu, cấu hình và đầu ra thô. F1 trình bày ở ba chữ số thập phân như bài báo, giữ giá trị đầy đủ để tính chênh lệch. Ghi rõ số liệu khớp ở độ chính xác công bố, số liệu lệch và điều kiện thiếu. |
| SC-008 | Có bảng theo dõi cho 5 thuật toán, liên kết mã thực thi, nguồn đối chiếu, cấu hình, kết quả kiểm chứng từng bước và trạng thái khác biệt. Mỗi thuật toán có ít nhất một ca nhỏ kiểm chứng đầu ra và một ca ghép nhiều câu hoặc câu không ghép phù hợp với khả năng của thuật toán. |
| SC-009 | Trước lượt benchmark chính thức đầu tiên, biên bản có bằng chứng đạt cho 6 nhóm thành phần trong mốc P0 và ít nhất 6 ca tích hợp, mỗi EXP có một ca. Số kiểm tra bắt buộc không đạt hoặc chưa kiểm chứng bằng 0. |

## Giả định

- **Mặc định ChainAlign** LaBSE, τ = 0,3, top-K = 10 mỗi hàng mỗi kiểu ghép, k + l ≤ 5, số mũ cosine 2, hệ số độ dài với số mũ 0,5. Văn bản song song dùng band 0,15 và δ = −0,5. Cấu hình văn bản không song song tắt band và dùng δ = −0,1. Biến thể chỉ ghi đè giá trị được chỉ rõ. [Phụ lục A](https://aclanthology.org/2026.wmt-main.11.pdf#page=13)
- **Giá trị chưa khóa từ nguồn gốc** Cần xác minh revision và giá trị mặc định của các baseline, chênh lệch gold Text+Berg, bản gold OPUS, script chấm ChainAlign, cấu hình DTW toàn lưới, danh sách câu chèn và manifest Hình 4. Các mặc định của dự án đã ghi cụ thể ở các mục trên. Nếu một điều kiện thiếu dữ liệu thì ghi trạng thái chưa nghiệm thu. Mọi dữ liệu thay thế phải được công bố trước khi thử.
- **Nguồn lực hiện có** Mẫu Hán–phiên âm trong `data/test/` dùng cho smoke test. Ba benchmark và gold đúng phiên bản là điều kiện để tái lập điểm số bài báo. Mặc định nghiệm thu trên Colab CPU theo lựa chọn trước đó của dự án. EXP-06 ghi giới hạn so sánh khi phần cứng khác máy tác giả.
- **Phạm vi** Sáu thí nghiệm chính. Khảo sát lại ngưỡng Seed, phân tích lỗi tách/gộp ở phần thảo luận và benchmark Hán–Việt được xem là phần mở rộng.
