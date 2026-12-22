# Kế hoạch triển khai sáu thí nghiệm ChainAlign

**Nhánh** `reproduce-paper` · **Đặc tả** [spec.md](spec.md)

## Mục tiêu

Hoàn thành và kiểm tra các thành phần trước khi chạy sáu thí nghiệm. Mốc P0 dùng một đường chạy chung trên Colab CPU để kiểm chứng năm thuật toán, hai encoder và sáu kịch bản đầu cuối. Áp dụng FR-008, SC-008 và SC-009 để quyết định khi nào có thể bắt đầu benchmark.

## Bối cảnh kỹ thuật

- Python 3.12, NumPy và unittest. Tái sử dụng pipeline `src/aligners/chainalign/`. Lưu mã điều phối, baseline tái lập, bộ chấm và biến đổi dữ liệu trong `src/paper_experiments/`.
- Dùng Colab CPU. Khóa phụ thuộc cho môi trường chạy và các môi trường đối chiếu baseline. Ghi revision mã, phiên bản phụ thuộc, CPU, số luồng và giới hạn tài nguyên theo lượt chạy.
- Lưu mỗi cấu hình thành một file TOML trong `configs/experiments/`. Dùng `configs/experiments/p0/` cho các điều kiện chạy thử. Dữ liệu benchmark dùng `data/benchmarks/manifest.toml`. Ca nhỏ có gold lưu ở `tests/fixtures/paper_experiments/`.
- Kết quả P0 lưu ở `experiments/outputs/paper/acceptance/` và liên kết từ `reports/paper_experiment_acceptance.md`. Kết quả benchmark lưu theo EXP trong `experiments/outputs/paper/` và tổng hợp ở `reports/paper_experiments.md`.

## 1. Đường chạy P0 dùng chung cho sáu EXP

Triển khai một lệnh điều phối nhận file TOML, manifest và thư mục đầu ra. Runner kiểm tra cấu hình, nạp và biến đổi tài liệu, chuẩn bị embedding, gọi thuật toán, kiểm tra cặp dự đoán rồi chấm hoặc đo thời gian. Mỗi EXP dùng cùng bước xử lý một điều kiện khi chạy trên ca nhỏ và khi mở rộng ma trận. Khi quét corpus, tỷ lệ chèn hoặc kích thước runtime, lưu mỗi tổ hợp đã mở rộng thành một TOML riêng rồi gọi lại lệnh này. Xây dựng các cấu hình mẫu và lệnh Colab trước khi nghiệm thu. [Hợp đồng CLI](contracts/runner.md) · [Hướng dẫn Colab](quickstart.md)

| Kịch bản P0 | Điều kiện chạy và kiểm tra |
| --- | --- |
| EXP-01 | Chạy ChainAlign, Bertalign, SentAlign, Vecalign LaBSE và Vecalign LASER trên cùng ca có gold. Kiểm tra dự đoán và strict/lax P/R/F1. |
| EXP-02 | Chạy A0–A3 trên cùng ca. Kiểm tra mỗi bước chỉ đổi yếu tố đã định, số cạnh theo kiểu Seed và A3 khớp lượt ChainAlign của EXP-01 khi tham số thuật toán, dữ liệu và môi trường giống nhau. Kiểm tra Extend vẫn xét đủ 10 kiểu ghép. |
| EXP-03 | So ChainAlign với DTW toàn lưới trên ca có gold. Đối chiếu riêng đường DTW, trọng số, bước bỏ câu và điểm tối ưu trên ca tính được đáp án. |
| EXP-04 | Dùng ca nhỏ có nguồn hiến câu riêng. So chèn 0% ở hai vị trí và một mức khác 0% cắt qua nhóm gold nhiều câu. Kiểm tra ánh xạ, gold null và phép chấm. |
| EXP-05 | Đảo hai khối ở đích, chạy single-chain, multi-chain và mốc chạy từng tài liệu. Đối chiếu ánh xạ hai phía, thứ tự trong mỗi chuỗi và câu bị dùng lại. Kiểm tra hoán vị đủ bảy khối ở kiểm thử biến đổi. |
| EXP-06 | Chạy bốn hệ thống trên cùng cặp tài liệu nhỏ. Chuẩn bị embedding trước, ghi 4 lượt khởi động và 5 lượt đo mỗi hệ. Kiểm tra trung vị, trạng thái lỗi và mốc bắt đầu/kết thúc đồng hồ. |

Chạy thêm một ca cấu hình hoặc gold sai và ghi lỗi. Chạy lại một điều kiện xác định từ cùng cấu hình và manifest, so cặp chuẩn hóa và điểm. Kiểm tra toàn bộ danh mục 7 tài liệu Text+Berg, 24 chương MAC và 7 sách OPUS ở bước kiểm tra thành phần. Các ca đầu cuối nhỏ dùng gold có đáp án đã khóa. Mẫu Hán–phiên âm có thể tiếp tục dùng cho smoke test ChainAlign.

### Đối chiếu cấu hình P0 với benchmark

Trước khi chốt P0, ánh xạ từng cấu hình benchmark cơ sở tới một hoặc nhiều ca P0 hoặc ca thành phần đã đạt. Dùng cùng bộ đọc và áp mặc định của runner để lấy TOML hiệu lực ở hai phía. So theo trường và giá trị, gồm revision mã/thuật toán, encoder và tài nguyên tokenizer, cách tạo span, tham số gióng hàng, cách chuẩn hóa/chấm và giao thức đo. Không dùng tên file hay so văn bản TOML để kết luận hai cấu hình tương đương.

Ghi theo từng EXP các trường được phép đổi khi mở rộng ma trận, phạm vi giá trị và bằng chứng đã kiểm tra tác dụng. Ví dụ, tài liệu chọn từ manifest, vị trí/tỷ lệ chèn và kích thước runtime là các biến đã định. Kiểm tra manifest dữ liệu thực dùng theo T033. Thay `alignment_max_size` của Vecalign từ 4 thành 8 là thay tham số thuật toán và cần đối chứng lại phần liên quan. Biên bản lưu TOML hiệu lực, ID ca bằng chứng, trường khác, lý do và quyết định cho mỗi cấu hình. So lại mỗi TOML đã mở rộng trước khi chạy điều kiện tương ứng, kể cả các đầu vào runtime được chọn sau P0. Khi có thay đổi ngoài phạm vi đã nghiệm thu, giữ điều kiện ở trạng thái chờ đến khi kiểm tra lại và cập nhật biên bản. [Hợp đồng so cấu hình](contracts/runner.md#đọc-cấu-hình-hiệu-lực-trước-khi-chạy)

## 2. Baseline, encoder và ranh giới đo runtime

Tách phần tái lập Bertalign, SentAlign, Vecalign và phần đối chiếu ChainAlign thành các đầu việc riêng. Mỗi thuật toán nhận câu đã phân đoạn và trả dự đoán truy ngược được về ID câu gốc. Điều phối dùng chung giao diện chuẩn bị embedding và gióng từ embedding đã có. Khóa cấu hình theo [quyết định nghiên cứu](research.md) và ghi giá trị hiệu lực trong `baselines.md` khi triển khai.

- Dùng cùng revision LaBSE trong các cấu hình LaBSE và giữ cách tạo span, tiền xử lý, giới hạn token của từng thuật toán theo cấu hình đã khóa.
- Với Vecalign LASER, chọn checkpoint đa ngữ từ quy trình encoding tham chiếu đã khóa. Ghi nguồn, checksum checkpoint và tài nguyên tokenizer, quy tắc tách từ và thứ tự span theo từng phía. Chạy encoder thực trên Colab CPU, kiểm tra đầu ra span và truyền trực tiếp embedding cho Vecalign.
- Runtime dùng cùng tài liệu và tài nguyên CPU cho ChainAlign, Bertalign, SentAlign và Vecalign. Dùng đồng hồ đơn điệu từ lúc embedding đã sẵn sàng trong bộ nhớ tới khi có cặp gióng hàng, gồm tính tương đồng, chuẩn bị chỉ mục tìm kiếm, tính điểm và tìm đường. Ghi từng lượt, kể cả lỗi, quá thời gian và hết bộ nhớ. Chỉ ghi trung vị khi đủ năm lượt đo hợp lệ sau bốn lượt khởi động.
- Mỗi điều kiện EXP-06 chạy trong một tiến trình đo riêng dưới tiến trình điều phối. Tiến trình đo giữ embedding và chạy khởi động/đo theo thứ tự. Sau mỗi lượt, tiến trình điều phối lưu bản ghi đã nhận trước khi cho chạy lượt kế tiếp. Timeout chuẩn bị và timeout mỗi lượt được khai báo trước, cùng giới hạn và tài nguyên thực tế. Chi phí khởi động tiến trình, tải embedding, truyền kết quả và lưu bản ghi nằm ngoài đồng hồ gióng hàng.
- Khi tiến trình đo dừng, tiến trình điều phối giữ mẫu đã lưu, ghi giai đoạn gặp lỗi, mã thoát hoặc tín hiệu, rồi cho phép ma trận chạy điều kiện tiếp theo. Chỉ ghi `oom` khi có bằng chứng hết bộ nhớ. Ca mô phỏng tiến trình dừng sau hai mẫu phải giữ đúng hai mẫu, có bản ghi điều kiện lỗi và để trống trung vị. [Hợp đồng EXP-06](contracts/runner.md#điều-phối-lỗi-exp-06)

## 3. Tiêu chí đối chứng và quyết định đạt P0

| Thuật toán | Điểm kiểm tra trước nghiệm thu |
| --- | --- |
| ChainAlign | Cạnh Seed, chuỗi neo và dự đoán Extend. Phủ A0–A3, single-chain và multi-chain. Dùng đối chứng A10/A11 cho cùng tập cạnh ở bước Chain khi phù hợp. |
| Bertalign | Neo lượt đầu, vùng tìm kiếm lượt hai, đường ghép, ghép nhiều câu và bước bỏ câu. |
| SentAlign | Ứng viên, điểm thưởng, skip và kết quả tìm đường. Dùng ca kiểm thử riêng để kích hoạt chia tài liệu khi đoạn mẫu quá nhỏ so với ngưỡng mặc định. |
| Vecalign | Chi phí ghép/xóa, đường DP đầy đủ và đường coarse-to-fine. Dùng cấu hình kiểm thử riêng để kích hoạt coarse-to-fine trên ca nhỏ. Chạy dây chuyền encoder thực ở cả hai biến thể. |
| DTW toàn lưới | Liệt kê đường hợp lệ trên lưới nhỏ. So điểm ghép, bỏ câu, điểm tối ưu, quy tắc phá hòa và đích `(N,M)`. |

Ưu tiên lấy đầu ra trung gian và cuối từ bản tham chiếu khóa phiên bản trên cùng đầu vào hoặc embedding. Khi phần tham chiếu cụ thể thiếu hoặc không chạy được, FR-007 cho phép dùng ca tính tay độc lập để đạt kiểm tra chức năng. Trước khi chạy, ghi dữ liệu, công thức, bước trung gian, đáp án, quy tắc phá hòa nếu có, dung sai và các kiểm tra bắt buộc mà ca đó phủ. Ví dụ, ca liệt kê đường đi DTW có thể kiểm tra điểm ghép, skip, phá hòa và tối ưu. Ca chỉ xác nhận neo lượt một của Bertalign vẫn cần thêm bằng chứng cho lượt hai. Nếu đầu ra đã lệch với mã tham chiếu chạy được trên cùng dữ liệu và cấu hình, giữ sai khác để điều tra.

Biên bản ghi riêng ba kết quả theo từng thuật toán và biến thể.

| Kiểm tra | Trạng thái và bằng chứng |
| --- | --- |
| Độ đúng chức năng | `đạt`, `không đạt` hoặc `chưa kiểm chứng`. Chỉ đạt khi mọi bước và ca biên bắt buộc có đáp án độc lập và khớp kỳ vọng trong dung sai. |
| Đối chiếu mã tham chiếu | `khớp`, `khác` hoặc `chưa kiểm chứng`. Ghi revision, phạm vi đã đối chiếu, chênh lệch hoặc lý do không lấy được kết quả tham chiếu. |
| Xác minh cấu hình bài báo | `đã xác minh`, `khác đã biết` hoặc `chưa xác minh`. Ghi nguồn, tham số có bằng chứng và cấu hình dự án thực dùng. |

So chính xác chỉ số, tập cặp chuẩn hóa, số đếm và đường đi khi quy tắc đã khóa. Ghi dung sai số thực trước khi chạy cùng lý do áp dụng. Mỗi kiểm tra ghi kỳ vọng, kết quả thực tế, trạng thái và nguồn bằng chứng. Với bộ chấm, thêm ca có micro khác macro. Với dữ liệu, kiểm tra gold và truy ngược ID ở cả hai phía sau biến đổi. Ghi chênh lệch bản công khai với Bảng 5, nguồn bản gold dùng trong từng lượt và tình trạng xác minh gold OPUS cho phép đối chiếu bài báo.

Biên bản chỉ ghi P0 đạt khi sáu nhóm thành phần và ít nhất một kịch bản đầu cuối của mỗi EXP đều đạt trên Colab CPU theo SC-009, và cấu hình benchmark cơ sở có bằng chứng bao phủ. Hai trạng thái về mã tham chiếu và cấu hình bài báo mô tả mức đối chiếu có thể công bố. Khi thiếu đầu ra từ mã gốc, bằng chứng tính tay đủ phạm vi vẫn có thể hoàn tất kiểm tra chức năng. Kiểm tra chức năng bắt buộc còn thiếu bằng chứng hoặc còn sai khác chưa giải quyết giữ P0 mở cho phần bị ảnh hưởng. Benchmark chạy theo thứ tự EXP-01 làm mốc, sau đó EXP-02–EXP-06 với các cấu hình đã nghiệm thu. [Danh sách công việc](tasks.md)

## Kiểm tra nguyên tắc dự án

Constitution hiện là mẫu chưa điền. Thiết kế áp dụng AGENTS.md về nguồn và phiên bản dữ liệu, điều khoản sử dụng, split, kiểm thử, seed và khả năng truy vết kết quả. Giữ dữ liệu nguồn hạn chế, cache và đầu ra lớn ngoài Git. Khóa cấu hình và độ đo trước khi chấm tập test.

## Tài liệu thiết kế

- [Quyết định và lý do](research.md)
- [Mô hình dữ liệu](data-model.md)
- [Hợp đồng CLI](contracts/runner.md)
- [Cách nghiệm thu trên Colab](quickstart.md)
