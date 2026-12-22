# Công việc tái lập sáu thí nghiệm ChainAlign

**Đầu vào** [Spec](spec.md) · [Plan P0](plan.md) · [Quyết định phiên bản](research.md) · [Hợp đồng runner](contracts/runner.md) · [Hướng dẫn Colab](quickstart.md)

US1–US6 tương ứng EXP-01–EXP-06. `[P]` cho biết có thể làm song song với task khác sau khi đủ phụ thuộc. Các ô đã tick ghi nhận phần có sẵn. Dùng T033 để xác nhận bằng chứng trên phiên bản thực chạy. Mốc nghiệm thu trước đây T025–T027 tương ứng T033–T035 trong danh sách này.

## Giai đoạn 1 — Chuẩn bị

- [X] T001 Tạo snapshot ban đầu tại `data/benchmarks/manifest.toml` với nguồn, phiên bản hoặc hàm băm, danh sách tài liệu, hướng ngôn ngữ và thống kê bản công khai của Text+Berg, MAC-Test và OPUS.
- [X] T002 [P] Khóa revision và giá trị hiệu lực cho Bertalign, SentAlign `paper-2023`, Vecalign `alignment_max_size=4`, LaBSE và artifact LASER trong `docs/specs/003-reproduce-paper-experiments/baselines.md`. Lưu lệnh hoặc tệp khóa môi trường đối chiếu, nguồn/căn cứ mỗi tham số, cách tạo span, skip/null, tokenizer và checksum các tài nguyên LASER. Ghi nguồn giao thức chấm, skip DTW và mức xác minh với cấu hình bài báo.
- [X] T003 [P] Hoàn tất `data/benchmarks/manifest.toml` và kiểm tra trong `tests/test_experiment_datasets.py`. Đối chiếu điều khoản nguồn, tiền xử lý, checksum, thứ tự tài liệu, hướng ngôn ngữ, số câu, nhóm gold hai phía và gold null. Ghi chênh lệch Bảng 5 cho cả ba corpus và tình trạng xác minh gold OPUS tương ứng Bảng 7.

## Giai đoạn 2 — Nền tảng

- [X] T004 Đọc 7 tài liệu Text+Berg, 24 chương MAC-Test và 7 cặp sách OPUS tại `src/paper_experiments/datasets.py`. Chuẩn hóa hướng ngôn ngữ, giữ nhóm nhiều câu và đổi ID XML thành chỉ số nội bộ để gióng.
- [X] T005 Cài bộ đếm strict/lax và các hàm micro/macro tại `src/paper_experiments/scoring.py`, có ca split, gold null và mẫu số 0 tại `tests/test_experiment_scoring.py`.
- [X] T006 Giữ ID câu gốc cạnh chỉ số nội bộ cho cả hai phía tại `src/paper_experiments/datasets.py`. Mỗi ID câu gắn với tài liệu gốc và phía ngôn ngữ. Kiểm tra 100% chỉ số gold hợp lệ và truy từ vị trí về đúng ID nguồn, đích trong `tests/test_experiment_datasets.py`.
- [X] T007 [P] Bổ sung ca hai tài liệu có micro khác macro tại `tests/test_experiment_scoring.py`. Kiểm tra tử số, mẫu số và F1 tính tay, cùng P/R cho strict và lax.
- [X] T008 [P] Tạo `tests/fixtures/paper_experiments/manifest.toml` và các cặp câu nhỏ có gold độc lập, gồm ghép nhiều câu, câu bỏ qua, nguồn hiến câu riêng, hai khối đảo thứ tự và một đầu vào lỗi có thể tái hiện. Định danh tài liệu dùng chung cho các ca sẽ so A3, ChainAlign và DTW.
- [X] T009 Triển khai CLI `run` tại `src/paper_experiments/runner.py` theo `docs/specs/003-reproduce-paper-experiments/contracts/runner.md`. Đọc TOML/manifest, nạp đầu vào, điều phối chuẩn bị embedding và gióng hàng, xác thực dự đoán, chấm và ghi cấu hình hiệu lực, metadata, kết quả thô hoặc lỗi. Kiểm tra CLI, mã thoát và báo cáo khi cấu hình hoặc gold sai tại `tests/test_experiment_runner.py`.
  - Dùng chung bộ đọc và áp mặc định cho lượt chạy và bước đối chiếu trước benchmark. Xuất cấu hình hiệu lực và sai khác theo từng trường trước khi tải encoder. Kiểm tra hai TOML tương đương sau khi áp mặc định, thay đổi hợp lệ của biến quét và thay đổi `alignment_max_size` ngoài phạm vi P0.

## Giai đoạn 3 — EXP-01 / US1 — So sánh hệ thống (P1)

**Nghiệm thu độc lập P0** Năm cấu hình cho dự đoán và strict/lax P/R/F1 từ cùng đầu vào, với cả hai encoder thực. Nghiệm thu ma trận ở T036.

- [X] T010 [P] [US1] Chuẩn bị LaBSE tại `src/encoders/labse.py` bằng encoder đã có, dùng revision chung đã khóa. Tạo span theo thuật toán, giữ thứ tự và ánh xạ, kiểm tra thiết lập token, kích thước và số vector trong `tests/test_experiment_labse.py`.
- [X] T011 [P] [US1] Tạo đường LASER tại `src/encoders/laser.py`. Dùng đúng checkpoint và tokenizer từ T002, tạo danh sách span theo Vecalign và truyền embedding theo thứ tự cố định. Kiểm tra kích thước, số vector, thứ tự span trong `tests/test_experiment_laser.py`.
- [X] T012 [P] [US1] Tái lập Bertalign tại `src/aligners/bertalign/aligner.py` theo revision đã khóa, nhận câu đã phân đoạn và embedding tính sẵn. So neo lượt một, vùng tìm kiếm lượt hai, bước ghép nhiều câu và bỏ câu tại `tests/test_experiment_bertalign.py` với đáp án độc lập.
- [X] T013 [P] [US1] Tái lập SentAlign tại `src/aligners/sentalign/aligner.py` theo chế độ đã khóa và nhận embedding tính sẵn. Đối chứng ứng viên, điểm thưởng, skip, chia tài liệu và đường gióng tại `tests/test_experiment_sentalign.py`. Dùng ngưỡng của ca kiểm tra riêng để kích hoạt chia tài liệu trên đầu vào nhỏ.
- [X] T014 [P] [US1] Tái lập Vecalign tại `src/aligners/vecalign/aligner.py`, nhận embedding span từ LaBSE hoặc LASER. Đối chứng chi phí ghép/xóa và đường đi cho DP đầy đủ và coarse-to-fine tại `tests/test_experiment_vecalign.py`. Dùng ngưỡng kiểm thử riêng để kích hoạt coarse-to-fine trên ca nhỏ.
- [X] T015 [P] [US1] Đối chiếu Seed, Chain và Extend của ChainAlign. Tách điểm vào gióng từ embedding sẵn có trong `src/aligners/chainalign/aligner.py` và gọi lại từ CLI ChainAlign hiện có. Kiểm tra single-chain, multi-chain và nhóm ghép hoặc bỏ câu qua `tests/test_experiment_chainalign.py`, dùng ca A10/A11 cho bước Chain khi phù hợp.
- [X] T016 [US1] Kết nối ChainAlign, Bertalign, SentAlign và Vecalign trong `src/paper_experiments/systems.py`. Gắn đường LaBSE/LASER tương ứng, chuẩn hóa cách trả chỉ số và ghi chính sách dự đoán null theo spec. Kiểm tra đầu ra truy về được tài liệu và ID gốc.
- [X] T017 [US1] Lưu năm TOML benchmark tại `configs/experiments/exp01/` và năm ca tương ứng tại `configs/experiments/p0/exp01/`. Kết nối đường chạy một điều kiện EXP-01 qua `src/paper_experiments/runner.py` và xác nhận các ca dùng cùng gold, cùng revision LaBSE ở các cấu hình LaBSE.

## Giai đoạn 4 — EXP-02 / US2 — Ablation (P2)

**Nghiệm thu độc lập P0** A0–A3 chạy trên cùng dữ liệu, mỗi bước đổi đúng một yếu tố, A3 khớp mốc ChainAlign. Nghiệm thu ma trận ở T037.

- [X] T018 [US2] Tạo `configs/experiments/exp02/a0.toml` đến `a3.toml` cho các bước mở rộng kiểu Seed, bình phương cosine và bật hệ số độ dài.
- [X] T019 [US2] Tạo bốn ca tại `configs/experiments/p0/exp02/` và xuất số cạnh theo kiểu qua `src/paper_experiments/runner.py`. Kiểm tra cấu hình hiệu lực A0–A3, tác động ở Seed, Extend xét đủ 10 kiểu và dự đoán/điểm A3 khớp T017 khi dùng cùng dữ liệu.

## Giai đoạn 5 — EXP-03 / US3 — DTW toàn lưới (P2)

**Nghiệm thu độc lập P0** Cả hai nhánh được chấm trên cùng gold. Ca liệt kê đường đi có điểm tối ưu và điểm từng bước kiểm tra được. Nghiệm thu ma trận ở T038.

- [X] T020 [US3] Viết ca đường đi nhỏ có ghép và skip cùng kiểm tra điểm tính tay tại `tests/test_experiment_full_grid_dtw.py`.
- [X] T021 [US3] Triển khai DTW tại `src/aligners/full_grid_dtw/aligner.py` và cấu hình `configs/experiments/exp03/dtw.toml` với 10 kiểu ghép toàn lưới và bước bỏ câu.
- [X] T022 [US3] Kết nối DTW và ChainAlign theo lối chạy chung tại `src/paper_experiments/runner.py`. Tạo hai TOML tại `configs/experiments/p0/exp03/`. So đáp án liệt kê, xác nhận phá hòa và `(N,M)` trong `tests/test_experiment_full_grid_dtw.py`, rồi xuất đường đi, điểm từng bước và dự đoán chấm được.

## Giai đoạn 6 — EXP-04 / US4 — Chèn nội dung (P2)

**Nghiệm thu độc lập P0** 0% đồng nhất ở hai vị trí và chèn qua nhóm nhiều câu giữ đúng gold. Nghiệm thu ma trận ở T039.

- [X] T023 [US4] Thêm phép chèn theo quy ước floor và quy đổi vị trí gold ở `src/paper_experiments/transforms.py`. Có test chèn cắt qua gold nhiều câu và chèn 0% tại `tests/test_experiment_transforms.py`.
- [X] T024 [US4] Gắn ID riêng cho câu chèn và giữ ánh xạ hai chiều theo ID gốc ở cả hai phía tại `src/paper_experiments/transforms.py`. Mở rộng `tests/test_experiment_transforms.py` để đối chiếu ID gold và gold null khi một nhóm bị cắt.
- [X] T025 [US4] Đưa phép chèn vào lối chạy chung tại `src/paper_experiments/runner.py`. Lưu 5 TOML hệ thống tại `configs/experiments/exp04/` và các ca 0% ở hai vị trí, cùng một mức khác 0%, tại `configs/experiments/p0/exp04/`. Khóa nguồn hiến, vị trí, tỷ lệ, band và skip theo spec. Xuất số câu chèn và ánh xạ gold dùng để chấm.

## Giai đoạn 7 — EXP-05 / US5 — Đảo thứ tự (P2)

**Nghiệm thu độc lập P0** Hai khối đảo đúng, single-chain và multi-chain dùng cùng gold, kết quả đúng thứ tự trong mỗi chuỗi và không dùng lại câu. Nghiệm thu ma trận ở T040.

- [X] T026 [US5] Tạo phép nối khối và đổi chỉ số gold tại `src/paper_experiments/transforms.py`, có ca đổi thứ tự hai tài liệu tại `tests/test_experiment_transforms.py`.
- [X] T027 [US5] Giữ bảng ánh xạ hai chiều theo ID gốc và thứ tự khối ở hai phía tại `src/paper_experiments/transforms.py`. Kiểm tra hoán vị đầy đủ trong `tests/test_experiment_transforms.py`, với nguồn 001–007, đích 003,001,005,002,007,004,006 và tổng 991/1.011 câu trên bản benchmark đã khóa trong lần kiểm tra dữ liệu.
- [X] T028 [US5] Lưu ba TOML tại `configs/experiments/exp05/` cho single-chain đảo khối, multi-chain đảo khối và từng bài riêng. Hai lượt đảo dùng cùng Seed, band tắt và skip −0,1. Multi-chain dùng G=3, h=200, tối thiểu 1 neo.
- [X] T029 [US5] Đưa phép đảo khối vào lối chạy chung tại `src/paper_experiments/runner.py`. Lưu ba điều kiện nhỏ tại `configs/experiments/p0/exp05/`. Kiểm tra gold, thứ tự trong chuỗi, số chuỗi, ID theo tài liệu và câu bị dùng lại qua kết quả chạy.

## Giai đoạn 8 — EXP-06 / US6 — Runtime (P3)

**Nghiệm thu độc lập P0** Bốn hệ chạy trên một cặp tài liệu nhỏ, ghi đủ lượt và có kiểm chứng ranh giới đo. Nghiệm thu ma trận ở T042.

- [X] T030 [US6] Cài bộ đo tại `src/paper_experiments/runtime.py` gọi điểm vào từ embedding của bốn hệ. Bắt đầu đồng hồ khi embedding vào bộ nhớ và dừng khi tạo xong các cặp. Kiểm tra thứ tự, 4 lượt khởi động, 5 lượt đo, timeout, OOM và quy tắc trung vị trong `tests/test_experiment_runtime.py`.
  - Dùng một tiến trình đo cho mỗi điều kiện. Tiến trình điều phối lưu và xác nhận từng lượt trước khi cấp lượt kế tiếp, áp timeout chuẩn bị và timeout mỗi lượt, thu dọn tiến trình và luôn ghi trạng thái cuối. Ghi `oom` khi có bằng chứng, `worker_exit` khi chỉ có mã thoát hoặc tín hiệu.
  - Mô phỏng tiến trình dừng sau hai mẫu đã lưu. Kiểm tra giữ đúng hai mẫu, trung vị trống, trạng thái cuối và điều kiện kế tiếp vẫn chạy được. Kiểm tra riêng timeout chuẩn bị, timeout khi đo và phân loại OOM.
- [X] T031 [US6] Kết nối nhánh đo vào `src/paper_experiments/runner.py`. Tạo bốn TOML tại `configs/experiments/exp06/` và bốn ca một kích thước tại `configs/experiments/p0/exp06/`. Dùng chung đầu vào và giới hạn tài nguyên, ghi CPU, RAM, số luồng, thời gian và trạng thái từng lượt.
  - Khóa timeout chuẩn bị và timeout mỗi lượt trong TOML, ghi giới hạn bộ nhớ áp dụng và tài nguyên thực tế. Lưu mẫu và trạng thái cuối theo `docs/specs/003-reproduce-paper-experiments/contracts/runner.md`. Tại `src/paper_experiments/runner.py`, cung cấp vòng điều phối EXP-06 dùng chung cho T034 và T042, ghi lỗi khi một điều kiện trả mã khác 0 rồi chạy điều kiện kế tiếp.

## Giai đoạn 9 — Nghiệm thu P0 trên Colab CPU

- [X] T032 Xác nhận các lệnh dự kiến trong `docs/specs/003-reproduce-paper-experiments/quickstart.md` khớp CLI, cấu hình và môi trường đã khóa. Ghi lệnh chính xác cho ca lỗi đầu vào, ca lỗi EXP-06, lượt chạy lại và đối chiếu TOML hiệu lực. Ghi cách định danh đúng snapshot chạy trên Colab khi checkout có file chưa commit.
- [X] T033 Chạy kiểm tra sáu nhóm thành phần trong spec trên Colab CPU và ghi tại `reports/paper_experiment_acceptance.md`. Kiểm tra danh mục ba corpus, độ đúng của năm thuật toán, hiệu lực tham số, hai encoder thật, bộ chấm, biến đổi và bộ đo. Ghi đầu vào, kỳ vọng độc lập, kết quả thực tế, dung sai đã chốt và nguồn bằng chứng cho các ca SC-008. Dùng bản tham chiếu đã khóa hoặc đáp án tính tay phủ đúng các bước cần kiểm tra.
  - Ghi riêng độ đúng chức năng, mức khớp mã tham chiếu và mức xác minh cấu hình bài báo. Nếu dùng ca tính tay vì thiếu đầu ra tham chiếu, ghi trước công thức, kết quả từng bước, trường hợp biên, quy tắc phá hòa nếu có và dung sai. Mọi bước bắt buộc còn thiếu bằng chứng giữ trạng thái `chưa kiểm chứng`.
- [X] T034 Chạy sáu kịch bản đầu cuối theo `docs/specs/003-reproduce-paper-experiments/quickstart.md` trên Colab CPU. Lưu lệnh, log, kết quả thô và cấu hình hiệu lực ở `experiments/outputs/paper/acceptance/`. Chạy cả LaBSE và LASER thật, ca lỗi đầu vào, một lần chạy lại có cùng dự đoán và điểm, cùng bốn lượt khởi động và năm lượt đo cho mỗi hệ runtime. Chạy riêng ca lỗi EXP-06 và lưu bằng chứng giữ mẫu, ghi lỗi và tiếp tục điều kiện kế tiếp.
- [X] T035 Xác nhận SC-008, SC-009 và FR-008 tại `reports/paper_experiment_acceptance.md`. Chỉ đánh dấu P0 đạt khi mọi kiểm tra bắt buộc có bằng chứng đạt trên phiên bản Colab đã xác định. Ghi phiên bản dữ liệu, khác biệt hoặc giới hạn so với bài báo theo từng điều kiện. Kiểm tra lại phần bị ảnh hưởng khi đổi mã, cấu hình hoặc dữ liệu.
  - Ánh xạ từng cấu hình benchmark cơ sở tới các ca P0 hoặc ca thành phần đã đạt. Lưu TOML hiệu lực, ID ca, tham số giữ cố định, các trường được phép đổi và phạm vi giá trị theo EXP. Ghi sai khác ngoài phạm vi và chạy lại ca bị ảnh hưởng trước khi chấp nhận cấu hình.
  - Chốt chức năng và ca tích hợp dựa trên bằng chứng bắt buộc. Giữ trạng thái đối chiếu mã tham chiếu và cấu hình bài báo riêng theo T033, kể cả khi ca tính tay đã đủ cho chức năng.

## Giai đoạn 10 — Chạy ma trận benchmark sau P0

Khi một cấu hình hệ thống chạy qua nhiều corpus, mức chèn hoặc kích thước, lưu TOML của từng tổ hợp trong thư mục cấu hình của EXP. So giá trị hiệu lực của mỗi TOML đã mở rộng với bằng chứng và phạm vi đã ghi ở T035 trước khi gọi CLI T009. Điều kiện có sai khác ngoài phạm vi chờ kiểm tra lại và cập nhật biên bản.

- [ ] T036 [US1] Chạy năm cấu hình trên ba corpus qua runner đã nghiệm thu. Lưu 30 ô F1, 35 bản ghi sách × hệ thống và strict/lax P/R/F1 theo đơn vị tại `experiments/outputs/paper/exp01/summary.tsv`. Đối chiếu Bảng 1 và 7, ghi bản gold và dùng điểm chưa làm tròn để xếp hạng.
- [ ] T037 [US2] Chạy bốn cấu hình trên Text+Berg và MAC-Test. Lưu số cạnh theo kiểu ghép, 8 điểm strict F1 và 6 chênh lệch vào `experiments/outputs/paper/exp02/summary.tsv`. Xác nhận A3 khớp lượt ChainAlign của T036 trên cùng đầu vào và môi trường.
- [ ] T038 [US3] So DTW với lượt ChainAlign của T036 trên ba benchmark. Lưu 6 điểm strict F1, 3 chênh lệch và dự đoán tại `experiments/outputs/paper/exp03/`.
- [ ] T039 [US4] Chạy 2 vị trí × 7 tỷ lệ × 5 biến thể qua runner. Xuất 70 điểm strict F1, số câu chèn, mức suy giảm, bảng và đồ thị tại `experiments/outputs/paper/exp04/`. Kiểm tra ánh xạ gold ở mọi mức và tương đương ở 0%.
- [ ] T040 [US5] Chạy ba cấu hình trên Text+Berg đầy đủ. Lưu 3 điểm strict F1, số chuỗi, số câu dùng lại và nhóm theo ID tài liệu tại `experiments/outputs/paper/exp05/summary.tsv`.
- [X] T041 [US6] Khóa `configs/experiments/exp06/inputs.toml` với ID tài liệu, cặp ngôn ngữ, thứ tự, khoảng câu, N, M và √(N × M) cho các mốc 200/1.000/5.000/10.000/14.000. Nếu thiếu đầu vào Hình 4, ghi quy tắc chọn tài liệu và cắt xác định trước, kích thước thực đạt và trạng thái phép đo thay thế.
- [ ] T042 [US6] Dùng vòng điều phối T031 để chạy bốn hệ trên các đầu vào T041 trong cùng phiên Colab CPU. Lưu mẫu đã thu và trạng thái cuối của từng điều kiện. Xuất trung vị khi đủ mẫu hợp lệ, giữ dòng lỗi và trung vị trống khi thiếu mẫu tại `experiments/outputs/paper/exp06/timings.tsv`. Vẽ `experiments/outputs/paper/exp06/runtime.svg` với trục thời gian logarit.

## Giai đoạn 11 — Tổng hợp

- [ ] T043 Đối chiếu SC-001–SC-009 trong `reports/paper_experiments.md`, ghi khác biệt về dữ liệu, phương pháp và tài nguyên. Cập nhật lệnh tái chạy theo EXP trong `docs/specs/003-reproduce-paper-experiments/quickstart.md`. Kiểm tra một điều kiện có thể chạy lại từ cấu hình và manifest đã lưu.

## Thứ tự phụ thuộc

- T002 và T003 có thể tiến hành song song. T006 sau T003–T004. T007 có thể chạy cùng T006 hoặc T008.
- T009 dùng cấu trúc của T006–T008. Sau khi T002 khóa bản tham chiếu, T010–T015 có thể làm song song trên các module riêng. T016 cần T009–T015; T017 cần T016.
- T019 cần T017–T018. T022 cần T016, T020–T021. T025 cần T016 và T023–T024. T029 cần T016 và T026–T028. T030 cần T016; T031 cần T030. Làm tuần tự các phần sửa chung `runner.py` hoặc `transforms.py`.
- T032 cần đường chạy được bàn giao ở T017, T019, T022, T025, T029 và T031. Sau đó làm T033 → T034 → T035.
- T035 là điều kiện để chạy T036–T042. Sau T035, các cấu hình mở rộng vẫn cần qua đối chiếu theo T009 trước khi chạy. T037 và T038 cần kết quả ChainAlign của T036. T042 cần T041. T043 cần kết quả và trạng thái của cả sáu EXP.

## Mốc bàn giao

MVP là P0, kết thúc ở T035. Bàn giao sáu kịch bản nhỏ có bằng chứng trên Colab CPU và dùng chính runner đã nghiệm thu để mở rộng ma trận ở giai đoạn 10.
