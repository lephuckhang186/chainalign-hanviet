# Tasks — Ba notebook tạo cache embedding trên Kaggle

**Đầu vào** — [Spec](spec.md), [plan](plan.md), [research](research.md), [data model](data-model.md), [hợp đồng](contracts/notebook-cache.md), [quickstart](quickstart.md).

**Quy ước** — `[P]` đánh dấu các task có thể chạy song song sau khi hoàn tất phụ thuộc đã ghi. Kết quả kiểm thử GPU ghi vào `reports/kaggle_embedding_notebooks.md`. Tệp embedding, log lớn và thông tin xác thực nằm ngoài Git.

## Phase 1 — Chuẩn bị

- [X] T001 Ghi cách notebook nạp snapshot mã theo revision và kiểm tra import từ checkout sạch trong `docs/specs/004-kaggle-embedding-notebooks/quickstart.md`. Không dựa vào CLI local bị bỏ qua hoặc thay PyTorch CUDA bằng bản CPU.
- [X] T002 [P] Tạo `configs/experiments/embedding-cache/textberg.toml` với slug riêng tư, corpus `textberg`, mode mặc định `inspect` và ID mẫu `001`.
- [X] T003 [P] Tạo `configs/experiments/embedding-cache/mac_test.toml` với slug riêng tư, corpus `mac_test`, mode mặc định `inspect` và ID mẫu `001`.
- [X] T004 [P] Tạo `configs/experiments/embedding-cache/opus_books.toml` với slug riêng tư, corpus `opus_books`, mode mặc định `inspect` và ID mẫu `de-en/Alice_in_wonderland`. Các TOML dùng schema ở hợp đồng và công khai profile, thứ tự lựa chọn ID, nơi đọc/ghi và đích checkpoint.

## Phase 2 — Nền tảng dùng chung

- [X] T005 [P] Viết ca kiểm file JSONL, checksum sai, ID trùng, tham chiếu gold ngoài tài liệu và tên sách trùng khác cặp ngôn ngữ trong `tests/test_kaggle_benchmark_snapshot.py`, dùng fixture tối thiểu.
- [X] T006 [P] Viết ca kiểm số hàng span `max(0,n-k+1)`, dtype, tệp thiếu hoặc hỏng, profile khác thiết bị và cache đặt trên thư mục chỉ đọc trong `tests/test_notebook_document_cache.py`.
- [X] T007 Mở rộng `src/paper_experiments/datasets.py` để đọc manifest Kaggle, giới hạn đường dẫn vào dataset, kiểm hash và số dòng, ánh xạ ID gold theo đúng phía và thứ tự câu, từ chối nhóm rỗng hai phía. Giữ riêng phiên bản phát hành, hash manifest phân phối và hash snapshot gốc.
- [X] T008 Bổ sung tra cứu thuần đọc và adapter nhập/xuất trong `src/encoders/document_cache.py` để nối cache Kaggle với bố cục runtime mà giữ khóa và byte NPZ. Xác minh đủ vector/metadata, checksum, shape, dtype, giá trị hữu hạn, hash văn bản hai phía và profile chính xác.
- [X] T009 Đọc và xác thực TOML trong `src/paper_experiments/notebook_cache.py`. Chấp nhận `inspect/pilot/resume/verify`, giới hạn pilot đúng một ID, khóa thứ tự theo manifest và ghi cấu hình hiệu lực gồm model, thiết bị, phiên bản thư viện và tài sản encoder. Kiểm GPU và lỗi dataset trước khi khởi tạo encoder.

## Phase 3 — US1 Kiểm tra và chạy thử từng bộ (P1)

**Mục tiêu** — Từng notebook mở độc lập, kiểm tra đúng corpus và chạy một tài liệu trên GPU.

**Kiểm thử độc lập** — Chạy inspect trên cả ba notebook và pilot một ID mỗi bộ. Inspect gọi encoder 0 lần. Pilot chỉ xử lý tài liệu được chọn.

- [X] T010 [US1] Thêm ca kiểm `inspect` với encoder giả và ca `pilot` giới hạn một ID trong `tests/test_kaggle_notebook_modes.py`. Kiểm thiếu GPU, tài liệu sai ID và cache CPU không được tính là hit của profile GPU.
- [X] T011 [US1] Thực hiện inspect và pilot LaBSE trong `src/paper_experiments/notebook_cache.py`, tái sử dụng `src/encoders/labse.py` và bộ dựng span SentAlign. In kế hoạch theo ID và profile. Giữ ma trận generic float64 và SentAlign float32 sau chuẩn hóa. Ghi từng mục và PAD LaBSE có checksum.
- [X] T012 [P] [US1] Tạo `notebooks/cache_textberg.ipynb` theo thứ tự cell trong FR-002, dùng TOML Text+Berg và hiển thị tiến độ 7 tài liệu.
- [X] T013 [P] [US1] Tạo `notebooks/cache_mac_test.ipynb` theo thứ tự cell trong FR-002, dùng TOML MAC-Test và hiển thị tiến độ 24 chương.
- [X] T014 [P] [US1] Tạo `notebooks/cache_opus_books.ipynb` theo thứ tự cell trong FR-002, dùng TOML OPUS, hiển thị 7 sách và giữ ID có cặp ngôn ngữ.
- [ ] T015 [US1] Chạy ba lượt inspect và ba lượt pilot Kaggle GPU. Đối chiếu tổng số câu, tài liệu, số vector từng độ dài, hai loại cache và PAD. Ghi đầu vào, revision, kết quả và lỗi môi trường nếu có trong `reports/kaggle_embedding_notebooks.md`.

## Phase 4 — US2 Tính trước và chạy tiếp sau ngắt (P1)

**Mục tiêu** — Chạy một tập ID hoặc toàn bộ corpus, xuất checkpoint sau từng tài liệu và chạy tiếp từ bản đã lưu.

**Kiểm thử độc lập** — Lưu một tài liệu, ngắt lúc đang ghi mục kế tiếp, khôi phục sang phiên mới và xác nhận chỉ tính phần thiếu hoặc lỗi.

- [X] T016 [US2] Thêm ca cache hoàn tất một phần, checksum sai, lỗi chuyển bản sao và phục hồi theo profile trong `tests/test_notebook_cache_resume.py`. Đếm số lời gọi encoder để chứng minh mục hoàn chỉnh được bỏ qua.
- [X] T017 [US2] Bổ sung commit vector/metadata và phục hồi mục ghi dở trong `src/encoders/document_cache.py`. Chỉ có một tiến trình ghi mỗi khóa. Xác minh bản ghi trước khi công bố vào chỉ mục và cách ly mục hỏng khỏi đường đọc hợp lệ.
- [X] T018 [US2] Triển khai `resume` từ cache rỗng hoặc cache một phần trong `src/paper_experiments/notebook_cache.py`. Lọc ID, giữ thứ tự, phân biệt hit và lỗi, tiếp tục tài liệu khác khi một mục lỗi, ghi tiến độ và số mục trước/sau mỗi tài liệu.
- [X] T019 [US2] Triển khai xuất checkpoint theo tài liệu và nhập lại trong `src/paper_experiments/notebook_cache.py`. Chỉ đánh dấu đã lưu bền vững khi đích đọc lại được và checksum khớp. Cho thử lại bản sao thiếu mà không encode lại mục còn hợp lệ.
- [ ] T020 [US2] Thử ngắt và mở phiên Kaggle mới, phục hồi ít nhất một tài liệu và chạy tiếp ít nhất một tài liệu thiếu. Ghi số cache hit, số lượt encode mới và đường dẫn checkpoint trong `reports/kaggle_embedding_notebooks.md`.

## Phase 5 — US3 Kiểm chứng và xuất bản cache (P2)

**Mục tiêu** — Kiểm được cache độc lập, dùng lại trong đường gióng và chuẩn bị gói cập nhật dataset riêng tư.

**Kiểm thử độc lập** — Nạp checkpoint đã xuất trong phiên mới, verify với 0 encode, đối chiếu gióng có cache với gióng trực tiếp và kiểm gói theo đúng slug.

- [ ] T021 [P] [US3] Viết ca đối chứng đường cache và đường chuẩn bị vector trực tiếp với `align_prepared`, gồm PAD sai profile và kho thiếu LASER, trong `tests/test_notebook_cache_parity.py`.
- [ ] T022 [US3] Triển khai `verify` thuần đọc và tổng hợp độ phủ, checksum, số hàng, lỗi theo mục/profile trong `src/paper_experiments/notebook_cache.py`. Ghi báo cáo JSON ngay cả khi OPUS chỉ có manifest.
- [ ] T023 [US3] Kết nối adapter đọc cache đã xác minh và đường benchmark có vector sẵn trong `src/paper_experiments/systems.py`. Giữ bộ chấm strict/lax và đường thời gian EXP-06 theo hợp đồng hiện hành.
- [X] T024 [US3] Tích hợp profile LASER với checkpoint/tokenizer đã khóa và PAD theo encoder, qua `src/encoders/laser.py` và `src/paper_experiments/notebook_cache.py`. Tách môi trường như spec 003 và ghi thiết bị thực tế. Báo thiếu tài sản theo profile.
- [ ] T025 [US3] Chạy verify, đối chứng dự đoán và strict/lax F1 giữa cache bật/tắt trên một tài liệu mỗi bộ, một ca CPU–GPU, và một pilot Vecalign–LASER có PAD. Lưu chênh lệch vector và kết quả trong `reports/kaggle_embedding_notebooks.md`.
- [ ] T026 [US3] Chuẩn bị bước hợp nhất mục đã xác minh vào `data/chainalign-paper-benchmarks/<corpus>/embedding_cache/` trong `src/paper_experiments/notebook_cache.py`. Giữ cache cũ hợp lệ và kiểm đúng slug `nvtd1796/chainalign-paper-benchmarks`. Kiểm gói local, cập nhật Kaggle khi người dùng chọn phát hành.

## Phase 6 — Hoàn thiện và mở rộng

- [X] T027 Cập nhật lệnh chạy và khôi phục trong `docs/specs/004-kaggle-embedding-notebooks/quickstart.md`, gồm thao tác gắn output notebook trước, đặt root đọc chỉ, và tiếp tục tại phiên Kaggle mới.
- [ ] T028 Sau các cổng pilot, resume và đối chứng, prewarm LaBSE cho 38 tài liệu. Đối chiếu 76 mục theo tài liệu, PAD tương ứng và checkpoint bền vững trong `reports/kaggle_embedding_notebooks.md`. Ghi riêng độ phủ LASER và lý do với mục chưa tính.
- [ ] T029 Chạy bộ kiểm thử liên quan và rà SC-001–SC-005. Lưu bằng chứng và mọi kết quả đang chờ trong `reports/kaggle_embedding_notebooks.md`.

## Phụ thuộc và thứ tự

- **Thiết lập và nền tảng → US1.** T002–T004 song song. T005–T006 song song, trước T007–T009.
- **US1 → US2 và US3.** US2 bổ sung vòng đời checkpoint. US3 có thể kiểm việc đọc/chấm trên một checkpoint pilot từ US1 mà không cần prewarm cả corpus.
- **US2 + US3 → chạy toàn bộ.** T028 chỉ bắt đầu sau T020 và T025. Thao tác phát hành Kaggle vẫn là thao tác riêng theo hợp đồng.

## Ví dụ chạy song song

- **US1** — Sau T011, có thể dựng ba notebook T012/T013/T014 trên ba file riêng.
- **US2** — T016 và T017 lần lượt xác nhận và triển khai trạng thái mục. T018 và T019 sửa chung module nên thực hiện tuần tự. Ca phục hồi dùng phiên riêng với checkpoint đọc chung.
- **US3** — T021 có thể viết sau US1 trong khi US2 triển khai resume. Các thay đổi tích hợp dùng chung adapter phải được kiểm tra lại trước T025.

## Chiến lược triển khai

1. **MVP** — Hoàn thành US1. Ba notebook có inspect và pilot LaBSE GPU theo cùng hợp đồng.
2. **Chạy tiếp** — Hoàn thành US2, xác minh đã đọc lại checkpoint ở phiên mới.
3. **Đối chứng và mở rộng** — Hoàn thành US3, xác định độ phủ LASER/PAD, rồi chạy đủ ba corpus và xuất danh mục cache.
