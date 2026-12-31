---
description: "Checklist triển khai và nghiệm thu bản tái hiện ChainAlign"
---

# Tasks — Tái hiện thuật toán ChainAlign

**Đầu vào** [Đặc tả](spec.md), [kế hoạch](plan.md), [nghiên cứu](research.md), [mô hình dữ liệu](data-model.md), [hợp đồng CLI](contracts/alignment-cli.md), [Quickstart](quickstart.md).

**Cách đọc** `[P]` đánh dấu các việc có thể làm song song sau khi đủ điều kiện phụ thuộc. `[US1]`, `[US2]` và `[US3]` tương ứng ba kịch bản trong đặc tả. Các đường dẫn trong checklist tính từ gốc repo.

## Giai đoạn 1 — Thiết lập

- [X] T001 Khai báo NumPy cho lõi và extra `labse` cho Sentence Transformers với backend PyTorch trong `pyproject.toml`, tạo `uv.lock` và kiểm tra `uv sync --locked --no-install-project` trên Python 3.12.
- [X] T002 Tạo package `src/aligners/chainalign/__init__.py` và xác nhận cách chạy `PYTHONPATH=src` giữ được toàn bộ kiểm thử tiền xử lý trong `tests/test_data.py`.

## Giai đoạn 2 — Nền tảng dùng chung

- [X] T003 [P] Định nghĩa câu, span, kiểu ghép, cạnh, chuỗi neo, khoảng trống, cặp và kết quả trong `src/aligners/chainalign/models.py`. Giữ các ràng buộc “ID câu đã cung cấp duy nhất trong mỗi phía”, “`0 ≤ start < end ≤ số câu`”, “Hai độ dài là số nguyên dương và tổng nằm trong giới hạn cấu hình”, “Điểm hữu hạn”, và các quan hệ neo, khoảng trống, cặp theo `docs/specs/001-reproduce-chainalign/data-model.md`.
- [X] T004 [P] Viết ca hợp đồng cấu hình trong `tests/test_chainalign_config.py` cho ba tệp độc lập, trường `resolutions` tùy chọn, cờ tắt từng bộ lọc, SHA bất biến, khóa lạ, giá trị sai kiểu, số không hữu hạn và vi phạm biên theo FR-018.
- [X] T005 [P] Tạo `configs/chainalign/parallel.toml`, `configs/chainalign/insertion.toml` và `configs/chainalign/reordered.toml` theo FR-016–FR-017, mỗi tệp có đủ trường và dùng revision LaBSE trong `docs/specs/001-reproduce-chainalign/research.md`. Đặt dải 0.15 và `δ=-0.5` cho parallel, tắt dải và dùng `δ=-0.1` cho insertion, và dùng thêm multi-chain với `G=3`, `h=200`, tối thiểu một neo cho reordered.
- [X] T006 Đọc TOML bằng `tomllib` trong `src/aligners/chainalign/config.py`. Xác thực nhóm và các trường bắt buộc, mode `single` hoặc `multi`, miền FR-018, kiểu ghép dương trong giới hạn và thông báo tên cùng giá trị trường lỗi. Bỏ qua `resolutions` để Seed dùng mọi kiểu hợp lệ. Cho Extend luôn dùng tập kiểu ghép đầy đủ theo giới hạn chung.

## Giai đoạn 3 — US1. Dóng hàng bằng một chuỗi neo (P1, MVP)

**Đích nghiệm thu** Từ hai dãy câu, trả về cặp neo, cặp Extend và vị trí chưa ghép có thể truy về dữ liệu gốc. Kiểm thử từng giai đoạn bằng dữ liệu cố định, sau đó chạy LaBSE trực tiếp trên một mẫu Hán–Việt đã tách câu.

### Kiểm thử

- [X] T007 [P] [US1] Viết ca hợp đồng JSONL và CLI trong `tests/test_chainalign_cli.py` với encoder giả. Kiểm tra văn bản và thứ tự đầu vào, ID và provenance, dòng lỗi có số dòng, tệp rỗng hợp lệ, mã thoát, thư mục đầu ra mới và hai tệp kết quả theo hợp đồng.
- [X] T008 [P] [US1] Viết ca embedding và Seed trong `tests/test_chainalign_seeding.py` cho nối span bằng dấu cách, kho vector theo phía và độ dài, đủ 10 kiểu ghép, span vượt biên, dải theo độ phân giải, ngưỡng bao gồm biên, top-K theo hàng, hòa điểm và trọng số tính tay trong dung sai `1e-9`.
- [X] T009 [P] [US1] Viết DP đối chứng độc lập `O(E²)` trong `tests/test_chainalign_chaining.py`. So tổng điểm tối ưu trong dung sai `1e-9` và tính hợp lệ trên cùng cạnh, gồm ca kề nhau, chồng ở một phía, giao nhau, đồng điểm và tập rỗng.
- [X] T010 [P] [US1] Viết ca Extend trong `tests/test_chainalign_extension.py` cho khoảng đầu, giữa, cuối, khoảng một phía, kiểu ghép nhiều câu, skip, trường hợp không có neo và chuyển chỉ số DTW về tài liệu. Kiểm tra gap 1×1 có margin 0 và được ghép với chi phí skip âm.

### Triển khai

- [X] T011 [P] [US1] Dựng span và adapter encoder trong `src/encoders/sentence.py`. Giữ điều kiện “Vector có cùng số chiều, hữu hạn và khác vector không trước khi chuẩn hóa”. Nạp LaBSE theo revision, batch, thiết bị và giới hạn token đã chọn, giữ đường chạy bằng encoder giả mà không cần tải model.
- [X] T012 [P] [US1] Tái hiện Chain một chuỗi trong `src/aligners/chainalign/chaining.py` bằng thứ tự cạnh ổn định, heap theo đầu mút nguồn, nén đầu mút đích và truy vấn Fenwick bao gồm biên. Lưu cha và khôi phục chuỗi có tổng trọng số tối đa theo thứ tự nguồn. Xử lý tập cạnh rỗng và giữ độ phức tạp `O(E log E)`.
- [X] T013 [US1] Triển khai Seed trong `src/aligners/chainalign/seeding.py`. Tính lần lượt từng ma trận cosine, lọc dải rồi ngưỡng rồi top-K, xếp hòa theo vị trí đích và tính trọng số theo FR-004–FR-006. Kiểm tra cosine âm trước khi dùng số mũ không nguyên. Trả cạnh với hai span, cosine và trọng số.
- [X] T014 [US1] Triển khai Extend trong `src/aligners/chainalign/extension.py`. Dùng vector của T011 cho ma trận cục bộ theo kiểu ghép, chấm margin, truy vết bước ghép hoặc skip trong lưới và áp dụng thứ tự phá hòa của `research.md`. Giữ neo và chỉ trả cặp phù hợp với ranh giới gap.
- [X] T015 [US1] Nối embedding, Seed, Chain và Extend trong `src/aligners/chainalign/aligner.py`. Giữ điều kiện “Mỗi vị trí câu xuất hiện trong tối đa một cặp” và “Các vị trí đã ghép và chưa ghép tạo thành phân hoạch toàn bộ câu ở mỗi phía”. Để tất cả câu chưa ghép khi không có neo. Thu thời gian và số lượng theo từng bước.
- [X] T016 [US1] Đọc hai tệp câu JSONL và xuất `alignment.json` cùng `config.effective.toml` trong `src/chainalign_cli/io.py`. Thực thi “Giữ nguyên thứ tự và văn bản đầu vào. Từ chối câu chỉ có khoảng trắng. ID câu đã cung cấp duy nhất trong mỗi phía”. Lưu SHA-256 đầu vào, cấu hình hiệu lực, revision thực dùng, phiên bản thuật toán và môi trường theo hợp đồng.
- [X] T017 [US1] Kết nối CLI `--source`, `--target`, `--config`, `--output-dir` trong `src/chainalign_cli/__main__.py`. Dùng loader và pipeline chung, từ chối thư mục kết quả đã có, trả mã lỗi phù hợp và chỉ công bố kết quả hoàn chỉnh.
- [X] T018 [P] [US1] Chuẩn bị mẫu sáu câu Đại Việt Sử Ký Toàn Thư ở `data/test/dvsktt_source.jsonl` và `data/test/dvsktt_target.jsonl` từ nguyên văn Hán và phiên âm Quốc ngữ. Xác nhận ranh giới câu, giữ ID đoạn hoặc vị trí gốc và ghi nguồn, điều kiện sử dụng, section cùng cách tách câu trong `experiments/smoke/outputs/input-notes.md`.
- [X] T019 [US1] Chạy lần nghiệm thu đầu tiên với `configs/chainalign/parallel.toml` theo `docs/specs/001-reproduce-chainalign/quickstart.md`. Kiểm tra `experiments/smoke/outputs/parallel/alignment.json` có cặp truy được về câu gốc, nguồn gốc `anchor` hoặc `extend`, số câu chưa ghép và thời gian từng bước. Xác nhận SC-001–SC-003 và SC-006.

## Giai đoạn 4 — US2. Thay đổi cấu hình và chạy lại (P2)

**Đích nghiệm thu** Giữ nguyên đầu vào, đổi riêng top-K hoặc chi phí bỏ câu và quan sát kết quả dự kiến. Chạy lại với tệp TOML hiệu lực trong cùng môi trường để nhận cùng cặp và câu chưa ghép.

- [X] T020 [P] [US2] Viết ca nghiệm thu đổi riêng top-K từ 10 thành 1 và ablation ba kiểu ghép Seed trong `tests/test_chainalign_config_experiments.py`. Giữ vector và đầu vào cố định, chỉ thay giá trị tương ứng, kiểm tra tập cạnh và cấu hình hiệu lực. Xác nhận ablation Seed vẫn để Extend xét kiểu ghép đầy đủ.
- [X] T021 [P] [US2] Viết ca nghiệm thu đổi riêng `δ` trong `tests/test_chainalign_skip_experiment.py`. Dùng fixture gap 2×2 của Quickstart, so đường ghép ở `−0.5` và `−0.1` và xác nhận các cạnh Seed cùng neo giữ nguyên.
- [X] T022 [P] [US2] Viết ca chạy lại từ `config.effective.toml` trong `tests/test_chainalign_replay.py`. Dùng encoder giả cố định, đối chiếu `pairs`, `unaligned`, cấu hình hiệu lực và SHA-256 đầu vào giữa hai lần chạy, gồm cấu hình có bộ lọc bị tắt.
- [X] T023 [US2] Bổ sung hướng dẫn sao chép một tệp TOML để đổi một biến, chạy vào thư mục kết quả mới và xác minh báo cáo trong `README.md`; dùng `docs/specs/001-reproduce-chainalign/contracts/alignment-cli.md` làm chuẩn tên trường.
- [X] T024 [US2] Chạy lại mẫu Hán–Việt từ `experiments/smoke/outputs/parallel/config.effective.toml` vào `experiments/smoke/outputs/replay` theo Quickstart. Đối chiếu kết quả và xác nhận SC-005 cùng các ca T020–T022.

## Giai đoạn 5 — US3. Dóng các khối đảo thứ tự bằng multi-chain (P3)

**Đích nghiệm thu** Thu đủ hai khối đảo thứ tự trên tập cạnh biết trước. Giữ neo và loại cặp Extend tranh câu, với số vị trí dùng lại bằng 0.

- [X] T025 [P] [US3] Viết ca multi-chain trong `tests/test_chainalign_multichain.py` cho hai khối đảo thứ tự, biên `G` và `h`, số neo tối thiểu, kết quả hòa, và truy vết gặp vị trí đã được chuỗi khác nhận.
- [X] T026 [P] [US3] Viết ca thử tích hợp xung đột multi-chain trong `tests/test_chainalign_multichain_pipeline.py` bằng vector và cạnh cố định. Kiểm tra chỉ Extend trong gap nội bộ, bảo vệ neo của mọi chuỗi, loại cặp bổ sung tranh vị trí và giữ thứ tự xử lý ổn định.
- [X] T027 [US3] Thêm DP giới hạn `G` và `h` và multi-backtrack trong `src/aligners/chainalign/multichain.py`. Thăm mỗi điểm bắt đầu tối đa một lần, dừng trước cạnh đã chồng, chỉ giữ phần truy vết đủ số neo tối thiểu và ghi nhận vị trí đã nhận khi chấp nhận chuỗi.
- [X] T028 [US3] Đấu nối mode `multi` từ `configs/chainalign/reordered.toml` trong `src/aligners/chainalign/aligner.py` và `src/aligners/chainalign/extension.py`. Đặt trước toàn bộ vị trí neo, Extend gap của từng chuỗi theo thứ tự thu chuỗi và loại cặp trùng theo FR-015. Chạy hai ca T025–T026 để xác nhận SC-004.

## Giai đoạn 6 — Hoàn thiện và kiểm tra chung

- [X] T029 Bổ sung cách thiết lập Python 3.12, `uv sync --locked --no-install-project`, extra `labse` và lệnh chạy ba cấu hình trong `README.md`. Kiểm tra lệnh và tên tệp khớp `docs/specs/001-reproduce-chainalign/quickstart.md`.
- [X] T030 Chạy `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v`, gồm bộ hiện có tại `tests/test_data.py`. Ghi kết quả SC-001–SC-006, lệnh đã chạy, đường dẫn báo cáo LaBSE và quy ước sai khác với bài báo vào `experiments/smoke/outputs/validation.md`.

## Phụ thuộc và thứ tự thực hiện

| Nhóm | Phụ thuộc |
| --- | --- |
| Nền tảng | T001–T002 trước các tác vụ nền tảng. T006 dùng các ca T004 và tệp T005. |
| US1 | T007–T010 sau nền tảng. T013–T014 dùng kho vector của T011. T015 tích hợp T011–T014. T017 cần T015–T016. T019 cần T017–T018. |
| US2 | T020–T022 dùng cấu hình, các hàm giai đoạn và CLI của US1. T024 cần kết quả lần chạy đầu từ T019 và các ca T020–T022 đạt. |
| US3 | Dùng cạnh, Chain và Extend của US1 cùng tệp TOML từ nền tảng. T028 cần T027. US3 có thể nghiệm thu độc lập với mẫu LaBSE và ca replay của US2. |
| Hoàn thiện | T029–T030 sau khi các story hoàn tất. |

### Ví dụ thực hiện song song

- **US1** — Viết ca hợp đồng CLI (T007), ca Seed (T008), đối chứng Chain (T009) và ca Extend (T010) trên các tệp riêng. Sau đó có thể triển khai adapter encoder (T011) song song với Chain một chuỗi (T012).
- **US2** — Sau khi pipeline một chuỗi và CLI chạy được, thực hiện ca đổi top-K (T020), ca đổi chi phí bỏ câu (T021) và ca replay (T022) độc lập.
- **US3** — Sau khi có lõi của US1, viết ca thu nhiều chuỗi (T025) và ca xung đột khi Extend (T026) song song.

## Chiến lược triển khai

Hoàn thành nền tảng và US1 để có MVP chạy từ hai dãy câu đến kết quả dóng hàng. Kiểm chứng Seed, Chain và Extend bằng dữ liệu cố định trước khi chạy mẫu thật. Thêm nghiệm thu đổi cấu hình và chạy lại ở US2, rồi hoàn thành multi-chain ở US3. Kết thúc bằng toàn bộ bộ kiểm thử và biên bản đối chiếu SC-001–SC-006.
