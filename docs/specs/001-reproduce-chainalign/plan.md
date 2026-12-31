# Implementation Plan — Tái hiện thuật toán ChainAlign

**Nhánh Git** `reproduce-paper` · **Feature Spec Kit** `001-reproduce-chainalign` · **Ngày** 2026-12-10<br>
**Đặc tả** [spec.md](spec.md)

## Summary

Triển khai ChainAlign từ hai dãy câu đã tách đến kết quả dóng hàng có thể truy về dữ liệu gốc. Tái hiện pipeline một chuỗi theo Thuật toán 2–4, bổ sung cấu hình tái lập và biến thể multi-chain theo §4.6. Nghiệm thu bằng các ca điểm tính tay, đối chứng Chain trên cùng tập cạnh và một lần chạy LaBSE với mẫu Hán–Việt. [Bài báo ChainAlign](https://aclanthology.org/2026.wmt-main.11.pdf)

## Technical Context

| Hạng mục | Lựa chọn |
| --- | --- |
| Ngôn ngữ | Python 3.12 theo `.python-version` |
| Phụ thuộc | NumPy cho lõi, extra `labse` cho Sentence Transformers và backend PyTorch. Khóa phụ thuộc bằng `uv.lock` ở bước triển khai. |
| Lưu trữ | Hai tệp câu JSONL, cấu hình TOML trong `configs/chainalign/`, kết quả JSON tự chứa bản ghi lần chạy, và `config.effective.toml` để dùng lại. |
| Kiểm thử | `unittest` theo repo. Ca cố định dùng vector hoặc cạnh có sẵn. Lần chạy LaBSE được nghiệm thu riêng. |
| Nền tảng | Linux CPU làm mốc nghiệm thu. Lần đầu cần tải checkpoint hoặc dùng cache đã có. |
| Dạng dự án | Package `chainalign` theo cấu trúc `src/` và CLI `python -m chainalign_cli`. |
| Hiệu năng | Chain một chuỗi dùng `O(E log E)` với `E` cạnh sau Seed. Tính cosine theo từng kiểu ghép để giới hạn bộ nhớ. Báo thời gian riêng cho các bước và tổng pipeline khi chạy mẫu. |
| Phạm vi | Một cặp tài liệu mỗi lần chạy, ba cấu hình khởi đầu, tính lặp lại trong cùng môi trường. Đầu vào là câu, còn chuẩn bị mẫu Hán–Việt dùng dữ liệu đoạn từ pipeline hiện tại. |

## Constitution Check

Tệp `.specify/memory/constitution.md` hiện là template chưa phê chuẩn. Kế hoạch áp dụng các yêu cầu hiện hành của `AGENTS.md` và đặc tả.

| Kiểm tra | Trước nghiên cứu | Sau thiết kế |
| --- | --- | --- |
| Chia mã và kiểm thử theo giai đoạn | Có ranh giới theo pipeline | Có cấu trúc package và kiểm thử cho từng giai đoạn |
| Đối chứng sparse chaining | Yêu cầu giữ nguyên từ đặc tả | DP độc lập `O(E²)` trên tập cạnh cố định, đối chiếu điểm và tính hợp lệ |
| Tái lập thí nghiệm | Cần phiên bản, nguồn dữ liệu và quy tắc ổn định | Có hợp đồng cấu hình và báo cáo, checkpoint ghim revision, ca chạy lại và các quy ước ở research.md |
| Dữ liệu và phạm vi | Dữ liệu hạn chế và kết quả lớn ở ngoài Git | Mẫu thực dùng tệp cục bộ, giữ nguồn và provenance, smoke test độc lập với tập gold |
| Thiết lập và cách chạy | Có package và kiểm thử dữ liệu hiện tại | Cập nhật README, phụ thuộc và lockfile trong pha triển khai. Giữ tương thích cách chạy `src/data`. |

Cả hai lần đánh giá đều đạt.

## Project Structure

### Documentation

```text
docs/specs/001-reproduce-chainalign/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
└── contracts/
    └── alignment-cli.md
```

### Source Code

Cấu trúc đích sau triển khai. Ba tệp TOML sẽ được tạo trong giai đoạn 1.

```text
configs/chainalign/
├── parallel.toml
├── insertion.toml
└── reordered.toml
src/
├── data/                         # Nạp và làm sạch dữ liệu đoạn hiện có
└── chainalign/
    ├── __main__.py                # Giao diện CLI
    ├── config.py                  # Đọc và kiểm tra tệp cấu hình TOML
    ├── models.py                  # Câu, span, cạnh, kết quả
    ├── io.py                      # Dữ liệu câu, provenance và báo cáo
    ├── embedding.py               # Dựng span, lưu vector và adapter LaBSE
    ├── seeding.py                 # Cosine, lọc và trọng số
    ├── chaining.py                # Sparse Fenwick maximum-weight chain
    ├── multichain.py               # DP giới hạn và multi-backtrack
    ├── extension.py               # Khoảng trống, margin, DTW
    └── pipeline.py                # Ghép các bước
tests/
├── test_data.py                   # Bộ kiểm thử hiện có
└── test_chainalign_*.py           # Kiểm thử theo từng bước và đường chạy tích hợp
```

**Quyết định cấu trúc** — Dùng package độc lập theo giai đoạn của thuật toán, gọi trực tiếp các hàm nhận vector, cạnh và neo trong kiểm thử. `pipeline.py` và CLI dùng cùng các hàm đó. Chi tiết bản ghi nằm trong [mô hình dữ liệu](data-model.md) và [hợp đồng CLI](contracts/alignment-cli.md).

## Trình tự triển khai

| Giai đoạn | Công việc | Điều kiện nghiệm thu |
| --- | --- | --- |
| 1. Mô hình, cấu hình và embedding | Định nghĩa câu, span, kiểu ghép và cấu hình. Tạo `parallel.toml`, `insertion.toml` và `reordered.toml` trong `configs/chainalign/`. Tạo kho vector theo phía và độ dài. Nhận encoder qua một giao diện nhỏ để chạy fixture và LaBSE trên cùng pipeline. | FR-001–FR-003, FR-016–FR-018. Kiểm tra biên span, đúng thứ tự câu, miền cấu hình và 10 kiểu ghép. |
| 2. Seed và Chain | Tính cosine, lọc, chấm trọng số và chọn neo bằng cây Fenwick. Dựng đối chứng DP đầy đủ trong bộ kiểm thử. | FR-004–FR-009, SC-001–SC-002. Điểm tính tay và tổng điểm chuỗi khớp số đối chứng. |
| 3. Extend và đường chạy một chuỗi | Dùng vector đã có, chấm margin và truy vết DTW. Tạo kết quả, báo cáo và cấu hình hiệu lực. | FR-010–FR-012, FR-019, SC-003, SC-005. Kiểm tra khoảng đầu, giữa, cuối, chi phí bỏ câu và replay. |
| 4. Multi-chain | Thêm DP giới hạn khoảng cách và số tiền nhiệm. Thu chuỗi rồi mở rộng gap theo chính sách chống trùng. | FR-013–FR-015, SC-004. Khôi phục hai khối đảo vị trí và giữ mọi câu thuộc tối đa một cặp. |
| 5. Nghiệm thu LaBSE | Chuẩn bị một mẫu DVSKTT từ hai biến thể đã tách câu, chạy cấu hình gần song song hai lần và đối chiếu báo cáo. | SC-005–SC-006. Giữ bằng chứng nguồn, thiết lập, thời gian, chỉ số gốc và kết quả replay. |

[Research](research.md) ghi quyết định đã chốt. [Quickstart](quickstart.md) ghi lệnh kiểm tra và kết quả cần quan sát.
