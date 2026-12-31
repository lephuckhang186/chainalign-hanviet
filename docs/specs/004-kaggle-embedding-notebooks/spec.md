# Feature Specification: Ba notebook tạo cache embedding trên Kaggle

**Feature Branch**: `reproduce-paper`  
**Created**: 2026-12-22  
**Status**: Draft  
**Input**: Đặc tả cấu trúc, chức năng và chế độ chạy của ba notebook tạo embedding cho Text+Berg, MAC-Test và OPUS Books.

## User Scenarios & Testing

### User Story 1 - Kiểm tra đầu vào và chạy thử từng corpus (Priority: P1)

Người tái lập mở notebook tương ứng, gắn dataset Kaggle riêng tư và kiểm tra được tài liệu, cấu hình encoder, thiết bị và cache có sẵn trước khi tính embedding.

**Why this priority** — Một lượt mẫu giúp phát hiện nhầm snapshot hoặc cấu hình trước khi dùng GPU cho cả corpus.

**Independent Test** — Mở từng notebook trong phiên mới, kiểm tra đầu vào, rồi tạo embedding cho đúng một tài liệu theo ID.

**Acceptance Scenarios**

1. **Given** dataset hợp lệ, **When** chạy chế độ kiểm tra, **Then** notebook in slug, phiên bản, số tài liệu, số câu và danh sách mục cache có thể dùng, với 0 lượt gọi encoder.
2. **Given** GPU và mô hình sẵn sàng, **When** chạy mẫu một ID, **Then** chỉ tài liệu đó được xử lý và báo cáo có đủ kiểu span cho profile đã chọn.
3. **Given** thiếu GPU, thiếu quyền đọc dataset hoặc checksum đầu vào sai, **When** chuẩn bị chạy, **Then** notebook báo lỗi cụ thể trước khi tạo cache mới.

### User Story 2 - Tính trước và chạy tiếp sau khi ngắt (Priority: P1)

Người tái lập chạy cả bộ hoặc một nhóm tài liệu, theo dõi tiến độ và tiếp tục từ các mục đã lưu sau khi phiên GPU kết thúc.

**Why this priority** — Cache theo tài liệu giảm chi phí tính lại, đặc biệt với chương MAC-Test và sách OPUS dài.

**Independent Test** — Lưu một tài liệu, ngắt giữa tài liệu kế tiếp, mở phiên mới và khôi phục đầu ra đã lưu.

**Acceptance Scenarios**

1. **Given** nguồn cache tương thích, **When** chạy tiếp, **Then** các mục hoàn chỉnh được xác minh và dùng lại, các mục còn thiếu được tính mới.
2. **Given** một mục bị ngắt giữa lúc ghi hoặc checksum sai, **When** chạy tiếp, **Then** mục đó được báo lỗi và tính lại từ nguồn hợp lệ. Các mục còn nguyên được giữ.
3. **Given** cache CPU và GPU khác profile, **When** chọn GPU, **Then** cache CPU vẫn được liệt kê và được lưu riêng. Tiến độ của profile GPU chỉ tính các mục tương thích.

### User Story 3 - Kiểm chứng và xuất cache dùng lại cho benchmark (Priority: P2)

Người tái lập có thể kiểm tra cache đã tải, thử đọc bằng đường chấm điểm và đưa các mục đã xác minh vào bản dataset riêng tư.

**Why this priority** — Cache chỉ có giá trị tái lập khi truy được nguồn, thông số và kết quả đối chứng.

**Independent Test** — Chuyển checkpoint sang phiên mới, kiểm tra toàn bộ tệp trên mẫu và so dự đoán, strict/lax F1 giữa chạy dùng cache và chạy trực tiếp.

**Acceptance Scenarios**

1. **Given** đầu ra hợp lệ, **When** xác minh, **Then** báo cáo nêu số mục hoàn chỉnh, thiếu và lỗi theo từng profile, kể cả các bộ chưa có vector.
2. **Given** cùng tài liệu và profile, **When** so đường dùng cache với đường tính trực tiếp, **Then** dự đoán và strict/lax F1 trùng. So sánh CPU–GPU có báo cáo riêng và ghi rõ sai khác nếu có.
3. **Given** các mục mới đã xác minh, **When** người dùng phát hành phiên bản cache, **Then** dataset riêng tư hiện tại được cập nhật theo đúng slug và giữ các mục hợp lệ đã phát hành.

### Edge Cases

- OPUS định danh tài liệu bằng cặp ngôn ngữ và tên sách. Hai bản Alice hoặc Kafka khác cặp ngôn ngữ phải có khóa riêng.
- Tài liệu ngắn hơn bốn câu chỉ có các span tồn tại. Kiểm tra số hàng vector theo từng phía và từng độ dài.
- Nếu notebook còn chạy nhưng chưa chuyển checkpoint sang nơi lưu bền vững, trạng thái phải phân biệt đã tính xong với đã lưu bền vững.
- Khi lỗi một tài liệu, báo ID, profile và bước lỗi. Lượt chạy tiếp chỉ cần xử lý mục thiếu hoặc lỗi.
- Nếu thiếu tài sản LASER, chỉ tính các profile được chọn và sẵn sàng. Báo LASER chưa hoàn tất và giữ cache LaBSE hợp lệ.

## Requirements

### Functional Requirements

- **FR-001** — Cung cấp ba notebook trong `notebooks/`, lần lượt là `cache_textberg.ipynb`, `cache_mac_test.ipynb` và `cache_opus_books.ipynb`. Mỗi notebook mặc định chọn một corpus và dùng chung hợp đồng cấu hình, chế độ chạy, cache và báo cáo.
- **FR-002** — Mỗi notebook có các phần theo thứ tự **cấu hình lượt chạy → kiểm tra môi trường và đầu vào → chọn tài liệu và profile → xác minh cache hiện có → thực thi chế độ → tổng kết và xuất checkpoint**. Mọi tham số thí nghiệm người dùng cần đổi được tập trung ở phần cấu hình.
- **FR-003** — Đọc dataset riêng tư `nvtd1796/chainalign-paper-benchmarks` từ phiên bản được ghi trong lượt chạy. Theo `manifest.toml` để giữ thứ tự, ID và hướng ngôn ngữ. Xác minh đường dẫn, checksum, số dòng và liên kết gold của phần được chọn trước khi chạy. Gold dùng cho đối chứng và truy xuất dữ liệu, còn encoder nhận văn bản nguồn và đích.
- **FR-004** — Hỗ trợ bốn chế độ dưới đây với mặc định **`inspect`**. Chọn một hoặc nhiều profile và giới hạn tài liệu bằng danh sách ID khi cần. Khi chọn toàn bộ corpus, xử lý theo thứ tự manifest.
- **FR-005** — Cấu hình hiệu lực phải ghi model, revision hoặc checksum tài sản, tokenizer, batch size, giới hạn token, phía cắt, dtype, thiết bị, phiên bản thư viện và độ dài span. Profile LaBSE mặc định dùng revision `836121a0533e5664b21c7aacc5d22951f2b8b25b`, batch 16, 256 token, cắt phải và đầu ra encoder float32. Ghi rõ dtype ma trận sau chuẩn hóa theo từng kiểu cache.
- **FR-006** — Mỗi tài liệu có các đầu ra theo bảng profile, với vector nguồn và đích tách riêng, nhóm theo độ dài và thứ tự điểm bắt đầu. Cache giữ nguyên tiền xử lý tương ứng của thuật toán chuẩn bị embedding trong repo.
- **FR-007** — Khóa cache phải phân biệt snapshot, corpus, ID, nội dung và thứ tự câu hai phía, profile encoder và cách dựng span. Xác minh đủ metadata, checksum, shape, dtype và giá trị hữu hạn trước khi đánh dấu cache hit. Cache CPU đã có được giữ theo profile gốc.
- **FR-008** — Ghi checkpoint sau mỗi mục và ghi tiến độ khi kết thúc mỗi tài liệu. Chỉ đánh dấu hoàn tất sau khi vector và metadata được xác minh. Cung cấp luồng xuất từng checkpoint sang nơi lưu bền vững và phục hồi trong phiên mới. Nếu lưu bền vững thất bại, báo các mục còn chờ và cho phép thử lại mà không tính lại vector còn đọc được.
- **FR-009** — Đầu ra tương thích với cây `<corpus>/embedding_cache/` đã duyệt. Mỗi corpus có manifest liệt kê mục, profile, tài liệu, đường dẫn, checksum, dung lượng, số vector và trạng thái. Báo cáo cuối ghi số tài liệu dự kiến, đã hoàn tất, một phần, chưa chạy hoặc lỗi, và số mục hit/tính mới. Lượt chạy thử và lượt chạy đầy đủ phải nhận diện được trong báo cáo.
- **FR-010** — Có bước đối chứng một tài liệu trên từng corpus với cache bật/tắt trong cùng profile, và một đối chứng CPU–GPU trên tài liệu chung trước khi dùng GPU để tạo cache đại trà. Ghi dự đoán, strict/lax F1 và cấu hình hai lượt. Nếu CPU–GPU lệch, giữ riêng hai profile và ghi mức chênh.
- **FR-011** — Cho phép chuẩn bị gói cập nhật cùng slug Kaggle riêng tư, hợp nhất cache hợp lệ theo mục và phiên bản. Việc phát hành là thao tác riêng có chủ đích. Notebook báo số mục đã xuất và nguồn checkpoint để chạy tiếp. Các chế độ kiểm tra và xác minh chỉ đọc dữ liệu.

#### Chế độ chạy

| Chế độ | Lựa chọn đầu vào | Kết quả |
| --- | --- | --- |
| `inspect` | Corpus, phiên bản dataset, profile dự kiến | Kiểm tra dữ liệu, môi trường, số mục hiện có và phần còn thiếu. Không gọi encoder. |
| `pilot` | Một ID tài liệu và profile | Tạo hoặc đọc cache đúng tài liệu, xuất gói mẫu và báo cáo đối chứng khi có lượt tham chiếu. |
| `resume` | Danh sách ID hoặc toàn bộ corpus, một hay nhiều profile | Dùng mục hợp lệ, tính phần thiếu hoặc lỗi, ghi checkpoint và tiến độ sau từng tài liệu. Đây cũng là chế độ chạy toàn bộ từ cache rỗng. |
| `verify` | Corpus, profile, cache đầu vào | Kiểm checksum, shape, số lượng, danh sách mục thiếu và khả năng đọc, với 0 lượt gọi encoder. |

#### Corpus và profile embedding

| Notebook | Corpus | Đơn vị và số lượng | Câu nguồn / đích |
| --- | --- | --- | --- |
| `cache_textberg.ipynb` | `textberg` | 7 tài liệu Đức → Pháp | 991 / 1.011 |
| `cache_mac_test.ipynb` | `mac_test` | 24 chương Trung → Anh | 4.799 / 6.573 |
| `cache_opus_books.ipynb` | `opus_books` | 7 cặp sách Đức → Anh và Anh → Tây Ban Nha | 14.473 / 17.248 |

| Kiểu cache | Phạm vi vector | Hệ sử dụng |
| --- | --- | --- |
| LaBSE generic | Span liên tiếp 1–4 câu ở cả hai phía, ghép nguyên văn với dấu cách | ChainAlign, Bertalign, Vecalign–LaBSE và DTW |
| LaBSE SentAlign | Span liên tiếp 1–4 câu, strip từng câu, dùng `BLANK_LINE` cho câu rỗng và cắt span ghép ở 10.000 ký tự trước khi encode | SentAlign |
| LASER | Span liên tiếp theo cấu hình Vecalign–LASER, mặc định 1–4, dùng checkpoint và tokenizer đã khóa | Vecalign–LASER |
| PAD | Một vector của chuỗi `PAD` cho mỗi profile encoder Vecalign tương thích | Vecalign–LaBSE và Vecalign–LASER |

#### Hợp đồng đầu ra

```text
<corpus>/embedding_cache/
├── manifest.json
├── labse/<profile-id>/
│   ├── pad.npy
│   └── <document-id>/
│       ├── <generic-entry>.npz + <generic-entry>.json
│       └── <sentalign-entry>.npz + <sentalign-entry>.json
└── laser/<profile-id>/
    ├── pad.npy
    └── <document-id>/<vecalign-entry>.npz + <vecalign-entry>.json
```

Tên tệp theo mục giữ được khóa cache của repo. OPUS giữ cặp ngôn ngữ trong đường dẫn tài liệu. Với (n) câu, span độ dài (k) có (\max(0,n-k+1)) hàng. Manifest cho phép profile hoặc mục còn thiếu và ghi rõ số tài liệu có đủ hai cache LaBSE.

### Key Entities

- **Snapshot benchmark** — Phiên bản dataset, manifest, thứ tự tài liệu, văn bản và gold.
- **Profile encoder** — Mô hình, tài sản, thiết bị, tiền xử lý, tham số và dtype dùng để sinh vector.
- **Mục cache** — Một tài liệu, một kiểu span và một profile, gồm mảng hai phía và metadata.
- **Checkpoint** — Tập các mục đã xác minh có thể phục hồi, kèm trạng thái lưu bền vững.
- **Báo cáo lượt chạy** — Cấu hình hiệu lực, lựa chọn tài liệu, cache hit, tính mới, lỗi và kết quả đối chứng.

## Success Criteria

### Measurable Outcomes

- **SC-001** — Cả ba notebook kiểm tra đúng các tổng 7/24/7 tài liệu và có thể chạy thử độc lập một ID, chỉ tạo cache cho ID đã chọn.
- **SC-002** — 100% mục cache được nghiệm thu có đủ hai phía, số hàng chính xác cho từng độ dài và checksum khớp. Khi chạy đủ corpus, LaBSE có 76 mục tài liệu cho hai kiểu trên 38 tài liệu, cộng vector PAD theo profile sử dụng.
- **SC-003** — Với một kịch bản ngắt giữa chừng rồi phục hồi ở phiên mới, 100% mục hoàn chỉnh đã lưu được đọc lại, chỉ mục chưa hoàn tất hoặc lỗi bị tính lại.
- **SC-004** — Ba ca đối chứng cùng profile, một ca mỗi corpus, cho cùng dự đoán và strict/lax F1 giữa hai đường chạy. Một ca CPU–GPU ghi kết quả và quyết định dùng profile riêng nếu có sai khác.
- **SC-005** — Chế độ kiểm tra và xác minh báo tổng số mục hit/thiếu/lỗi và thực hiện 0 lượt encode. Người dùng xác định được mục nào có thể khôi phục từ bản lưu bền vững.

## Assumptions

- Kaggle GPU là môi trường ưu tiên cho LaBSE. Nếu thiếu GPU, lượt tính yêu cầu GPU dừng sớm. Các chế độ chỉ đọc vẫn dùng được.
- Cache đã phát hành hiện có Text+Berg `001` đủ hai kiểu, MAC-Test `001` đủ hai kiểu và `002` chỉ có generic. OPUS chỉ có manifest cache. LASER và PAD chưa có trong bản đã kiểm tra.
- LASER là profile riêng, phụ thuộc checkpoint, tokenizer và môi trường tương thích đã khóa. LaBSE là phần chạy thử đầu tiên.
- Người chạy có quyền đọc dataset riêng tư và có nơi lưu checkpoint có thể đọc từ phiên mới. Việc ghi vào đĩa phiên chỉ được xem là lưu tạm.
- Phạm vi tính trước là văn bản gốc. Span mới do chèn câu hoặc đảo khối của EXP-04/05 được xử lý theo đầu vào biến đổi. Đo thời gian EXP-06 thực hiện theo spec 003 và nằm ngoài feature này.
- Snapshot OPUS đang dùng có số câu khác nhẹ so với paper. Báo cáo đối chứng phải chỉ rõ snapshot đang dùng. [Spec benchmark hiện hành](../003-reproduce-paper-experiments/spec.md)
