# Báo cáo xây dựng tập dữ liệu Gold gióng hàng câu Hán cổ – Tiếng Việt (ĐVSKTT)

## 1. Tổng quan & Thiết kế phân tầng (`dev` / `test`)

Tập dữ liệu Gold được xây dựng nhằm cung cấp bộ chuẩn đánh giá nội bộ đáng tin cậy cho bài toán gióng hàng câu song ngữ Hán cổ (`lzh`) – Tiếng Việt (`vi`) trên corpus *Đại Việt Sử Ký Toàn Thư* (ĐVSKTT, gồm **68 tài liệu độc nhất** trong `data/processed/`). Mọi con số dưới đây được trích xuất trực tiếp từ 8 tệp `data/gold/*_gold.json`, `data/gold/annotation_audit.json`, `data/manifest.json` và nhật ký kiểm toán trong `data/gold_work/`.

### Thiết kế chọn mẫu phân tầng 5/5 bộ và tách `dev` / `test`

Nhóm tuyển chọn **8 tài liệu** phủ trọn **5/5 bộ** của ĐVSKTT (bao gồm cả hai triều đại lớn *Kỷ nhà Lý* và *Kỷ nhà Trần* trong *Bản kỷ toàn thư*), trải dài từ văn bản ngắn (`42/39` câu) đến trung bình–dài (`222/221` câu), với độ phức tạp cấu trúc đa dạng (tỷ lệ `non-1:1` trải rộng từ `0,00%` tới `44,59%`):

- **Tập `dev` (2 tài liệu — `151` câu Hán / `149` câu Việt, `113` cặp `scored`):** dùng để tinh chỉnh siêu tham số, lựa chọn bộ mã hóa (encoder) và phân tích lỗi trong quá trình phát triển. Bao gồm 1 bài dễ (`dvsktt_100_tuc_bien_tu`, `0%` `non-1:1`) và 1 bài khó (`dvsktt_70_trang_tong_du_hoang_de`, `44,59%` `non-1:1`).
- **Tập `test` (6 tài liệu — `867` câu Hán / `959` câu Việt, `786` cặp `scored`):** khóa cứng (`random_seed = 42` trong `data/manifest.json["splits"]`), chỉ dùng cho đánh giá cuối giữa các mô hình/baseline; tuyệt đối không tinh chỉnh trên tập này.

| `doc_id` | Tiêu đề | Bộ / Kỷ | `split` | `N` (`lzh`) | `M` (`vi`) | `r` |
| :-- | :-- | :-- | :-: | --: | --: | --: |
| `dvsktt_100_tuc_bien_tu` | Tục biên tự | Quyển Thủ | `dev` | 42 | 39 | 0,2133 |
| `dvsktt_70_trang_tong_du_hoang_de` | Trang Tông Dụ Hoàng Đế | Bản kỷ tục biên | `dev` | 109 | 110 | 0,1950 |
| `dvsktt_1_ky_hong_bang_thi` | Kỷ Hồng Bàng thị | Ngoại kỷ toàn thư | `test` | 76 | 82 | 0,1908 |
| `dvsktt_14_ky_nha_ngo` | Kỷ Nhà Ngô | Ngoại kỷ toàn thư | `test` | 100 | 116 | 0,1898 |
| `dvsktt_31_thanh_tong_hoang_de` | Thánh Tông Hoàng Đế | Bản kỷ toàn thư / Kỷ nhà Lý | `test` | 103 | 109 | 0,1907 |
| `dvsktt_43_hien_tong_hoang_de` | Hiến Tông Hoàng Đế | Bản kỷ toàn thư / Kỷ nhà Trần | `test` | 178 | 215 | 0,1869 |
| `dvsktt_64_uy_muc_de` | Uy Mục Đế | Bản kỷ thực lục | `test` | 222 | 221 | 0,1969 |
| `dvsktt_86_gia_tong_my_hoang_de` | Gia Tông Mỹ Hoàng Đế | Bản kỷ tục biên | `test` | 188 | 216 | 0,1987 |
| **Tổng cộng (8 bài)** | **5/5 bộ ĐVSKTT** | **2 `dev` + 6 `test`** | — | **1.018** | **1.108** | **0,1934\*** |

*\*`0,1934` là `global_r` toàn corpus 68 tài liệu; `r` từng bài trích từ `data/manifest.json["documents"]`.*

### So sánh quy mô và độ khó với benchmark của bài báo ChainAlign

| Tập đánh giá | Số tài liệu | Câu nguồn (`N`) | Câu đích (`M`) | Cặp `scored` | Câu/cặp `null` | Tỷ lệ `non-1:1` |
| :-- | --: | --: | --: | --: | --: | --: |
| **ĐVSKTT Gold (nội bộ)** | **8** | **1.018** | **1.108** | **899** | **15 câu** (14 mục: 13 `1:0`, 1 `0:2`) | **19,58%** (`dev`: 29,20%; `test`: 18,19%) |
| ChainAlign — Text+Berg | 7 | 991 | 1.011 | 916 | 58 cặp | 21,0% |
| ChainAlign — MAC | — | — | — | — | — | 39,5% |

Quy mô tập Gold ĐVSKTT (**8 bài**, **1.018 / 1.108 câu**, **899 cặp `scored`**, **19,58% `non-1:1`**) tương đương trực tiếp với benchmark **Text+Berg** của bài báo gốc về cả số tài liệu, tổng số câu lẫn mức độ khó cấu trúc `non-1:1`; đồng thời có các bài độ khó tiệm cận **MAC** như `dvsktt_70_trang_tong_du_hoang_de` (`44,59%`) và `dvsktt_43_hien_tong_hoang_de` (`35,57%`).

### Lý do loại trừ các văn bản ngoại lệ khỏi tập Gold

Hai văn bản thuộc *Quyển Thủ* không phải văn xuôi sử biên niên bị loại có chủ đích khỏi khung chọn mẫu (xem thêm `reports/data_preprocessing.md`):
- `dvsktt_104_toan_thu_pham_le` (`N = 48, M = 12`): bản dịch Quốc ngữ trên trang nguồn gộp liền nhiều điều *Phàm lệ* không có dấu chấm câu (riêng `target[4]` dài `4.479` ký tự), không phản ánh bài toán tách/gióng câu chuẩn.
- `dvsktt_105_ky_nien_muc_luc` (`N = 121, M = 196`, `r = 0,1040` thấp nhất corpus): là bảng mục lục niên biểu kèm dày đặc chú thích năm dương lịch trong ngoặc vuông thay vì văn xuôi lịch sử.

## 2. Quy trình xây dựng Silver-to-Gold (LLM-assisted + Human-in-the-loop)

Để vừa đảm bảo tốc độ gán nhãn trên hơn 2.100 câu Hán–Việt, vừa giữ chặt tính đúng đắn toán học và độ trung thực ngữ nghĩa, nhóm triển khai pipeline 5 bước trong `src/gold_pipeline/`:

0. **Chuẩn bị dữ liệu cách ly & chia chunk (`prepare.py`):**
   - Tạo bản sao làm việc độc lập tại `data/gold_work/<doc_id>/input_with_pa.json` (tuyệt đối không sửa `data/raw/` hay `data/processed/`), ánh xạ thêm trường `phien_am` từ JSON thô dựa trên `prov_raw_locator` (`seg:i`).
   - Chiến lược chia chunk 2 tầng:
     - **Bài ngắn (`N <= 150` và `M <= 150`, `SHORT_DOC_MAX_SENTS = 150`):** giữ nguyên **1 chunk duy nhất** (`100`, `70`, `1`, `14`, `31` — 5 chunk).
     - **Bài dài (`N > 150` hoặc `M > 150`):** cắt cửa sổ trượt `LONG_CHUNK_SRC_SIZE = 55` câu nguồn, kèm vùng đệm đích `LONG_CHUNK_TGT_BUFFER = 20` câu. Khi xác thực xong một chunk không cuối, con trỏ `locked_cursor` chỉ khóa tới trước `TAIL_HOLDBACK_PAIRS = 3` cặp cuối để chừa 3 cặp đệm cho chunk kế tiếp tránh gãy ranh giới (`43`: 4 chunk, `64`: 5 chunk, `86`: 4 chunk — 13 chunk). Tổng cộng toàn tập chia thành **18 chunk**.
1. **Pha Draft (Agent gióng hàng):**
   - Agent gióng hàng tuần tự từng chunk đầu vào, bảo toàn tuyệt đối chỉ số `0-based` `sent_idx` của cả nguồn và đích, xuất `chunks/chunk_XXX_draft.json` với `confidence ∈ {high, medium, low}` cho từng cặp.
2. **Deterministic Validator (`validate.py`):**
   - **Hard Errors (chặn cứng, bắt buộc sửa lại nếu vi phạm):** kiểm tra schema JSON, khớp `doc_id`, không có cặp rỗng cả hai phía, `src_idx` và `tgt_idx` liên tiếp tăng dần trong từng cặp, không trùng lặp/vượt biên chunk, phủ **100% câu nguồn** của chunk và phủ **100% câu đích còn lại** tại chunk cuối.
   - **Soft Flags (gắn cờ kiểm toán):** đánh dấu mọi cặp có `confidence != high`, `mn` (`k + l >= 3`), `large_mn_gt5` (`k + l > 5`), `null:1_0`, `null:0_1`, `length_ratio_outlier` (tỷ lệ độ dài ký tự nằm ngoài `[0,45×r, 2,2×r]`), `order_inversion`, hoặc `crossing`. Các cặp dính cờ liền kề được gom thành `flag_groups` kèm ngữ cảnh `±2` cặp (`CONTEXT_WINDOW = 2`).
3. **Pha Critic độc lập (`critic_results.json`):**
   - Thực thi ở phiên làm việc tách biệt trên các `flag_groups` của từng bài. Với mỗi cụm, Critic bắt buộc tự sinh bản dịch sát từng vế (`literal_vi`) và danh sách neo đối chiếu (`key_anchors`) độc lập với `dich_nghia`, sau đó đề xuất `resolved_pairs` và đánh dấu `needs_human_review`.
   - Khi gộp (`merge_and_sheet.py`), cơ chế kiểm tra bất biến **khóa cứng bảo toàn 100% tập `src_idx_set` và `tgt_idx_set`** của từng `flag_group` — Critic không thể vô tình làm rơi hay thêm chỉ số ngoài cụm.
4. **Duyệt tay & Chốt Gold (`merge_and_sheet.py` → `review_sheet.md` → `export_gold.py`):**
   - Sinh phiếu duyệt `review_sheet.md` gồm hai phần:
     - **Phần A (`human_review`):** 100% các ca nghi vấn (có cờ `needs_human_review`, `confidence != high`, cặp null, `k + l >= 4`, cắt chéo hoặc đã bị Critic sửa so với Draft).
     - **Phần B (`spot_check`):** lấy mẫu ngẫu nhiên **15%** (`SPOT_CHECK_RATIO = 0.15`, `SPOT_CHECK_SEED = 42`) trên phần cặp `high` còn lại để kiểm định chất lượng nền.
   - Người duyệt đối chiếu đồng thời 3 lớp văn bản (`phien_am` + `literal_vi` + `dich_nghia`) và quyết định `[x] ACCEPT` hoặc `[x] OVERRIDE`.
   - Cuối cùng `export_gold.py` áp mọi `OVERRIDE` (nếu có), chạy lại `validate_full` trên toàn bài (`final_candidate.json`), xuất tệp chuẩn `data/gold/<doc_id>_gold.json` và ghi kiểm toán vào `data/gold/annotation_audit.json`.

## 3. Thống kê phân bố nhãn chuẩn (Corpus & Alignment-Type Breakdown)

### Thống kê theo từng tài liệu

| `doc_id` | Bộ | `split` | `N` | `M` | `scored` | `unaligned_src` (`1:0`) | `unaligned_tgt` (`0:1`) | `% 1:1` | `% non-1:1` | `k+l > 5` |
| :-- | :-- | :-: | --: | --: | --: | --: | --: | --: | --: | --: |
| `dvsktt_100_tuc_bien_tu` | Quyển Thủ | `dev` | 42 | 39 | 39 | 3 | 0 | 100,00% | 0,00% | 0 |
| `dvsktt_70_trang_tong_du_hoang_de` | Bản kỷ tục biên | `dev` | 109 | 110 | 74 | 0 | 0 | 55,41% | 44,59% | 3 |
| *Tổng `dev` (2 bài)* | — | *`dev`* | *151* | *149* | *113* | *3* | *0* | *70,80%* | *29,20%* | *3* |
| `dvsktt_1_ky_hong_bang_thi` | Ngoại kỷ toàn thư | `test` | 76 | 82 | 75 | 0 | 0 | 92,00% | 8,00% | 0 |
| `dvsktt_14_ky_nha_ngo` | Ngoại kỷ toàn thư | `test` | 100 | 116 | 94 | 1 | 0 | 81,91% | 18,09% | 1 |
| `dvsktt_31_thanh_tong_hoang_de` | Bản kỷ toàn thư (Lý) | `test` | 103 | 109 | 95 | 4 | 0 | 90,53% | 9,47% | 1 |
| `dvsktt_43_hien_tong_hoang_de` | Bản kỷ toàn thư (Trần) | `test` | 178 | 215 | 149 | 1 | 0 | 64,43% | 35,57% | 4 |
| `dvsktt_64_uy_muc_de` | Bản kỷ thực lục | `test` | 222 | 221 | 211 | 3 | 0 | 93,84% | 6,16% | 0 |
| `dvsktt_86_gia_tong_my_hoang_de` | Bản kỷ tục biên | `test` | 188 | 216 | 162 | 1 | 2 | 72,22% | 27,78% | 3 |
| *Tổng `test` (6 bài)* | — | *`test`* | *867* | *959* | *786* | *10* | *2* | *81,81%* | *18,19%* | *9* |
| **Toàn tập Gold (8 bài)** | **5/5 bộ** | — | **1.018** | **1.108** | **899** | **13** | **2** | **80,42%** | **19,58%** | **12** |

### Phân bố chi tiết theo loại độ phân giải (`k:l`, tương tự Bảng 6 Phụ lục B của ChainAlign)

Tính trên toàn bộ **899 cặp `scored`** (không tính 15 câu unaligned: 13 nguồn và 2 đích):

| Loại (`k:l`) | `k + l` | `dev` | `test` | Tổng cộng | Tỷ lệ trên `scored` |
| :-- | --: | --: | --: | --: | --: |
| `1:1` | 2 | 80 | 643 | 723 | 80,42% |
| `1:2` | 3 | 3 | 66 | 69 | 7,68% |
| `2:1` | 3 | 6 | 26 | 32 | 3,56% |
| `1:3` | 4 | 3 | 14 | 17 | 1,89% |
| `3:1` | 4 | 2 | 4 | 6 | 0,67% |
| `2:2` | 4 | 9 | 7 | 16 | 1,78% |
| `2:3` | 5 | 3 | 9 | 12 | 1,33% |
| `3:2` | 5 | 4 | 3 | 7 | 0,78% |
| `1:4` | 5 | 0 | 5 | 5 | 0,56% |
| `4:1` | 5 | 0 | 0 | 0 | 0,00% |
| **Cộng nhóm `k + l <= 5`** | **≤ 5** | **110** | **777** | **887** | **98,67%** |
| *Nhóm `other (k + l > 5)`* | *> 5* | *3* | *9* | *12* | *1,33%* |
| — `3:3` | 6 | 2 | 1 | 3 | 0,33% |
| — `2:4` | 6 | 0 | 1 | 1 | 0,11% |
| — `1:6` | 7 | 0 | 1 | 1 | 0,11% |
| — `2:5` | 7 | 1 | 0 | 1 | 0,11% |
| — `1:7` | 8 | 0 | 2 | 2 | 0,22% |
| — `5:3` | 8 | 0 | 2 | 2 | 0,22% |
| — `2:6` | 8 | 0 | 1 | 1 | 0,11% |
| — `4:4` | 8 | 0 | 1 | 1 | 0,11% |
| **Tổng cộng (`scored`)** | — | **113** | **786** | **899** | **100,00%** |

**Nhận xét về giả định `k + l <= 5` của ChainAlign trên ĐVSKTT:**
- Không gian mở rộng chuẩn `k + l <= 5` bao phủ tới **887 / 899 = 98,67%** số cặp `scored` (`97,35%` trên `dev`, `98,85%` trên `test`).
- Trong nhóm `non-1:1` (176 cặp), các mẫu phổ biến nhất là `1:2` (`69`), `2:1` (`32`), `1:3` (`17`) và `2:2` (`16`), phản ánh đặc trưng dịch Hán cổ cô đọng sang Việt ngữ diễn giải nhiều câu hơn (`M/N = 1,088` trên tập Gold).
- Chỉ **12 / 899 = 1,33%** số cặp vượt ngưỡng `k + l > 5` (xuất hiện ở 5/8 bài: `70`, `14`, `31`, `43`, `86`), chủ yếu là các đoạn lời bàn sử thần hoặc câu Hán liền mạch không dấu chấm câu dài được tách thành 6–7 câu Việt. Do đó, giữ giới hạn `k + l <= 5` theo bài báo gốc là hợp lý: trần tổn thất lý thuyết chỉ `1,33%` trên Strict Recall và các cặp chia nhỏ bên trong vẫn được ghi nhận phần lớn dưới Lax F1.

## 4. Kiểm toán chất lượng & Độ tin cậy nhãn (Annotation Audit)

Bảng dưới tổng hợp toàn bộ số liệu kiểm toán đọc từ `state.json`, `audit_log.jsonl`, `chunks/*_flags.json`, `critic_results.json`, và `data/gold/annotation_audit.json`:

| `doc_id` | Chunks | Hard Errors (`validate_failed`) | Cụm Soft Flag (thô / đã khóa) | Critic sửa chỉ số / sửa `conf` | Phần A duyệt (ACCEPT / OVERRIDE) | Phần B Spot-check (Đúng / Tổng) | Chính xác Phần B |
| :-- | --: | --: | :-: | :-: | :-: | :-: | --: |
| `dvsktt_100_tuc_bien_tu` | 1 | 0 | 2 / 2 | 0 / 0 | 4 (4 / 0) | 6 / 6 | 100,00% |
| `dvsktt_70_trang_tong_du_hoang_de` | 1 | 0 | 18 / 18 | 0 / 0 | 26 (26 / 0) | 6 / 6 | 100,00% |
| `dvsktt_1_ky_hong_bang_thi` | 1 | 0 | 7 / 7 | 0 / 0 | 4 (4 / 0) | 11 / 11 | 100,00% |
| `dvsktt_14_ky_nha_ngo` | 1 | 0 | 15 / 15 | 1 / 1 | 10 (10 / 0) | 12 / 12 | 100,00% |
| `dvsktt_31_thanh_tong_hoang_de` | 1 | 0 | 10 / 10 | 0 / 0 | 10 (10 / 0) | 13 / 13 | 100,00% |
| `dvsktt_43_hien_tong_hoang_de` | 4 | 0 | 41 / 38 | 0 / 0 | 25 (25 / 0) | 14 / 14 | 100,00% |
| `dvsktt_64_uy_muc_de` | 5 | 0 | 19 / 18 | 0 / 0 | 25 (25 / 0) | 28 / 28 | 100,00% |
| `dvsktt_86_gia_tong_my_hoang_de` | 4 | 0 | 42 / 41 | 0 / 0 | 30 (30 / 0) | 17 / 17 | 100,00% |
| **Tổng cộng** | **18** | **0** | **154 / 149** | **1 / 1** | **134 (134 / 0)** | **107 / 107** | **100,00%** |

Chi tiết các chỉ số kiểm toán chính:
- **Validator Hard Errors:** **0** sự kiện `validate_failed` và **0** sự kiện `validate_full_failed` trong toàn bộ `audit_log.jsonl`. Cả 18/18 chunk đạt chuẩn ở lượt kiểm tra đầu (`19` lượt `validate_passed` do `dvsktt_100_tuc_bien_tu` được chạy xác thực lại một lần; `16` lượt `validate_full_passed` tương ứng `candidate.json` và `final_candidate.json` của 8 bài; `0` cảnh báo `warnings`).
- **Soft Flags & Pha Critic:** Tổng cộng **154 cụm** bị gắn cờ ở cấp chunk, trong đó **149 cụm đã khóa** đi qua Critic và được áp vào `candidate.json` (5 cụm chênh lệch ở `43`, `64`, `86` nằm trong vùng đệm đuôi 3 cặp của chunk không cuối và được gộp lại ở chunk kế tiếp). Các lý do gắn cờ phổ biến nhất trên 149 cụm gồm `mn:1:2` (`70`), `mn:2:1` (`32`), `confidence:medium` (`27`), `confidence:low` (`22`), `mn:2:2` (`17`), `null:1_0` (`16`), `mn:1:3` (`16`), `mn:2:3` (`12`), `large_mn_gt5` (`12`), `crossing` (`6`), `length_ratio_outlier` (`2`), `null:0_1` (`1`).
- **Tác động của Critic:** Critic phát hiện và **sửa cấu trúc chỉ số tại 1 cụm** (`dvsktt_14_ky_nha_ngo / chunk_001_fg_007`, tách khối `2:2` thành 2 cặp `1:1` cắt chéo) và **điều chỉnh độ tin cậy tại 1 cụm** (`dvsktt_14_ky_nha_ngo / chunk_001_fg_013`, nâng từ `low` lên `medium` sau khi xác minh tính bất khả tách của khối `2:6` bọc quanh dòng phụ chép).
- **Duyệt tay Phần A:** Người duyệt kiểm tra toàn bộ **134 / 134** ca nghi vấn (`14,6%` trên tổng 917 mục trong `final_candidate.json`); tất cả **134 ca đều ACCEPT** (`0 OVERRIDE`), xác nhận bản đề xuất sau pha Critic khớp với phán đoán của người duyệt.
- **Spot-check Phần B (`15%`, `seed = 42`):** Kiểm tra ngẫu nhiên **107 ca** trong tập `high` không thuộc Phần A; đạt **107 / 107 đúng (`100,00%`, `0 OVERRIDE`)**, cho thấy độ chính xác nền của phần `high` chưa duyệt tay ở mức rất cao.
- **Hậu kiểm & đồng bộ sau khi sửa lỗi đảo cột `folio_ref` trên HTML nguồn (`dvsktt_64`, `dvsktt_86`):** Ở đợt kiểm toán dữ liệu gốc sau xuất Gold, phát hiện 2 bài thuộc tập `test` (`dvsktt_64_uy_muc_de` tờ `48a` và `dvsktt_86_gia_tong_my_hoang_de` tờ `34b`) bị đảo thứ tự cột ngay trên HTML gốc, trước đó từng làm phát sinh 3 mảnh Hán `unaligned` giả (`src[134]`, `src[140]` ở bài `64`; `src[56]` ở bài `86`) và vùng cắt chéo giả ở bài `64`. Sau khi tích hợp `normalize_intra_page_folio_order()` vào `crawler.py` và tái dựng `data/processed/`, hai tệp Gold đã được đồng bộ chỉ số nguồn tương ứng:
  - `dvsktt_64_uy_muc_de` (`N: 224 → 222`, `scored = 211`, `unaligned_source_ids: [59, 61, 221]`): hai cặp vắt trang `[47b*9*11]+[48a*1*1]` (`src[132] → tgt[129]`) và `[48a*7*1]+[48b*1*1]` (`src[138] → tgt[135]`) nối trọn, xóa hoàn toàn vùng cắt chéo `src[132..138] → tgt[129..135]` thành 7 cặp `1:1` đơn điệu.
  - `dvsktt_86_gia_tong_my_hoang_de` (`N: 190 → 188`, `scored: 163 → 162`, `unaligned_source_ids: [187]`): mảnh `控御邊陲保安方民〇` nối lại vào cuối `src[49] → tgt[59]`, và đoạn bổ nhiệm bị cắt đôi `阮廷 / 正` nối thành `src[55] → tgt[66, 67, 68]` (`1:3`), xóa hoàn toàn câu `unaligned` giả `src[56]`.

## 5. Phân tích các ca khó thực tế trên ĐVSKTT

Các ví dụ dưới đây trích nguyên văn từ `data/gold_work/*/input_with_pa.json`, `critic_results.json` và `data/gold/*_gold.json`:

### 5.1. Ca Critic sửa lỗi Draft & đảo thứ tự cắt chéo kèm chú thích `[...]` (`dvsktt_14_ky_nha_ngo`)

- **Cụm:** `chunk_001_fg_007` — `src_idx = [50, 51]`, `tgt_idx = [57, 58]`.
- **Dữ liệu gốc:**
  - `src[50]`: `在位十五年` | *Phiên âm:* `Tại vị thập ngũ niên.`
  - `src[51]`: `附天策王` | *Phiên âm:* `Phụ Thiên Sách Vương.`
  - `tgt[57]`: `(Phụ: Thiên Sách Vương).`
  - `tgt[58]`: `Ở ngôi 15 năm [951-965].` *(có chú thích năm dương lịch trong ngoặc vuông `[...]` của dịch giả)*
- **Diễn biến & Quyết định chốt:** Pha Draft ban đầu gộp thành 1 khối `2:2` (`[50, 51] → [57, 58]`) để tránh cắt chéo. Pha Critic khi dịch sát độc lập phát hiện trật tự dòng niên số và dòng phụ chép bị đảo giữa bản Hán và bản dịch, đã **sửa thành hai cặp `1:1` cắt chéo chính xác**: `([50], [58])` và `([51], [57])`. Người duyệt kiểm tra ở Phần A và `ACCEPT`.

### 5.2. Ca vắt ý đa câu `3:3` (`k + l = 6 > 5`, `dvsktt_43_hien_tong_hoang_de`)

- **Cặp:** `src_idx = [23, 24, 25]` → `tgt_idx = [25, 26, 27]`.
- **Dữ liệu gốc:**
  - `src[23]`: `佐聖太師昭文大王日燏卒` (`Tá Thánh Thái sư Chiêu Văn Đại vương Nhật Duật tốt.`)
  - `src[24]`: `年七十七日燏好與外國人遊常騎象遊婆伽村` (`[niên thất thập thất,] Nhật Duật hiếu dữ ngoại quốc nhân du, thường kị tượng du Bà Già thôn.`)
  - `src[25]`: `其村廻李聖宗征占城虜獲占人居之以占語命名多加離後訛為婆伽或三四日後返又遊祥符寺與宋僧談語信宿乃回` (`[Kì thôn hồi Lí Thánh Tông chinh Chiêm Thành lỗ hoạch Chiêm nhân cư chi dĩ Chiêm ngữ mệnh danh Đa Gia Li, hậu ngoa vi Bà Già hoặc tam tứ nhật, hậu phản hựu du Tường Phù tự dữ Tống tăng đàm ngữ, tín túc nãi hồi.`)
  - `tgt[25]`: `Tá Thánh thái sư Chiêu Văn Đại Dương Nhật Duật mất (thọ 77 tuổi).`
  - `tgt[26]`: `Nhật Duật thích chơi với người nước ngoài, thường cưỡi voi đến chơi thôn Bà Già (thôn này hồi Lý Thánh Tông đánh chiếm Chiêm Thành, bắt được người Chiêm cho ở đấy, lấy tiếng Chiêm đặt tên là Đa Gia Ly, sau gọi sai thành "Bà Già") có khi ba, bốn ngày mới về.`
  - `tgt[27]`: `Lại hay đến chơi chùa Tường Phù, nói chuyện với nhà sư người Tống, ở lại đến hôm sau mới về.`
- **Quyết định chốt:** Giữ khối `3:3` vì ý *thọ 77 tuổi* ở đầu `src[24]` ghép vào cuối `tgt[25]`, đồng thời phần chú giải nguồn gốc *thôn Bà Già* ở đầu `src[25]` gộp vào `tgt[26]` trong khi phần sau của `src[25]` tách sang `tgt[27]`. Không thể phân rã sâu hơn ở mức câu mà không cắt đứt quan hệ ngữ nghĩa.

### 5.3. Ca tách câu sâu `1:7` (`k + l = 8 > 5`) kèm chữ Hán hiếm CJK và PUA (`dvsktt_31_thanh_tong_hoang_de`)

- **Cặp:** `src_idx = [45]` → `tgt_idx = [47, 48, 49, 50, 51, 52, 53]`.
- **Dữ liệu gốc (trích đoạn tiêu biểu):**
  - `src[45]`: `時帝春秋鼎盛行年四十未有嗣命祇候内人阮𱽐求嗣于聖主寺……惟一女󰇼桑倚立蘭草中……事覺斬𱽐于寺門前後人入其處日𱽐原……`
  - *Phiên âm:* `Thời đế xuân thu đỉnh thịnh, hành niên tứ thập vị hữu tự, mệnh Chi hậu nội nhân Nguyễn Bông cầu tự vu Thánh Chủ tự…… duy nhất nữ thái tang ỷ lập lan thảo trung…… Sự giác, trảm Bông vu tự môn tiền. Hậu nhân nhập kì xứ nhật Bông nguyên……`
  - `tgt[47..53]`: Tách thành 7 câu liên tiếp kể trọn sự tích cầu tự, gặp Ỷ Lan phu nhân và án chém Nguyễn Bông tại *Đồng Bông*.
- **Đặc điểm kỹ thuật:** Toàn bộ 8 bài Gold chứa **69 mã CJK hiếm duy nhất** (Ext A–J) và **34 lượt / 17 mã PUA duy nhất** (trích từ `data/processed/*_lzh_report.json`). Riêng `src[45]` ở trên xuất hiện cả chữ hiếm `𱽐` (`U+31F50`, đọc *Bông*) lẫn ký tự PUA `󰇼` (`U+F01FC`, đọc *thái*); các ví dụ PUA/CJK hiếm khác trong tập Gold gồm `󰘊` (`U+F060A`, *bang* ở `dvsktt_14 src[52]`) và `𱼫` (`U+31F2B`, *đài* ở `dvsktt_86 src[186]`). Nhờ kẹp lớp `phien_am`, người duyệt và Critic vẫn xác minh chính xác tên riêng và từ vựng mà không bị mù ký tự OOV.
- **Quyết định chốt:** Giữ cặp `1:7` (`[45] → [47..53]`).

### 5.4. Ca câu nguồn không có bản dịch `1:0` (`dvsktt_100_tuc_bien_tu` & `dvsktt_86_gia_tong_my_hoang_de`)

- `dvsktt_100_tuc_bien_tu`, `src[0]`: `大越史記續編序` (*Đại Việt sử kí tục biên tự.*) — tiêu đề bài tựa có trong Hán văn nhưng bản dịch mở thẳng vào nội dung → chốt `unaligned_source_ids` (cùng `src[31, 32]` là hai dòng lạc khoản quan chức giám san ở cuối bài).
- `dvsktt_86_gia_tong_my_hoang_de`, `src[187]`: `大越史記本紀續編卷之十九終` (*Hết quyển 19 bộ Đại Việt sử ký bản kỷ tục biên*) — dòng kết quyển không có câu tương ứng trong bản dịch → chốt `unaligned_source_ids`. Đáng chú ý, tại cuối `dvsktt_86`, cột phiên âm từ nguồn HTML bị lệch xuống 1 dòng (khiến `phien_am` gắn vào `src[187]` thực chất là phiên âm của `src[186]`); pha Critic đã phát hiện và cảnh báo rõ nhờ đối chiếu trực tiếp Hán văn `lzh` với `literal_vi`.

### 5.5. Ca cước chú chèn lạc phía đích `0:2` (`dvsktt_86_gia_tong_my_hoang_de`)

- **Cặp:** `src_idx = []`, `tgt_idx = [202, 203]` (chèn ngay giữa `tgt[201]` về *Lê Thì Hiến chết* và `tgt[204]` về tiểu sử *Hiến*).
- **Dữ liệu gốc:**
  - `tgt[202]`: `Thì Bà này người làng Đông Khôi, huyện Gia Định (sau đổi là Gia Bình).`
  - `tgt[203]`: `Bà không phải là con Trịnh Tráng cũng tên là Trịnh Thị Ngọc Trúc, hoàng hậu của Thần Tông.`
- **Quyết định chốt:** Đây là đoạn cước chú của dịch giả về *Trịnh Thị Ngọc Trúc* bị chèn lạc vào thân văn bản dịch trên trang nguồn (thậm chí dính chữ *Thì* đầu câu `[202]`), hoàn toàn không có nguyên văn Hán tương ứng tại vị trí này → chốt `unaligned_target_ids: [202, 203]`.

## 6. Định dạng bàn giao, Khả năng tái lập & Hạn chế

### Schema `AlignmentResult` và độ tương thích với `src/evaluation/`

Mỗi tệp `data/gold/<doc_id>_gold.json` tuân thủ trực tiếp định dạng `AlignmentResult` của dự án:

```json
{
  "document_id": "dvsktt_100_tuc_bien_tu",
  "alignments": [
    {"source_ids": [1], "target_ids": [0]}
  ],
  "unaligned_source_ids": [0, 31, 32],
  "unaligned_target_ids": []
}
```

Cả 8 tệp đã được kiểm chứng trực tiếp với `src/evaluation/` (`pairs_from_alignment_dict`, `normalize_pairs`, `strict_scores`, `lax_scores`, `coverage`):
- Tự chấm (`gold` vs `gold`) đạt **`Strict F1 = 1,0`**, **`Lax F1 = 1,0`** trên 8/8 bài (`0` cặp null nằm trong `alignments`).
- Đối chiếu với `data/processed/*_chainalign_input.json`: hợp `alignments[].source_ids ∪ unaligned_source_ids` phủ khít `[0 .. N-1]` không trùng/sót, và hợp `alignments[].target_ids ∪ unaligned_target_ids` phủ khít `[0 .. M-1]` không trùng/sót trên 8/8 bài.

### Danh mục bàn giao & `SHA-256` (khớp `data/manifest.json["gold_dataset"]`)

| Tệp bàn giao | `split` | `N / M` | `scored` | `unaligned` (`s/t`) | `SHA-256` (12 ký tự đầu) |
| :-- | :-: | :-: | --: | :-: | :-- |
| `data/gold/dvsktt_100_tuc_bien_tu_gold.json` | `dev` | 42 / 39 | 39 | 3 / 0 | `48b09965279c` |
| `data/gold/dvsktt_70_trang_tong_du_hoang_de_gold.json` | `dev` | 109 / 110 | 74 | 0 / 0 | `c22d21d076f1` |
| `data/gold/dvsktt_1_ky_hong_bang_thi_gold.json` | `test` | 76 / 82 | 75 | 0 / 0 | `9edee649e5d1` |
| `data/gold/dvsktt_14_ky_nha_ngo_gold.json` | `test` | 100 / 116 | 94 | 1 / 0 | `2d10b2a1ed48` |
| `data/gold/dvsktt_31_thanh_tong_hoang_de_gold.json` | `test` | 103 / 109 | 95 | 4 / 0 | `a1973f2f8b2a` |
| `data/gold/dvsktt_43_hien_tong_hoang_de_gold.json` | `test` | 178 / 215 | 149 | 1 / 0 | `7fee8f6b6bc5` |
| `data/gold/dvsktt_64_uy_muc_de_gold.json` | `test` | 222 / 221 | 211 | 3 / 0 | `6d14a693fbeb` |
| `data/gold/dvsktt_86_gia_tong_my_hoang_de_gold.json` | `test` | 188 / 216 | 162 | 1 / 2 | `40e34e456dac` |
| `data/gold/annotation_audit.json` | *audit* | 8 bài | 899 | 13 / 2 | `77ca9afc1e98` |

### Lệnh kiểm tra nhanh sau khi `git pull`

```bash
# 1. Chạy unit test của pipeline Gold (10 tests) và module chấm điểm (24 tests)
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p "test_gold_pipeline.py" -v
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p "test_evaluation.py" -v

# 2. Kiểm tra toàn vẹn SHA-256, phủ chỉ số [0..N-1]/[0..M-1] và tự chấm F1 = 1.0
PYTHONPATH=src .venv/bin/python -c '
import hashlib, json
from pathlib import Path
from evaluation import strict_scores, lax_scores
m = json.loads(Path("data/manifest.json").read_text(encoding="utf-8"))
gd = m["gold_dataset"]
assert hashlib.sha256(Path(gd["annotation_audit_path"]).read_bytes()).hexdigest() == gd["annotation_audit_sha256"]
for d in gd["documents"]:
    p = Path(d["path"])
    assert hashlib.sha256(p.read_bytes()).hexdigest() == d["sha256"], d["doc_id"]
    g = json.loads(p.read_text(encoding="utf-8"))
    assert strict_scores(g, g).f1 == 1.0 and lax_scores(g, g).f1 == 1.0
    s = [i for a in g["alignments"] for i in a["source_ids"]] + g["unaligned_source_ids"]
    t = [j for a in g["alignments"] for j in a["target_ids"]] + g["unaligned_target_ids"]
    assert sorted(s) == list(range(d["N_lzh"])) and sorted(t) == list(range(d["M_vi"]))
print("OK: 8/8 gold files verified.")
'
```

### Hạn chế đã ghi nhận

- **Năng lực chuyên môn duyệt tay:** Quá trình xác minh thủ công dựa trên ba lớp `phien_am + literal_vi + dich_nghia` kết hợp kiểm chứng ngữ cảnh và neo sự kiện, chứ chưa có chuyên gia Hán Nôm độc lập đọc trực tiếp nguyên bản khắc in; vẫn tồn tại rủi ro sót sắc thái dịch tinh vi trong những đoạn văn ngôn phức tạp.
- **Một người duyệt duy nhất:** Toàn bộ 134 ca Phần A và 107 ca Spot-check Phần B do một thành viên duyệt, nên chưa tính được hệ số đồng thuận liên người gán nhãn (Cohen's κ) giữa hai người duyệt độc lập.
- **Phạm vi kiểm tra mẫu phần `high`:** 85% số cặp `high` không rơi vào Phần A hay mẫu Spot-check 15% chưa được duyệt tay từng cặp; độ tin cậy của phần này được ước lượng thông qua tỷ lệ chính xác `107/107 = 100,00%` trên mẫu ngẫu nhiên cố định hạt giống (`seed = 42`).
- **Độ mờ ranh giới tự nhiên của văn ngôn cổ & nhiễu nguồn số hóa:** Văn bản sử biên niên có nhiều đoạn không chấm câu kéo dài (sinh các khối `1:6`, `1:7`, `3:3`), đồng thời bản số hóa gốc trên `nomfoundation.org` tồn tại các nhiễu cục bộ không thể khôi phục tự động như cắt cụt cuối trang ở cột `Dịch Quốc Ngữ` (`dvsktt_14` `tgt[105]`, `dvsktt_31` `tgt[54, 78]`, `dvsktt_43` tại 7 ranh giới trang), lệch dòng phiên âm ở cuối `dvsktt_86`, hoặc cước chú chèn lạc vào thân văn dịch (`dvsktt_86 tgt[202, 203]`). Các hiện tượng này được giữ nguyên trung thực để phản ánh đúng độ khó thực tế khi đánh giá ChainAlign.
