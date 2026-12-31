# Tham số thuật toán

Thông số dưới đây mô tả ChainAlign hiện có. Các thông số do bài báo công bố được đối chiếu ở [spec.md](spec.md). Revision checkpoint, CPU, batch và giới hạn token là lựa chọn dự án, cần ghi lại khi chạy.

| Tham số TOML | Ý nghĩa | Giá trị mặc định |
| --- | --- | --- |
| embedding.model_id / revision | Tên và revision checkpoint | LaBSE / 836121a0533e5664b21c7aacc5d22951f2b8b25b |
| embedding.device / batch_size | Thiết bị và số span mỗi batch | cpu / 16 |
| embedding.max_sequence_length / truncation | Giới hạn token và phía cắt | 256 / right |
| seed.max_total_sentences | Tổng câu tối đa trong cặp span | 5 |
| seed.resolutions | Danh sách kiểu ghép Seed. Khi bỏ trường, xét mọi kiểu trong giới hạn tổng. | 10 kiểu hợp lệ |
| seed.threshold_enabled / cosine_threshold | Bật lọc và điểm cosine thấp nhất, bao gồm giá trị bằng ngưỡng | true / 0.3 |
| seed.band_enabled / band_fraction | Bật dải đường chéo và bề rộng | true / 0.15 |
| seed.top_k_enabled / top_k | Bật lọc và số cạnh tối đa mỗi hàng nguồn ở mỗi kiểu span | true / 10 |
| seed.cosine_exponent | Số mũ cosine trong trọng số | 2 |
| seed.use_length_prior / length_exponent | Bật hệ số độ dài và số mũ | true / 0.5 |
| chain.mode | Chọn single hoặc multi | single |
| chain.max_gap / predecessor_limit / min_anchors | Giới hạn khoảng cách, số cạnh tiền nhiệm và số neo tối thiểu. Áp dụng khi mode=multi. | 3 / 200 / 1 |
| extend.skip_cost | Điểm bỏ một câu trong Extend | −0.5 khi văn bản song song, −0.1 cho chèn hoặc đảo khối |

Các file EXP-02 A0–A3 và EXP-05 nằm trong `configs/experiments/`. EXP-02 chỉ đổi danh sách kiểu Seed, số mũ cosine và hệ số độ dài theo từng bước. Giới hạn chung vẫn bằng 5 để Extend xét đủ kiểu ghép. Trong EXP-05, hai file đảo thứ tự tắt band và dùng skip −0.1. Mốc từng tài liệu bật band và dùng skip −0.5.

Bertalign, SentAlign, Vecalign và DTW toàn lưới cần bảng tham số riêng theo phiên bản mã nguồn đã khóa. Chưa coi các tham số này là đã xác minh cho tới khi đối chiếu được với mã gốc và ghi vào `baselines.md`.

## Bertalign

Các giá trị dưới đây là mặc định của hàm `Bertalign` trong revision `681c84f27bb5de0708bb33035abfc0bcac6f5d66`, được kiểm tra từ mã nguồn ngày 21-12-2026.

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `max_align` | 5 | Giới hạn kiểu ghép. Encoder tạo span tới `max_align - 1` câu. |
| `top_k` | 3 | Số ứng viên tìm ở lượt neo đầu tiên. |
| `win` | 5 | Bề rộng cửa sổ tìm kiếm quanh vùng neo ở lượt thứ hai. |
| `skip` | −0,1 | Điểm cho bước bỏ câu. |
| `margin` | true | Bật điểm margin ở lượt thứ hai. |
| `len_penalty` | true | Bật hệ số phạt độ dài. |
| `is_split` | false | Cờ báo văn bản đã được tách theo dòng. Đặt `true` khi dùng câu đã tách của benchmark. |

Nguồn đối chiếu là [hàm khởi tạo Bertalign](https://github.com/bfsujason/bertalign/blob/681c84f27bb5de0708bb33035abfc0bcac6f5d66/bertalign/aligner.py).

## SentAlign

Revision được khảo sát là `2c512a8346ad3fa69d5fd80beaa0c8b271397f39`. Bản này mặc định chạy SentAlign 2. Lựa chọn `compat = paper-2023` bật chế độ tương thích SentAlign 1.0 và thay một số giá trị, bao gồm ngưỡng chia tài liệu. Chưa xác nhận revision mà ChainAlign đã dùng, vì vậy hai chế độ cần được ghi riêng trong báo cáo.

| Tham số | Mặc định ở revision đã khảo sát | Ý nghĩa |
| --- | --- | --- |
| `max_concatenations` | 4 | Số câu ghép tối đa ở mỗi phía. |
| `free_concatenations` | 2 | Số câu được miễn tăng số mũ trong hàm thưởng ghép. |
| `score_cutoff` | 0,4 | Ngưỡng điểm ghép và mức thưởng skip. Với `reward = squared-cosine`, mặc định là 0,3. |
| `minimum_length_words` / `maximum_length_words` | 1 / 110 | Giới hạn số từ mỗi phía. |
| `penalty_after_words` / `penalty_per_word` | 80 / 0,01 | Ngưỡng và mức phạt cho mỗi từ vượt ngưỡng. |
| `anchoring_delimiter` | 100.000.000; `paper-2023`: 4.000.000 | Ngưỡng số nút nguồn × đích để chia tài liệu bằng neo. |
| `maximum_length_gale_church` | 10.000 | Chỉ chế độ tương thích 2023, ngưỡng số câu để dùng greedy anchors. |
| `encoder` / `model_revision` | `setu4993/LaBSE` / latest | Encoder mặc định. Khi thực nghiệm cần khóa checkpoint cụ thể và ghi revision thực dùng. |
| `max_tokens` / `encode_batch_size` | 512 / 128 | Giới hạn token và số văn bản mỗi batch trong revision khảo sát. |
| `num_proc` | 8 | Số luồng xử lý tìm đường theo mô tả của repo. |

Nguồn là [bảng cấu hình SentAlign](https://github.com/steinst/SentAlign/blob/2c512a8346ad3fa69d5fd80beaa0c8b271397f39/README.md#aligner-settings). Giá trị `paper-2023` cần trích xuất đầy đủ từ mã tương ứng trước khi tạo cấu hình tái lập.

## Vecalign

Các giá trị dưới đây là mặc định CLI tại revision `f37262758955133d0c9ef1fdff45eba25842a62c`.

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `alignment_max_size` | 4 | Giới hạn tổng số câu N + M của một cặp ghép. |
| `one_to_many` | Tắt | Nếu bật không kèm số thì giới hạn phía nhiều câu là 50 và thay thế giới hạn `alignment_max_size`. |
| `del_percentile_frac` | 0,2 | Phân vị dùng tính chi phí xóa từ phân phối chi phí. |
| `max_size_full_dp` | 300 | Ngưỡng kích thước cho DP đầy đủ. |
| `costs_sample_size` | 20.000 | Số mẫu ước lượng phân phối chi phí cho bước xóa. |
| `num_samps_for_norm` | 100 | Số mẫu chuẩn hóa chi phí. |
| `search_buffer_size` | 5 | Bề rộng đệm mỗi phía của hành lang tìm kiếm. |
| Encoder | Truyền embeddings đầu vào | Chạy hai cấu hình LaBSE và LASER; khóa checkpoint và số span tạo embeddings tương thích `alignment_max_size`. |

Nguồn là [CLI Vecalign](https://github.com/thompsonb/vecalign/blob/f37262758955133d0c9ef1fdff45eba25842a62c/vecalign/vecalign.py). README có ví dụ dùng `alignment_max_size = 8`, còn mặc định CLI là 4. Bài ChainAlign chưa cho biết rõ giá trị này cho từng lượt nên cần xác minh trước khi kết luận tái lập chính xác.

## Quy tắc cấu hình cho thí nghiệm

Tạo một TOML độc lập cho từng hệ thống và encoder. Mỗi file cần có tên thuật toán, revision nguồn tham chiếu, checkpoint/revision encoder, toàn bộ tham số thuật toán ở bảng tương ứng và cấu hình thiết bị. Lưu tham số thực dùng cùng kết quả. Các giá trị trên được ghi nhận từ mã công khai hiện tại, chưa chứng minh là cấu hình của tác giả ChainAlign. Chưa tạo các file TOML baseline cho tới khi phần tái lập thuật toán hỗ trợ đầy đủ các tham số này.
