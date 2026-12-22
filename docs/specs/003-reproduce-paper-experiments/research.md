# Quyết định thiết kế P0

## Runner dùng chung

**Quyết định.** Chạy từng điều kiện qua cùng một CLI và hàm điều phối cho ca nhỏ và benchmark. Mỗi điều kiện có một TOML. Manifest xác định dữ liệu và gold. Giữ phần tổng hợp ma trận sau mốc P0.

**Lý do.** Sáu ca nhỏ cần kiểm tra chính đường chạy sẽ dùng khi tái lập. Việc tái sử dụng cấu hình thuật toán và giao diện điều phối làm rõ yếu tố nào đổi giữa hai lượt.

**Phương án đã xét.** Notebook có pipeline riêng sẽ khó xác nhận runner benchmark. Notebook Colab gọi CLI chung để giữ được lệnh có thể tái chạy.

## Phạm vi cấu hình đã nghiệm thu

**Quyết định.** So cấu hình hiệu lực bằng cùng bộ đọc với lệnh chạy. Ánh xạ cấu hình benchmark cơ sở vào bằng chứng P0 và so lại từng điều kiện sau khi mở rộng. Ghi theo từng EXP trường được phép đổi, phạm vi giá trị và căn cứ. Sai khác ngoài phạm vi làm phát sinh kiểm tra lại các bước và ca bị ảnh hưởng.

**Lý do.** Hai TOML có thể viết khác nhau nhưng dùng mặc định giống nhau. Cùng một TOML cũng có thể cho giá trị khác khi mặc định hoặc revision thay đổi. Ca nhỏ vẫn có thể bao phủ điều kiện benchmark khi phần khác biệt thuộc biến thí nghiệm đã kiểm tra.

**Phương án đã xét.** So trực tiếp nội dung file bắt cả định dạng và chú thích. Dùng tên cấu hình làm khóa bỏ sót sai khác hiệu lực. So theo trường và giá trị cho phép chỉ ra đúng phần cần đối chứng lại.

## Phiên bản baseline và encoder

**Quyết định.** Dùng các revision công khai đã khảo sát dưới đây làm bản đối chiếu của dự án. Khi xác nhận được thiết lập của tác giả, ghi bằng chứng và nghiệm thu lại các điều kiện chịu ảnh hưởng trước khi đổi cấu hình.

| Thành phần | Lựa chọn cho cấu hình chính | Căn cứ |
| --- | --- | --- |
| Bertalign | `681c84f27bb5de0708bb33035abfc0bcac6f5d66`, `is_split=true` và các tham số thuật toán ở revision đã khóa. | Nhận các câu benchmark đã phân đoạn. |
| SentAlign | `2c512a8346ad3fa69d5fd80beaa0c8b271397f39`, đặt rõ `compat=paper-2023` và trích các giá trị có hiệu lực từ mã nguồn trước khi triển khai. | Chọn chế độ tương thích phiên bản công bố để làm cấu hình dự án. |
| Vecalign | `f37262758955133d0c9ef1fdff45eba25842a62c`, `alignment_max_size=4`, tắt `one_to_many`, lưu seed cho các bước lấy mẫu. | Dùng mặc định CLI được ghi nhận ở revision tham chiếu. |
| LaBSE | `sentence-transformers/LaBSE@836121a0533e5664b21c7aacc5d22951f2b8b25b` dùng chung. | Tái sử dụng checkpoint dự án. Lưu riêng quy cách tạo span và token theo thuật toán. |
| LASER | Ưu tiên checkpoint đa ngữ trong quy trình tạo embedding của Vecalign tại revision tham chiếu. Kiểm tra hỗ trợ Đức, Pháp, Trung, Anh và Tây Ban Nha. Nếu artifact gốc thiếu hoặc không bao phủ đầu vào, chọn một bản phát hành LASER công khai bao phủ các ngôn ngữ và ghi đây là lựa chọn của dự án. | Cần chạy cả đường LASER trước P0. Checkpoint cụ thể của bài ChainAlign chưa được xác nhận trong tài liệu hiện có. T002 chịu trách nhiệm ghi nguồn, phiên bản hoặc checksum và tài nguyên tokenizer trước khi chạy. |

**Phương án đã xét.** SentAlign v2 là mặc định của revision được khảo sát. Vecalign có ví dụ README dùng `alignment_max_size=8`. Giữ hai giá trị đó trong tài liệu tham khảo. Cấu hình chính P0 dùng lựa chọn trong bảng. [Tham số và nguồn mã](parameters.md)

## Bằng chứng đối chứng

**Quyết định.** Lưu ca nhỏ, kết quả trung gian và kết quả cuối từ revision tham chiếu khi chạy được. Dùng cùng embedding cố định để cô lập lỗi thuật toán. Chạy thêm encoder thật trong ca tích hợp. Dùng đối chứng tính tay độc lập cho phần có quy tắc đủ để suy ra đáp án khi không lấy được đầu ra tham chiếu. Ghi dung sai, kỳ vọng, ca biên và phạm vi đối chứng trước khi chạy. Biên bản lưu riêng trạng thái chức năng, mã tham chiếu và cấu hình bài báo. Đối chứng tính tay đủ phạm vi có thể đạt kiểm tra chức năng theo FR-007.

**Lý do.** Độ đúng trên ca kiểm chứng, mức khớp với mã tham chiếu và mức khớp với cấu hình bài báo cần bằng chứng riêng. So điểm F1 của bài báo không thay cho đối chứng từng bước.

**Phương án đã xét.** Ca có encoder thật vẫn cần một đáp án độc lập để kết luận về độ đúng của thuật toán. Các nhánh SentAlign chia tài liệu và Vecalign coarse-to-fine có thể dùng ngưỡng riêng của ca thành phần để kiểm thử trên đầu vào nhỏ.

## Đo runtime

**Quyết định.** Cả bốn hệ thống dùng giao diện nhận embedding đã chuẩn bị. Mỗi điều kiện có một tiến trình đo giữ embedding qua các lượt và một tiến trình điều phối lưu ngay từng bản ghi. Đồng hồ gióng hàng chạy từ khi embedding đã ở bộ nhớ tới lúc tạo xong cặp. Tiến trình điều phối áp timeout theo giai đoạn, xác định trạng thái cuối, giữ mẫu đã nhận và cho phép ma trận chạy điều kiện tiếp theo.

**Lý do.** So sánh cùng ranh giới xử lý và cùng đầu vào trên một phiên Colab CPU.

**Phương án đã xét.** Lấy tổng thời gian rồi trừ thời gian encoder dễ tính gộp tải model, đọc tệp hoặc xuất báo cáo vào thời gian gióng hàng. Ghi toàn bộ mẫu ở cuối tiến trình đo có thể mất dữ liệu khi tiến trình dừng. Lưu ngay từng lượt từ tiến trình điều phối giữ được các mẫu đã nhận và phân biệt timeout, OOM có bằng chứng và tiến trình dừng chỉ có mã thoát hoặc tín hiệu.
