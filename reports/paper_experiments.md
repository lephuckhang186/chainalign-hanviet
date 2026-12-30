# Tái lập thực nghiệm ChainAlign

So sánh kết quả tái lập với Goldner & Gramazio (WMT 2026). Điểm F1 làm tròn đến ba chữ số. [Bài báo ChainAlign](https://aclanthology.org/2026.wmt-main.11.pdf)

Các liên kết tới `experiments/outputs/paper/` và bản đối chiếu dữ liệu bên dưới cần các tệp thực nghiệm lưu cục bộ.

**Cách chấm.** Strict F1 yêu cầu khớp toàn bộ nhóm câu. Lax F1 chấp nhận giao nhau ở cả hai phía với cùng một cặp gold. Tái lập chỉ tính cặp có câu ở cả hai phía cho precision và recall. Text+Berg và MAC gộp micro theo corpus, OPUS lấy trung bình theo sách. Bài báo xác nhận quy tắc loại cặp một phía rỗng khỏi recall. Cách tác giả xử lý chúng khi tính precision chưa được xác minh. [Mục 4.2](https://aclanthology.org/2026.wmt-main.11.pdf#page=7) · [Bảng kết quả tổng hợp](../experiments/outputs/paper/summary.tsv)

## EXP-01 — Chất lượng gióng hàng

Mỗi ô ghi **strict F1 / lax F1**. ChainAlign lệch tối đa **0.001** so với bài. Sau khi sửa và chạy lại, SentAlign lệch tối đa **0.004 strict** và **0.006 lax**. Trong các hệ còn lại, Vecalign LASER trên MAC có độ lệch strict lớn nhất (**−0.061**). [Bảng 1](https://aclanthology.org/2026.wmt-main.11.pdf#page=8)

| Hệ thống | Text+Berg bài báo | Text+Berg tái lập | MAC bài báo | MAC tái lập | OPUS bài báo | OPUS tái lập |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vecalign (LASER) | 0.904 / 0.990 | 0.889 / 0.988 | 0.853 / 0.984 | 0.792 / 0.980 | 0.851 / 0.976 | 0.862 / 0.979 |
| Vecalign (LaBSE) | 0.863 / 0.989 | 0.849 / 0.985 | 0.879 / 0.996 | 0.841 / 0.996 | 0.863 / 0.979 | 0.857 / 0.980 |
| SentAlign | 0.932 / 0.989 | 0.931 / 0.989 | 0.846 / 0.973 | 0.847 / 0.972 | 0.867 / 0.962 | 0.871 / 0.968 |
| Bertalign | 0.936 / 0.989 | 0.941 / 0.994 | 0.899 / 0.993 | 0.904 / 0.998 | 0.871 / 0.975 | 0.875 / 0.980 |
| ChainAlign | 0.941 / 0.992 | 0.941 / 0.992 | 0.903 / 0.998 | 0.903 / 0.998 | 0.881 / 0.979 | 0.880 / 0.980 |

Trên Text+Berg, sửa lỗi tra embedding và ghép câu bổ sung nâng SentAlign từ **0.000 / 0.000** lên **0.896 / 0.950** theo cách chấm cũ. Lọc 129 cặp dự đoán một phía rỗng trên cùng đầu ra nâng điểm lên **0.931 / 0.989**. SentAlign v2 tham chiếu cho cùng tập dự đoán trên cả bảy tài liệu khi dùng chung embedding. [Dự đoán Text+Berg](../experiments/outputs/paper/exp01/sentalign-textberg/results.json) · [Kết quả EXP-01](../experiments/outputs/paper/exp01/summary.tsv)

Lượt đối chứng sau tối ưu trên Colab T4 cho thấy ChainAlign và Bertalign giữ nguyên từng cặp gióng hàng trên cả ba corpus. Strict/lax F1 cũng giữ nguyên ở cả sáu điều kiện. [Kết quả đối chứng Colab](../experiments/outputs/paper/optimization-preservation-colab-20261229/results/comparisons/)

## EXP-02 — Ablation bước Seed

Cả **8 điểm strict F1** khớp bài báo. Mở rộng kiểu ghép ở A1 đem lại mức tăng lớn nhất trên cả hai corpus. Mỗi ô ghi **bài báo / tái lập**. [Bảng 2](https://aclanthology.org/2026.wmt-main.11.pdf#page=8) · [Kết quả EXP-02](../experiments/outputs/paper/exp02/summary.tsv)

| Bước | Thay đổi | Text+Berg | MAC |
| --- | --- | ---: | ---: |
| A0 | Giới hạn k+l ≤ 3, cosine thô | 0.915 / 0.915 | 0.807 / 0.807 |
| A1 | Mở rộng k+l ≤ 5 | 0.930 / 0.930 | 0.874 / 0.874 |
| A2 | Bình phương cosine | 0.940 / 0.940 | 0.888 / 0.888 |
| A3 | Thêm hệ số độ dài | 0.941 / 0.941 | 0.903 / 0.903 |

## EXP-03 — ChainAlign so với DTW toàn lưới

Mỗi ô ghi **strict F1 bài báo / tái lập**. ChainAlign cao hơn DTW trên Text+Berg và OPUS. Trên MAC, DTW tái lập cao hơn ChainAlign **0.007**, đảo thứ hạng trong bài. Điểm ChainAlign lấy từ EXP-01. [Bảng 2](https://aclanthology.org/2026.wmt-main.11.pdf#page=8) · [Kết quả DTW](../experiments/outputs/paper/exp03/summary.tsv)

| Corpus | DTW | ChainAlign |
| --- | ---: | ---: |
| Text+Berg | 0.922 / 0.920 | 0.941 / 0.941 |
| MAC | 0.897 / 0.910 | 0.903 / 0.903 |
| OPUS | 0.876 / 0.878 | 0.881 / 0.880 |

## EXP-04 — Độ bền khi chèn câu

Mỗi ô ghi **strict F1 bài báo / tái lập** trên Text+Berg. Kết quả chạy lại SentAlign khớp bài ở cả **14 điều kiện**. ChainAlign lệch tối đa **0.002**, và biến thể bỏ hệ số độ dài (−LP) khớp toàn bộ. Lệch lớn nhất thuộc Bertalign khi chèn 60% ở giữa (**+0.153**). [Bảng 3](https://aclanthology.org/2026.wmt-main.11.pdf#page=8) · [Bảng 8](https://aclanthology.org/2026.wmt-main.11.pdf#page=15) · [Kết quả EXP-04](../experiments/outputs/paper/exp04/summary.tsv)

| Vị trí | Chèn | Vecalign | SentAlign | Bertalign | ChainAlign | ChainAlign −LP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cả hai | 0% | 0.874 / 0.863 | 0.941 / 0.941 | 0.949 / 0.951 | 0.950 / 0.950 | 0.948 / 0.948 |
| Giữa | 10% | 0.857 / 0.848 | 0.937 / 0.937 | 0.898 / 0.931 | 0.948 / 0.948 | 0.944 / 0.944 |
| Giữa | 20% | 0.854 / 0.807 | 0.937 / 0.937 | 0.856 / 0.917 | 0.942 / 0.940 | 0.943 / 0.943 |
| Giữa | 30% | 0.854 / 0.809 | 0.937 / 0.937 | 0.818 / 0.889 | 0.932 / 0.932 | 0.941 / 0.941 |
| Giữa | 40% | 0.812 / 0.806 | 0.934 / 0.934 | 0.782 / 0.879 | 0.933 / 0.933 | 0.941 / 0.941 |
| Giữa | 50% | 0.812 / 0.808 | 0.934 / 0.934 | 0.742 / 0.869 | 0.930 / 0.928 | 0.941 / 0.941 |
| Giữa | 60% | 0.812 / 0.807 | 0.934 / 0.934 | 0.709 / 0.862 | 0.920 / 0.920 | 0.941 / 0.941 |
| 1/4 | 10% | 0.863 / 0.849 | 0.941 / 0.941 | 0.904 / 0.920 | 0.951 / 0.951 | 0.948 / 0.948 |
| 1/4 | 20% | 0.852 / 0.844 | 0.941 / 0.941 | 0.858 / 0.909 | 0.950 / 0.948 | 0.948 / 0.948 |
| 1/4 | 30% | 0.856 / 0.850 | 0.941 / 0.941 | 0.814 / 0.895 | 0.940 / 0.940 | 0.948 / 0.948 |
| 1/4 | 40% | 0.856 / 0.847 | 0.941 / 0.941 | 0.773 / 0.883 | 0.940 / 0.940 | 0.948 / 0.948 |
| 1/4 | 50% | 0.855 / 0.849 | 0.941 / 0.941 | 0.736 / 0.865 | 0.939 / 0.938 | 0.948 / 0.948 |
| 1/4 | 60% | 0.852 / 0.846 | 0.941 / 0.941 | 0.710 / 0.844 | 0.929 / 0.929 | 0.948 / 0.948 |

## EXP-05 — Gióng hàng khi đảo thứ tự

Sau khi đổi cách đếm tiền nhiệm, điều kiện `multi_reordered` chạy lại trên Colab T4 với `G = 3` và `h = 200`. Giới hạn 200 chỉ tính các cạnh thỏa khoảng cách ở cả hai phía. Strict/lax F1 tăng từ **0,845397 / 0,961793** lên **0,927252 / 0,986164**. Strict F1 khớp bài báo ở ba chữ số thập phân. Lượt chạy dùng cùng dữ liệu, thứ tự đảo và cấu hình gióng hàng. Hai điều kiện một chuỗi dùng kết quả đã có. Cách tác giả đếm tiền nhiệm chưa được xác minh từ mã gốc. [Mục 4.6](https://aclanthology.org/2026.wmt-main.11.pdf#page=9) · [Summary EXP-05](../experiments/outputs/paper/exp05/summary.tsv) · [Summary rerun](../experiments/outputs/paper/t4-runs/paper-exp05-multireordered-rerun-20261228/summary.tsv) · [Notebook đã chạy](../experiments/outputs/paper/t4-runs/paper-exp05-multireordered-rerun-20261228/notebooks/paper-exp05-multireordered-rerun-20261228-executed.ipynb) · [Run manifest](../experiments/outputs/paper/t4-runs/paper-exp05-multireordered-rerun-20261228/run.json)

| Điều kiện | Paper strict F1 | Tái lập strict F1 | Tái lập lax F1 | Δ strict |
| --- | ---: | ---: | ---: | ---: |
| Gióng riêng từng tài liệu | 0,941 | 0,941 | 0,992 | +0,000 |
| Đảo khối đích, một chuỗi | 0,721 | 0,721 | 0,758 | +0,000 |
| Đảo khối đích, nhiều chuỗi | 0,927 | 0,927 | 0,986 | +0,000 |

Lượt đối chứng sau tối ưu ChainAlign cho cùng các cặp gióng hàng và cùng strict/lax F1 ở cả ba điều kiện EXP-05. Điều kiện nhiều chuỗi khớp lượt đã sửa cách đếm tiền nhiệm với 874 cặp dự đoán. [Kết quả đối chứng Colab](../experiments/outputs/paper/optimization-preservation-colab-20261229/results/comparisons/)

## EXP-06 — Runtime theo kích thước đầu vào

Mỗi số là trung vị **5 lượt gióng hàng** sau **4 lượt khởi động**. ChainAlign và Bertalign đã được đo lại ở cả 5 mốc trên cùng một Colab T4, dùng CPU một luồng và tiền tố OPUS thay thế. GPU tạo embedding LaBSE dùng chung ngoài thời gian đo. ChainAlign dùng top-K, độ dài span tích lũy và cosine theo dải chéo. Bertalign dùng Numba, với thời gian biên dịch nằm trong lượt khởi động. Bài báo dùng AMD EPYC 7R13, 8 vCPU và 16 GB RAM. [Mục 4.7 và Hình 4](https://aclanthology.org/2026.wmt-main.11.pdf#page=9) · [Mẫu đo lượt mới](../experiments/outputs/paper/exp06/optimized-full-colab/results/)

| Câu mỗi phía | ChainAlign cũ → mới (s) | Bertalign cũ → mới (s) | SentAlign (s) | Vecalign (s) |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 0.331 → **0.347** | 0.527 → **0.033** | 1.048 | 0.440 |
| 1.000 | 3.299 → **2.874** | 4.805 → **0.317** | 32.663 | 1.203 |
| 5.000 | 39.300 → **19.937** | 42.125 → **3.978** | 752.111 | 5.797 |
| 10.000 | 121.063 → **50.593** | 150.374 → **14.264** | — | 11.998 |
| 14.000 | 261.463 → **82.312** | 253.299 → **26.024** | — | 16.975 |

Vecalign dùng số đo từ lượt v2. SentAlign dùng lượt chạy lại đã tắt timeout. Mốc 10.000 của SentAlign dừng trước mẫu đầu tiên và mốc 14.000 chưa bắt đầu. Các cột cũ và mới đến từ các phiên Colab khác nhau. [Bảng thời gian mới](../experiments/outputs/paper/exp06/timings.tsv)

## Giới hạn dữ liệu

OPUS tái lập có **14.473 / 17.248 câu** nguồn/đích và **13.773 nhóm gold hai phía**. Bảng 5 của bài báo ghi **14.467 / 17.242 câu** và **13.765 nhóm**. Chênh lệch điểm trên OPUS có thể phản ánh cả khác biệt đầu vào. [Đối chiếu dữ liệu](paper_comparison_status.md) · [Đặc tả thực nghiệm](../docs/specs/003-reproduce-paper-experiments/spec.md)
