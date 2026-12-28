# Hướng dẫn nghiệm thu P0 trên Colab CPU

Lệnh điều phối và cấu hình ca P0 dưới đây là giao diện cần bàn giao trong đợt triển khai. Chạy nghiệm thu sau khi các task chuẩn bị, triển khai và kiểm tra thành phần trong [tasks.md](tasks.md) đã có bằng chứng.

## Chuẩn bị

1. Chọn runtime CPU. Checkout revision cần nghiệm thu. Với bản chưa commit, đồng bộ đúng các file chạy và lưu SHA commit gốc cùng hàm băm những file bổ sung hoặc thay đổi.
2. Ở thư mục repo, cài môi trường Python 3.12 bằng lệnh bên dưới. Cài các môi trường baseline tham chiếu và chuẩn bị hai encoder theo `baselines.md` sẽ được khóa trong bước triển khai.
3. Chuẩn bị các tệp của ba corpus theo `data/benchmarks/manifest.toml` để kiểm tra đầy đủ danh mục và gold. Các lệnh tích hợp lấy đầu vào nhỏ từ `tests/fixtures/paper_experiments/manifest.toml`.

```bash
python -m pip install uv
uv sync --python 3.12 --locked --no-install-project --extra labse
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p 'test_experiment*.py' -v
```

## Vị trí mã và cấu hình

- `src/paper_experiments/experiments/exp01.py` đến `exp06.py` xác định ma trận điều kiện theo từng thí nghiệm. Runner dùng chung gọi hệ thống qua `systems.py`.
- `src/aligners/chainalign/`, `src/aligners/bertalign/`, `src/aligners/sentalign/`, `src/aligners/vecalign/` và `src/aligners/full_grid_dtw/` chứa các thuật toán. Namespace `aligners` phân biệt các thuật toán nội bộ với package tham chiếu bên ngoài.
- `src/encoders/` chứa LaBSE, LASER và tiến trình riêng cho LASER. `configs/experiments/` chứa TOML, còn `experiments/outputs/paper/` chứa kết quả.

## Chạy sáu kịch bản

Chạy ở thư mục repo. Danh sách TOML trong mỗi thư mục phải tương ứng kịch bản ở [plan.md](plan.md). Lượt lỗi và lượt chạy lại dùng thư mục đầu ra riêng.

```bash
set -euo pipefail
for exp in exp01 exp02 exp03 exp04 exp05 exp06; do
  for config in "configs/experiments/p0/${exp}/"*.toml; do
    condition=$(basename "$config" .toml)
    case_dir=$exp
    manifest=tests/fixtures/paper_experiments/manifest.toml
    if [ "$exp" = exp05 ]; then
      case_dir=exp05-distinct
      manifest=tests/fixtures/paper_experiments/reordered.toml
    fi
    PYTHONPATH=src .venv/bin/python -m paper_experiments run \
      --config "$config" \
      --manifest "$manifest" \
      --output-dir "experiments/outputs/paper/acceptance/${case_dir}/${condition}"
  done
done
```

1. Đối chiếu dự đoán và số đếm, ánh xạ gold, biến thể thực chạy và kết quả runtime với bảng kịch bản P0.
2. Chạy một ca cấu hình hoặc gold sai qua cùng CLI. Xác nhận mã thoát và báo cáo lỗi. Chạy lại một ca xác định rồi so dự đoán chuẩn hóa và điểm với lượt đầu.
3. Chạy ca lỗi EXP-06 riêng ngoài vòng lặp trên. Mô phỏng tiến trình đo dừng sau hai mẫu đã lưu, xác nhận còn đủ hai mẫu, có dòng trạng thái cuối và trung vị để trống. Kiểm tra thêm cách phân biệt timeout, OOM có bằng chứng và tiến trình dừng chỉ có mã thoát hoặc tín hiệu. Xác nhận lần chạy điều kiện kế tiếp vẫn có bản ghi. [Hợp đồng EXP-06](contracts/runner.md#điều-phối-lỗi-exp-06)
4. Lưu lệnh, log và đầu ra vào `reports/paper_experiment_acceptance.md`. Với mỗi ca đối chứng, ghi riêng độ đúng chức năng, mức khớp với mã tham chiếu và mức xác minh cấu hình bài báo.
5. So TOML hiệu lực của cấu hình benchmark cơ sở với bằng chứng P0. Ghi trường được phép đổi và phạm vi của từng biến thí nghiệm. Chỉ chạy ma trận sau khi đạt P0, rồi so lại từng TOML đã mở rộng trước khi chạy nó. [Điều kiện nghiệm thu](plan.md#3-tiêu-chí-đối-chứng-và-quyết-định-đạt-p0)

## Lệnh kiểm tra và tạo ma trận

Chạy từ root của snapshot đã đồng bộ lên Colab. Kiểm tra SHA-256 của archive trước khi giải nén và lưu SHA đó cùng log. Với snapshot chưa commit, lưu thêm `git rev-parse HEAD` để định danh commit gốc. Các lệnh dùng môi trường Python đã chuẩn bị ở trên.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p 'test_experiment_runtime.py' -v
python experiments/check_paper_p0_results.py experiments/outputs/paper/acceptance
python -m paper_experiments effective \
  --config configs/experiments/p0/exp01/chainalign.toml
python -m paper_experiments compare \
  --config configs/experiments/p0/exp01/chainalign.toml \
  --against configs/experiments/exp01/chainalign.toml \
  --allow corpus --allow documents
```

Ca lỗi gold dùng `tests/fixtures/paper_experiments/invalid.toml` thay cho manifest chuẩn và thư mục đầu ra mới. Ca chạy lại dùng cùng TOML và manifest chuẩn, sau đó so `results.json` với lượt trước. Các kiểm thử runtime tự tạo tiến trình dừng sau mẫu đo thứ hai, hết hạn ở bước chuẩn bị hoặc đo, và lỗi cấp phát bộ nhớ có bằng chứng. Chạy runtime tuần tự trong một phiên CPU không có tải song song.

Sau khi có biên bản đạt T035, sinh các TOML cụ thể và chạy từng nhóm. Ví dụ với EXP-01:

```bash
python experiments/prepare_paper_matrix.py configs/experiments/materialized
python -m paper_experiments.matrix \
  --manifest data/chainalign-paper-benchmarks/manifest.toml \
  --output-dir experiments/outputs/paper/exp01 \
  configs/experiments/materialized/exp01/*.toml
```

Kiểm tra `effective_differences.json` cùng ánh xạ bằng chứng T035 trước khi chạy. EXP-06 dùng các tiền tố có kích thước khóa trong `configs/experiments/exp06/inputs.toml`. Các tiền tố ghép sách OPUS theo thứ tự manifest, có cả Đức–Anh và Anh–Tây Ban Nha khi vượt ranh giới nhóm sách. Đây là đầu vào thay thế cho Hình 4.

## Chạy ma trận benchmark đầy đủ và tiếp tục

Notebook `notebooks/paper_benchmarks_colab.ipynb` chạy EXP-04 đến EXP-06 ở chế độ resume trên runtime Colab GPU. Đặt `RUN_ID` cố định cho cùng một lượt, để `CORPORA`, `SYSTEMS` và `ENCODERS` rỗng, và giữ `ALLOW_ENCODE = True`, `ALLOW_GPU_ENCODE = True`. EXP-04/05 dùng cache khớp; mục thiếu cache hoặc có văn bản sau biến đổi sẽ encode lại bằng LaBSE CUDA. EXP-06 encode bằng CUDA trong bước chuẩn bị, còn các lượt alignment được đo trên CPU. `WORKERS = 1` tránh nạp nhiều model đồng thời lên GPU. Ba profile LaBSE/LASER phải trỏ đúng ID trong `CACHE_PROFILES`. Kết quả, plan, trạng thái, TOML CUDA hiệu lực và log sự kiện nằm dưới `RUNS_ROOT / RUN_ID`; chạy lại cùng ID sẽ bỏ qua điều kiện đã có kết quả hợp lệ.

`EXPERIMENTS` chọn nhóm cần chạy riêng khi tiếp tục một phần ma trận:

| Giá trị | Điều kiện | Đầu ra |
| --- | --- | --- |
| `['exp01']` | 5 hệ × 3 corpus | `exp01/summary.tsv` và kết quả từng tài liệu |
| `['exp02']` | A0–A3 × Text+Berg/MAC-Test | `exp02/summary.tsv` |
| `['exp03']` | DTW toàn lưới × 3 corpus | `exp03/summary.tsv` và đường đi |
| `['exp04']` | 5 biến thể × 2 vị trí × 7 mức chèn | `exp04/summary.tsv`, ánh xạ gold và biểu đồ |
| `['exp05']` | ba cấu hình đảo thứ tự | `exp05/summary.tsv` và kết quả theo ID tài liệu |
| `['exp06']` | 4 hệ × 5 kích thước | `exp06/timings.tsv`, mẫu đo và `runtime.svg` |

Các điều kiện EXP-04/05 độc lập và có thể resume bằng worker process. Khi dùng notebook GPU, giữ `WORKERS = 1` để encode miss bằng CUDA lần lượt. Sau khi notebook đã tạo plan cùng thư mục `configs/` trong run root, dispatcher bỏ qua condition đã `ok` và giữ từng status theo identity:

```bash
.venv/bin/python experiments/run_paper_matrix_parallel.py \
  experiments/outputs/paper/exp04-exp06-gpu-20261225 1 exp04 exp05 exp06
```

Lệnh độc lập `run_exp06_colab.py` dưới đây vẫn là đường chạy CPU dùng cho nghiệm thu P0. Khi muốn dùng CUDA để chuẩn bị embedding EXP-06, chạy `exp06` từ notebook GPU ở trên; notebook đo alignment trên CPU:

```bash
uv sync --python 3.13 --locked --no-install-project --extra labse
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python experiments/run_exp06_colab.py \
  data/chainalign-paper-benchmarks/manifest.toml \
  experiments/outputs/paper/exp06
```

Để xác nhận khả năng chạy lại một điều kiện, dùng cùng cell notebook nhưng đặt `EXPERIMENTS = ['exp03']`, `CORPORA = ['textberg']`, `SYSTEMS = ['dtw']`, `MODE = 'resume'` và một `RUN_ID` mới. So `results.json`, dự đoán, strict/lax counts và điểm với `exp03/dtw-textberg` trong lượt đầy đủ.
