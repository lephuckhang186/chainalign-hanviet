# Quickstart nghiệm thu ba notebook Kaggle

## Chuẩn bị

Notebook mang theo một ZIP nguồn nhúng có byte cố định, được dựng từ các tệp `src/` và checksum hiển thị trong cell đầu. Khi chạy, notebook giải nén snapshot này vào `/kaggle/working/chainalign_source` rồi import từ đó; không cài checkout cục bộ, không dùng lệnh CLI trong repository và không thay PyTorch CUDA. Cấu hình TOML của corpus được nhúng cùng notebook. Mỗi notebook gọi KaggleHub bằng handle chính xác `/versions/6` cho [dataset benchmark riêng tư](https://www.kaggle.com/datasets/nvtd1796/chainalign-paper-benchmarks/versions/6); tài khoản chạy cần quyền đọc dataset. Mỗi báo cáo ghi phiên bản, hash manifest phân phối và hash snapshot gốc.

Chọn GPU cho lượt encode LaBSE. Notebook xác nhận PyTorch CUDA trước khi tải model và ghi phiên bản Python, torch, CUDA, tên GPU, Transformers, Sentence Transformers, model cùng revision `836121a0533e5664b21c7aacc5d22951f2b8b25b`. Nếu cần cài Sentence Transformers còn thiếu, chỉ cài package đó với `--no-deps` sau khi đã xác nhận CUDA, để pip không thay PyTorch.

## Chạy và kiểm chứng

1. Chạy `inspect` ở cả ba notebook. So tổng tài liệu/câu với 7 (991/1,011), 24 (4,799/6,573) và 7 (14,473/17,248). Kiểm checksum, số dòng, ID gold và cache có sẵn toàn corpus. Bộ đếm encode phải bằng 0. Version 6 có gold hợp lệ cho cả 7 cặp OPUS, gồm hai tài liệu từng vướng kiểm tra; full inspect OPUS phải qua strict validation.
2. Chạy `pilot` với Text+Berg `001`, MAC-Test `001` và sách `de-en/Alice_in_wonderland` của OPUS. Pilot chỉ xác minh JSONL/checksum/count/gold của ID đã chọn, sau đó encode tối đa 10 câu đầu mỗi phía. Ghi đúng `n/m`; nhãn `subset-only`, profile cache riêng `pilot-prefix-10`, hai loại span (generic float64, SentAlign float32) và PAD LaBSE có SHA-256. Không diễn giải các artifact như cache toàn tài liệu.
3. Nếu tính F1 cho các prefix, chỉ dùng gold groups nằm hoàn toàn trong cả hai prefix và gắn nhãn `fixture-only`; không dùng kết quả này như benchmark tài liệu đầy đủ. So CPU–GPU trên Text+Berg `001` chỉ khi có thể tạo đối chứng mà không vượt giới hạn prefix.
4. Với `resume`, để `DOCUMENT_IDS_OVERRIDE = None` xử lý toàn corpus hoặc đặt danh sách ID chính xác. Chọn cùng `DEVICE_OVERRIDE` và các profile để khớp cache; CPU, GPU, pilot prefix và full-document có profile ID khác nhau. Mỗi cặp NPZ/JSON chỉ được tính là hit sau khi kiểm ngữ cảnh, khóa, checksum, kích thước, dtype, shape và giá trị hữu hạn. Mục hỏng được cách ly và tính lại; lỗi của một profile được ghi vào báo cáo rồi lượt chạy tiếp tục mục khác.
5. Mặc định `output_root = /kaggle/working/embedding-pilot`; mỗi profile được ghi và đọc lại theo từng tài liệu. Đặt `checkpoint_destination` khi cần một thư mục ghi riêng. Báo cáo `run-resume.json` ghi hit, restore hit, số encode, lỗi, tiến độ tài liệu, đường dẫn checkpoint và checksum. Giới hạn mềm vẫn là 39600 giây; lượt chạy dừng trước encode tiếp theo và giữ các mục đã xác minh.
6. Để tiếp tục ở phiên Kaggle mới, lưu phiên bản notebook cùng output sau một lượt chạy thật. Trong phiên mới, mở **Add Input** rồi chọn **Notebook Output / Kernel Output Files**, gắn output của notebook trước và sao chép đường dẫn mount trong Input pane. Gán thư mục gốc đó cho `RESTORE_ROOT_OVERRIDE`; đây là nguồn đọc chỉ, thường có dạng `/kaggle/input/<tên-output>`. Chạy `resume` với cùng ID hoặc toàn corpus. Notebook chỉ đọc từ `restore_root`, rồi nhập các cặp hợp lệ vào `output_root` mới và xác minh lại.
7. OPUS version 6 giữ strict validation. Gold của `de-en/Kafka_Franz-Verwandlung` và `en-es/Robinson_Crusoe` đã được xác minh theo checksum và full-corpus loader; có thể chạy cả 7 tài liệu, không cần loại hai ID này. Không nới validation.
8. Chạy LASER bằng `PROFILES_OVERRIDE = ["laser"]` và mode `pilot` cho đúng một ID, hoặc mode `resume` với `DOCUMENT_IDS_OVERRIDE` để chạy đủ tài liệu đã chọn. LASER ghi namespace riêng, vector float32 1024 chiều, profile ID có scope/device/checksum và PAD riêng; LaBSE vẫn dùng `generic`/`sentalign` như cũ. Báo cáo phân biệt thiết bị thật của LASER (`cpu`, do worker Vecalign khóa `cpu=True`) với LaBSE CUDA/CPU.

## Provision LASER assets and runtime

Ba notebook gắn sẵn [dataset tài sản LASER riêng tư](https://www.kaggle.com/datasets/nvtd1796/chainalign-laser2-assets) v1 và phiên bản benchmark `6`. Đặt `PROFILES_OVERRIDE = ["laser"]`, chọn `pilot` hoặc `resume` và bật Internet để cell chuẩn bị tự tìm tài sản, cài hai môi trường CPU và điền đường dẫn worker. Tài khoản chạy cần quyền đọc cả hai dataset. Các lượt LaBSE bỏ qua bước này.

Notebook không tải hoặc nhúng checkpoint. LASER được chọn riêng bằng `PROFILES_OVERRIDE`; `None` giữ nguyên profile LaBSE mặc định. Trong cell cấu hình, đặt các override theo đúng đường dẫn hiển thị trong Kaggle Input pane:

```python
PROFILES_OVERRIDE = ["laser"]
LASER_ROOT_OVERRIDE = "/kaggle/input/<authorized-laser-assets>/LASER"
LASER_CHECKPOINT_OVERRIDE = "/kaggle/input/<authorized-laser-assets>/models/laser2.pt"
LASER_TOKENIZER_OVERRIDE = "/kaggle/input/<authorized-laser-assets>/models/laser2.spm"
LASER_PYTHON_OVERRIDE = "/kaggle/working/laser-encoder-env/bin/python"
LASER_TOKENIZER_PYTHON_OVERRIDE = "/kaggle/working/laser-tokenizer-env/bin/python"
```

Provision model assets locally from the locked LASER2 release, then have the owner create and authorize a private Kaggle dataset for those files if a notebook needs them. The notebook must not write assets into `chainalign-paper-benchmarks`; the model asset bundle is attached as its own private input. The mounted tree should contain the LASER source at revision `d7e2544234c1d2a7076280944bdc2637f98ef3c2` under `LASER/source/embed.py`, plus `models/laser2.pt` and `models/laser2.spm`.

```bash
mkdir -p experiments/cache/LASER/models
git clone https://github.com/facebookresearch/LASER.git experiments/cache/LASER
git -C experiments/cache/LASER checkout d7e2544234c1d2a7076280944bdc2637f98ef3c2
curl -L https://dl.fbaipublicfiles.com/nllb/laser/laser2.pt -o experiments/cache/LASER/models/laser2.pt
curl -L https://dl.fbaipublicfiles.com/nllb/laser/laser2.spm -o experiments/cache/LASER/models/laser2.spm
sha256sum experiments/cache/LASER/models/laser2.pt experiments/cache/LASER/models/laser2.spm
```

Accept the files only when `laser2.pt` is `4f82476d54ff92ea13ca74858a741b9ef17d52f0905615ce45ea9621ea7f7cc2` and `laser2.spm` is `1f7ef5da4408b94a096ff72d31d90f8ba438b4ab772764eb50c3db5e201fb384`. Keep the full assets outside Git and outside the benchmark dataset.

The LASER adapter uses two Python 3.10 environments because the tokenizer's `sacremoses` pin conflicts with the encoder pin. The notebook source snapshot includes these locked requirements. The setup cell provisions environments under `/tmp/chainalign-laser-envs` to keep runtime files out of notebook output. The following commands are an alternative for manual provisioning in `/kaggle/working` (Internet is needed for Python/package installation):

```bash
python -m pip install uv
uv python install 3.10
uv venv --python 3.10 /kaggle/working/laser-encoder-env
uv venv --python 3.10 /kaggle/working/laser-tokenizer-env
uv pip install --python /kaggle/working/laser-encoder-env/bin/python --index-url https://download.pytorch.org/whl/cpu 'torch==1.13.1+cpu'
uv pip install --python /kaggle/working/laser-encoder-env/bin/python --no-deps -r /kaggle/working/chainalign_source/configs/experiments/environments/laser-encoder-requirements.txt
uv pip install --python /kaggle/working/laser-tokenizer-env/bin/python --no-deps -r /kaggle/working/chainalign_source/configs/experiments/environments/laser-tokenizer-requirements.txt
uv pip check --python /kaggle/working/laser-encoder-env/bin/python
uv pip check --python /kaggle/working/laser-tokenizer-env/bin/python
```

The worker processes inherit `PYTHONPATH` set to `/kaggle/working/chainalign_source/src` by the notebook source cell. Set both interpreter overrides after provisioning. Before any encode, the notebook checks Python 3.10 and the locked `laserembeddings`, CPU PyTorch, NumPy, SentencePiece and `sacremoses` versions in both workers; it checks both model checksums before calling the adapter. It then verifies dimensions, vector counts, float32 dtype, finite values, cache metadata and PAD checksum. Inspect does not initialize either encoder; when assets or worker environments are absent it reports the LASER profile as unavailable and still completes LaBSE inspection. The 39,600-second soft time limit also applies to LASER; an in-flight LASER subprocess may finish before the next deadline check, then completed entries remain available for resume.

Validation for this implementation used local fixtures and mocked LASER subprocesses. No real LASER asset load, GPU encode, Kaggle notebook execution or live cache parity result has been performed; those checks remain in T025.

Trình tự trên dùng để nghiệm thu sau triển khai. [Hợp đồng cấu hình và đầu ra](contracts/notebook-cache.md)

## Giới hạn thời gian của pilot

Cell cấu hình đặt `TIME_LIMIT_SECONDS = 39600` (11 giờ), tính từ đầu cell cấu hình. Notebook kiểm tra trước khi tải model và trước các lần encode. Lời gọi encoder đã bắt đầu được phép trả về. `pilot` cập nhật `run-pilot.json`; `resume` cập nhật `run-resume.json` sau mỗi profile và tài liệu. Khi đến hạn ở lần kiểm tra kế tiếp, lượt chạy kết thúc bình thường với trạng thái `time_limit_reached` và giữ các tệp đã xác minh trong `/kaggle/working/`.

## Gắn output Kaggle ở phiên sau

Sau lượt chạy thật, lưu notebook version có chứa output. Kaggle cho phép thêm output notebook làm input từ Input pane; các tệp đã gắn xuất hiện dưới `/kaggle/input/` và chỉ đọc ([tài liệu Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)). Chọn **Add Input → Notebook Output / Kernel Output Files**, tìm output của notebook này, thêm nó, rồi dùng biểu tượng sao chép đường dẫn để lấy thư mục chứa cây `textberg/embedding_cache/`, `mac_test/embedding_cache/` hoặc `opus_books/embedding_cache/`. Dán đường dẫn thư mục đó vào `RESTORE_ROOT_OVERRIDE`, đặt `MODE_OVERRIDE = "resume"`, chọn ID nếu cần, và chạy lại. Giữ `output_root` ở `/kaggle/working/embedding-pilot`; không trỏ output/checkpoint vào thư mục input đã gắn.

Nên để dư thời gian cho lời gọi encoder đang chạy và bước Kaggle lưu output. Tính năng đã kiểm bằng đồng hồ giả lập trong `tests/test_kaggle_notebook_modes.py`. Phục hồi tự động của mode resume nằm ở giai đoạn tiếp theo.

## Chạy tiếp từ cache trong dataset benchmark

Tải Output của lượt GPU full-document về local. Gộp thư mục `<corpus>/embedding_cache/` vào bộ tương ứng trong `data/chainalign-paper-benchmarks/`, giữ các mục đã có và giữ nguyên manifest benchmark chứa văn bản/gold. Sau khi cập nhật phiên bản trên cùng slug riêng tư, kiểm tra Input trên Kaggle đang lấy phiên bản mới nhất. Đặt `MODE_OVERRIDE = "resume"` và để trống `RESTORE_ROOT_OVERRIDE`. Notebook tự đọc cache từ dataset. Đặt đường dẫn override riêng nếu muốn đọc từ Output đã gắn thay cho dataset. Chỉ mục đủ checksum và khớp snapshot, văn bản, profile thiết bị và độ dài span mới được dùng lại.
