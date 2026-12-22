# Nguồn checkpoint và dữ liệu đối chiếu

## LASER2

Chọn LASER2 NLLB làm encoder của dự án cho cấu hình Vecalign LASER. Bài ChainAlign chưa xác nhận checksum checkpoint đã dùng. Tệp được tải từ nguồn phát hành LASER chính thức và lưu cục bộ trong `experiments/cache/LASER/models/`, bên ngoài Git.

| Tệp | SHA-256 |
| --- | --- |
| `laser2.pt` | `4f82476d54ff92ea13ca74858a741b9ef17d52f0905615ce45ea9621ea7f7cc2` |
| `laser2.spm` | `1f7ef5da4408b94a096ff72d31d90f8ba438b4ab772764eb50c3db5e201fb384` |
| `laser2.cvocab` | `0b72201bc009265a411e1fd0ddd67127b5d55113ad7609428cedbba8599e65f4` |

Nguồn tải là `https://dl.fbaipublicfiles.com/nllb/laser/` với tên tệp trong bảng. Cấu hình `configs/experiments/p0/exp01/vecalign-laser.toml` khóa checksum encoder và tokenizer. Adapter kiểm tra checksum trước khi gọi encoder. Mã `source/` lấy từ LASER revision `d7e2544234c1d2a7076280944bdc2637f98ef3c2` và lưu trong cache. Cần khóa phụ thuộc và chạy encoder thật trước khi nghiệm thu T011. [Nguồn phát hành LASER](https://github.com/facebookresearch/LASER/blob/d7e2544234c1d2a7076280944bdc2637f98ef3c2/nllb/download_models.sh)

## Gold OPUS Books

Bài báo dẫn trang OPUS Books và nói dùng bảy sách có bản gióng hàng cấp câu đã được rà soát. Bài không chỉ ra đường tải riêng cho snapshot gold của bảy sách. Người dùng xác nhận dữ liệu hiện có trong `data/OPUS/de-en.xml` và `data/OPUS/en-es.xml` là bản gold dùng trong dự án. Manifest liệt kê bảy sách được chọn. Số liệu của snapshot chưa trùng Bảng 5, nên giữ chênh lệch đó khi đối chiếu kết quả bài báo. [Bài ChainAlign, mục 4.1](https://aclanthology.org/2026.wmt-main.11.pdf#page=7) · [OPUS Books](https://opus.nlpl.eu/legacy/Books.php)

### Môi trường LASER tách biệt

Tạo hai môi trường Python 3.10 để tránh xung đột `sacremoses`. Encoder dùng `laserembeddings==1.1.2`, `torch==1.13.1+cpu`, `numpy==1.26.4`, `sacremoses==0.0.35`. Tokenizer dùng `sacremoses==0.1.0`, `sentencepiece==0.2.0`. Các đường dẫn Python nằm trong TOML của điều kiện. Cần `PYTHONPATH=src` cho cả hai tiến trình.

```bash
uv venv --python 3.10 experiments/cache/laser-encoder-env
uv venv --python 3.10 experiments/cache/laser-tokenizer-env
uv pip install --python experiments/cache/laser-encoder-env/bin/python --index-url https://download.pytorch.org/whl/cpu 'torch==1.13.1+cpu'
uv pip install --python experiments/cache/laser-encoder-env/bin/python --no-deps -r configs/experiments/environments/laser-encoder-requirements.txt
uv pip install --python experiments/cache/laser-tokenizer-env/bin/python --no-deps -r configs/experiments/environments/laser-tokenizer-requirements.txt
uv pip check --python experiments/cache/laser-encoder-env/bin/python
uv pip check --python experiments/cache/laser-tokenizer-env/bin/python
```

## Phiên bản và cấu hình tham chiếu của dự án

Các revision dưới đây là bản dự án chọn để đối chứng; chưa có bằng chứng chúng là đúng revision của tác giả ChainAlign. Bảng tham số đầy đủ và liên kết đến các dòng nguồn ở [parameters.md](parameters.md). Giá trị hiệu lực phải lấy từ runner ở thời điểm chạy và lưu cùng kết quả; bảng nguồn không thay thế nó.

| Hệ | Revision | Giá trị chính và quy trình |
| --- | --- | --- |
| Bertalign | `681c84f27bb5de0708bb33035abfc0bcac6f5d66` | Đầu vào tách câu; span liên tục 1–4 câu; `max_align=5`, `top_k=3`, `win=5`, `skip=-0.1`, `margin=true`, `len_penalty=true`. Lõi cho phép các bước một phía rỗng. |
| SentAlign | `2c512a8346ad3fa69d5fd80beaa0c8b271397f39` | `paper-2023`, reward sentalign, max concatenations 4, free 2, cutoff 0.4, giới hạn từ 1–110, penalty từ 80 từ là 0.01/từ, anchoring delimiter 4.000.000, gale-church 10.000. Mỗi bước skip là một câu một phía rỗng. |
| Vecalign | `f37262758955133d0c9ef1fdff45eba25842a62c` | `alignment_max_size=4`, percentile 0.2, full-DP 300, sample 20.000, normalize 100, buffer 5, random seed 42; lấy vector PAD từ cùng encoder. Skip là bước xóa một câu. |
| LaBSE | `sentence-transformers/LaBSE@836121a0533e5664b21c7aacc5d22951f2b8b25b` | `configs/chainalign/parallel.toml`: batch 16, 256 token, cắt phải, span nối bằng dấu cách; chuẩn hóa vector. Revision này là lựa chọn dự án. |

**Điểm chưa đồng nhất SentAlign.** Bản tham chiếu `paper-2023` liệt kê tokenizer/model `setu4993/LaBSE`, batch 128 và tối đa 512 token; Runner hiện chuẩn bị vector qua SentenceTransformer LaBSE của dự án, batch 16 và tối đa 256 token, rồi truyền vector sang tiến trình SentAlign riêng; không còn để API SentAlign tự tải encoder. Nguồn SentAlign xem [config.py](https://github.com/steinst/SentAlign/blob/2c512a8346ad3fa69d5fd80beaa0c8b271397f39/src/sentalign/config.py). Đây là lựa chọn thực thi khác mặc định SentAlign 1.0 và chưa được chứng minh trùng cách tác giả ChainAlign chạy. `num_proc` mặc định của API là 1 dù cấu hình CLI mặc định 8. Không được ghi nhãn bit-identical với SentAlign 1.0.

Bộ chấm dự án mô tả và kiểm thử tại `src/paper_experiments/scoring.py`; strict/lax và quy tắc bỏ gold null khỏi mẫu số recall dựa trên [ChainAlign mục 4.2](https://aclanthology.org/2026.wmt-main.11.pdf#page=7). Cách gộp Text+Berg/MAC thành micro và OPUS thành macro là giao thức dự án; mã chấm gốc của ChainAlign chưa được xác minh. DTW toàn lưới dùng skip −0.5 theo cấu hình dự án và mười kiểu span, chưa xác nhận skip tác giả. Môi trường chung được giải quyết từ `uv.lock`; LASER dùng hai lockfile và lệnh phía trên. Các phụ thuộc baseline vẫn cần khóa đầy đủ, đối chứng và xác thực trước khi hoàn tất T002.

## Môi trường tham chiếu tách theo hệ

Khóa cho Python 3.12 Linux tại `configs/experiments/environments/{bertalign,vecalign,sentalign}-requirements.txt` và nguồn giải quyết tương ứng `.in`. Các file này dùng để đối chứng lõi; môi trường chạy encoder LaBSE riêng theo `uv.lock`. Các revision được gắn trực tiếp vào lock Vecalign và SentAlign; checkout Bertalign phải đúng revision bảng trên. Không gộp các môi trường này với LASER.

```bash
uv venv --python 3.12 experiments/cache/bertalign-reference-env
uv pip install --python experiments/cache/bertalign-reference-env/bin/python -r configs/experiments/environments/bertalign-requirements.txt
uv pip check --python experiments/cache/bertalign-reference-env/bin/python

uv venv --python 3.12 experiments/cache/vecalign-reference-env
uv pip install --python experiments/cache/vecalign-reference-env/bin/python -r configs/experiments/environments/vecalign-requirements.txt
uv pip check --python experiments/cache/vecalign-reference-env/bin/python

uv venv --python 3.12 experiments/cache/sentalign-reference-env
uv pip install --python experiments/cache/sentalign-reference-env/bin/python setuptools==80.9.0 wheel==0.45.1 cython==3.0.12 packaging==25.0 numpy==1.26.4
uv pip install --python experiments/cache/sentalign-reference-env/bin/python --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --no-build-isolation -r configs/experiments/environments/sentalign-requirements.txt
uv pip check --python experiments/cache/sentalign-reference-env/bin/python
```

Colab CPU ngày 22-12-2026: `task-tqffb5-1f03`, `task-tqffbr-063b`, `task-tqffg3-c2cc` cài và kiểm tra từng môi trường thành công. Lượt build SentAlign đầu tiên `task-tqffdv-3bb8` thất bại do xung đột phụ thuộc build; lệnh ở trên đã khóa và cài sẵn công cụ build để khắc phục. `uv pip check` chỉ xác minh tương thích phụ thuộc được khai báo; không thay thế đối chứng thuật toán. File lock Vecalign chưa khóa phụ thuộc build tạm của isolated build, vì vậy không khẳng định tái lập bit-for-bit binary.
