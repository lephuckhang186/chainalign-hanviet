#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --quiet uv
fi
uv python install 3.12
uv sync --python 3.12 --locked --no-install-project --extra labse

reference_python=experiments/cache/sentalign-reference-env/bin/python
if [ ! -x "$reference_python" ]; then
  uv venv --python 3.12 experiments/cache/sentalign-reference-env
fi
uv pip install --python "$reference_python" setuptools==80.9.0 wheel==0.45.1 cython==3.0.12 packaging==25.0 numpy==1.26.4
uv pip install --python "$reference_python" --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match --no-build-isolation \
  -r configs/experiments/environments/sentalign-requirements.txt
uv pip check --python "$reference_python"
uv pip check --python .venv/bin/python

printf 'Runner Python: '
.venv/bin/python --version
printf 'Reference Python: '
"$reference_python" --version

PYTHONPATH=src "$reference_python" -m unittest \
  tests.test_experiment_sentalign_core tests.test_experiment_sentalign -v
PYTHONPATH=src "$reference_python" experiments/check_sentalign_search.py
HF_HUB_DISABLE_XET=1 PYTHONPATH=src .venv/bin/python experiments/accept_sentalign_t013.py \
  --output reports/p0-sentalign-t013/acceptance.json
