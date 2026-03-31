#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-yolo11}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found" >&2
  exit 1
fi

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -n "${ENV_NAME}" "python=${PYTHON_VERSION}" -y
fi

conda run -n "${ENV_NAME}" python -m pip install --upgrade pip
conda run -n "${ENV_NAME}" python -m pip install --force-reinstall \
  torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url "${TORCH_INDEX_URL}"
conda run -n "${ENV_NAME}" python -m pip install --upgrade ultralytics wandb
conda run -n "${ENV_NAME}" python -c "import ultralytics, wandb, torch; print('ultralytics', ultralytics.__version__); print('wandb', wandb.__version__); print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('device_count', torch.cuda.device_count())"
