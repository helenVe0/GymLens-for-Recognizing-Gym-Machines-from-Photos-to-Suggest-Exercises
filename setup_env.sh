#!/usr/bin/env bash
# Create .venv (Python 3.12) with everything needed to prepare data and train.
#
#   bash setup_env.sh
#   source .venv/bin/activate
#
# PyTorch build is picked automatically:
#   NVIDIA GPU (nvidia-smi found) -> CUDA 12.8 wheels (needs driver >= 570; required for Blackwell GPUs)
#   macOS                         -> default wheels (Apple-silicon GPU via MPS)
#   anything else                 -> CPU-only wheels
# Override with e.g.  TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash setup_env.sh
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_VERSION=3.12

if [[ -z "${TORCH_INDEX+x}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    TORCH_INDEX=https://download.pytorch.org/whl/cu128
  elif [[ "$(uname)" == "Darwin" ]]; then
    TORCH_INDEX=""
  else
    TORCH_INDEX=https://download.pytorch.org/whl/cpu
  fi
fi
INDEX_ARGS=()
[[ -n "$TORCH_INDEX" ]] && INDEX_ARGS=(--index-url "$TORCH_INDEX")
echo "PyTorch wheels from: ${TORCH_INDEX:-PyPI (default)}"

if command -v uv >/dev/null 2>&1; then
  uv venv --python "$PYTHON_VERSION" .venv
  uv pip install --python .venv/bin/python "torch>=2.7" "torchvision>=0.22" ${INDEX_ARGS[@]+"${INDEX_ARGS[@]}"}
  uv pip install --python .venv/bin/python -r requirements.txt
else
  echo "uv not found, using python3 -m venv + pip (slower)."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install "torch>=2.7" "torchvision>=0.22" ${INDEX_ARGS[@]+"${INDEX_ARGS[@]}"}
  .venv/bin/pip install -r requirements.txt
fi

.venv/bin/python - <<'EOF'
import torch, torchvision, open_clip, sklearn, pillow_heif
print(f"torch {torch.__version__} | torchvision {torchvision.__version__} | "
      f"open_clip {open_clip.__version__} | scikit-learn {sklearn.__version__}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    torch.ones(1, device="cuda").add_(1)  # fails here if the wheel does not support this GPU
elif torch.backends.mps.is_available():
    print("Apple GPU (MPS) available")
else:
    print("No GPU found: training will run on CPU (slow for ResNet-50).")
EOF
echo "Done. Activate with: source .venv/bin/activate"
