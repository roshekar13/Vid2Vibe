#!/usr/bin/env bash
# Create the Vid2Vibe training/evaluation environment on a Linux x86_64 GPU machine.
#   bash src/env/linux-cuda/setup_train_env.sh [ENV_DIR]
# Needs: uv (https://docs.astral.sh/uv/), ffmpeg on PATH, an NVIDIA driver supporting CUDA 12.6.
# The lock was resolved on macOS for the Linux target; this script is its first real install test.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(cd "$HERE/../.." && pwd)"
ENV_DIR="${1:-$HOME/vid2vibe_envs/train}"

command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg not found: sudo apt-get install ffmpeg (or conda install -c conda-forge ffmpeg)"; exit 1; }
nvidia-smi >/dev/null 2>&1 || echo "WARNING: nvidia-smi failed; CUDA may be unavailable"

uv venv --python 3.10 "$ENV_DIR"
VIRTUAL_ENV="$ENV_DIR" uv pip sync \
  --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match \
  "$HERE/requirements-train.lock.txt"

"$ENV_DIR/bin/python" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is not visible to PyTorch"
print("torch", torch.__version__, "CUDA", torch.version.cuda, "GPU", torch.cuda.get_device_name(0))
import stable_audio_tools.models.dit, librosa, demucs, transnetv2_pytorch, frechet_audio_distance  # noqa
import imagebind  # noqa  (weights download on first use)
print("imports OK")
PY

cd "$SRC"
"$ENV_DIR/bin/python" -m pytest -q -p no:cacheprovider -rs
echo "Environment ready: $ENV_DIR"
