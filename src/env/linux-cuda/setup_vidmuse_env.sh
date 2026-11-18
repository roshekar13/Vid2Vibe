#!/usr/bin/env bash
# Create the official VidMuse inference environment (Python 3.9, torch 2.1.0 + CUDA 11.8, xformers).
#   bash src/env/linux-cuda/setup_vidmuse_env.sh [ENV_DIR]
# Kept separate from the Vid2Vibe environment: VidMuse pins torch 2.1.0 and audiocraft 1.2.0.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
ENV_DIR="${1:-$HOME/vid2vibe_envs/vidmuse}"

command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg not found (VidMuse needs it)"; exit 1; }

uv venv --python 3.9 "$ENV_DIR"
VIRTUAL_ENV="$ENV_DIR" uv pip sync \
  --extra-index-url https://download.pytorch.org/whl/cu118 --index-strategy unsafe-best-match \
  "$HERE/requirements-vidmuse.lock.txt"

# The vendored VidMuse source must win over the PyPI audiocraft wheel.
PYTHONPATH="$REPO/VidMuse" "$ENV_DIR/bin/python" - <<'PY'
import torch, xformers, decord, audiocraft
from audiocraft.models.vidmuse import VidMuse  # only exists in the VidMuse fork
assert audiocraft.__version__ == "1.2.0a1", f"wrong audiocraft on the path: {audiocraft.__version__} {audiocraft.__file__}"
assert torch.cuda.is_available(), "CUDA is not visible to PyTorch"
print("VidMuse env OK: torch", torch.__version__, "xformers", xformers.__version__, "audiocraft", audiocraft.__file__)
PY
echo "VidMuse environment ready: $ENV_DIR (python: $ENV_DIR/bin/python)"
