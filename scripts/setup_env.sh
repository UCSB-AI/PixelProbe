#!/usr/bin/env bash
# Create the conda envs for inference. The models need different library versions, so
# each family gets its own env. Tested with CUDA 12.8 builds of torch 2.8 (also needed
# for Blackwell GPUs; NVIDIA driver >= 570).
#
#   bash scripts/setup_env.sh pixelprobe-diff      # FLUX.1 Kontext, Qwen-Image-Edit, Wan 2.2, VBVR-Wan2.2
#   bash scripts/setup_env.sh pixelprobe-bagel     # BAGEL, thinking off / on (repo code in third_party/Bagel)
#   bash scripts/setup_env.sh pixelprobe-hunyuan3  # HunyuanImage 3.0 Instruct
#   bash scripts/setup_env.sh all
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
TORCH_IDX="https://download.pytorch.org/whl/cu128"

make_env() {  # name python-version
  if conda env list | awk '{print $1}' | grep -qx "$1"; then
    echo "[setup] env $1 exists; updating packages in it"
  else
    conda create -y -n "$1" "python=$2"
  fi
  conda_activate "$1"
  python -m pip install -U pip wheel setuptools
}

setup_diff() {
  make_env pixelprobe-diff 3.11
  pip install torch==2.8.0 torchvision==0.23.0 --index-url "$TORCH_IDX"
  # Qwen-Image-Edit-2511 and Wan 2.2 need a recent diffusers.
  pip install "git+https://github.com/huggingface/diffusers"
  pip install -U transformers accelerate safetensors sentencepiece protobuf ftfy \
      pillow pyyaml numpy sympy imageio imageio-ffmpeg opencv-python-headless \
      huggingface_hub hf_transfer anthropic
}

setup_bagel() {
  make_env pixelprobe-bagel 3.10
  mkdir -p third_party
  [[ -d third_party/Bagel ]] || git clone https://github.com/ByteDance-Seed/Bagel.git third_party/Bagel
  # The BAGEL repo pins torch 2.5.1; torch 2.8 + cu128 works and also supports Blackwell GPUs.
  pip install torch==2.8.0 torchvision==0.23.0 --index-url "$TORCH_IDX"
  grep -v -E '^(torch|torchvision|#?flash_attn)' third_party/Bagel/requirements.txt > third_party/bagel_requirements.txt
  pip install -r third_party/bagel_requirements.txt pyyaml
  # flash-attn is required by BAGEL's model code. pip tries a prebuilt wheel first; if it
  # starts compiling, the build takes 20-60 min (set TORCH_CUDA_ARCH_LIST for your GPU).
  export MAX_JOBS="${MAX_JOBS:-16}"
  # Keep pip's temp dir on the same disk as its cache (avoids "Invalid cross-device link").
  export TMPDIR="$PWD/.tmp_build" && mkdir -p "$TMPDIR"
  pip install flash-attn --no-build-isolation
  python -c "import flash_attn; print('[setup] flash-attn', flash_attn.__version__)"
}

setup_hunyuan3() {
  make_env pixelprobe-hunyuan3 3.12
  mkdir -p third_party
  [[ -d third_party/HunyuanImage-3.0 ]] || \
      git clone https://github.com/Tencent-Hunyuan/HunyuanImage-3.0.git third_party/HunyuanImage-3.0
  pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url "$TORCH_IDX"
  pip install -r third_party/HunyuanImage-3.0/requirements.txt
  pip install pyyaml pillow
  pip install flashinfer-python==0.5.0 || echo "[setup] flashinfer not installed; MoE falls back to eager (slower)"
}

case "${1:?usage: setup_env.sh pixelprobe-diff|pixelprobe-bagel|pixelprobe-hunyuan3|all}" in
  pixelprobe-diff) setup_diff ;;
  pixelprobe-bagel) setup_bagel ;;
  pixelprobe-hunyuan3) setup_hunyuan3 ;;
  all) setup_diff; setup_bagel; setup_hunyuan3 ;;
  *) echo "unknown env $1"; exit 1 ;;
esac

python - <<'PY'
import torch
print("[setup] torch", torch.__version__, "cuda", torch.version.cuda,
      "| GPUs:", torch.cuda.device_count(),
      "| arch:", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)
PY
