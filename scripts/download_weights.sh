#!/usr/bin/env bash
# Download model weights before launching, so parallel workers don't all download at once.
#
#   bash scripts/download_weights.sh flux_kontext qwen_edit_2511 bagel_think_on ...
#   bash scripts/download_weights.sh all
#
# FLUX.1 Kontext [dev] is gated: accept its license on the Hugging Face model page,
# then run `hf auth login` once.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
conda_activate pixelprobe-diff
export HF_HUB_ENABLE_HF_TRANSFER=1

NAMES=("$@")
if [[ "${1:-}" == "all" ]]; then
  mapfile -t NAMES < <(python3 -c "from pixelprobe.infer.models import MODELS; print('\n'.join(MODELS))")
fi

for m in "${NAMES[@]}"; do
  python - "$m" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
from pixelprobe.infer.models import get
spec = get(sys.argv[1])
repo = spec["repo"]
if spec["backend"] in ("bagel", "hunyuan3"):
    # These load from a plain folder (HunyuanImage-3.0 needs a name without dots).
    dest = os.path.join(os.environ["PIXELPROBE_WEIGHTS"], repo.split("/")[-1].replace(".", "-"))
    snapshot_download(repo, local_dir=dest)
else:
    dest = snapshot_download(repo)          # into $HF_HOME; diffusers finds it there
print("[weights] {} -> {}".format(sys.argv[1], dest))
PY
done
