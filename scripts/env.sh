# Shared settings for scripts/*.sh. Put weights, the HF cache and outputs on a large disk
# (the seven models need several hundred GB).

export PIXELPROBE_WEIGHTS="${PIXELPROBE_WEIGHTS:-$PWD/weights}"    # BAGEL and HunyuanImage 3.0 weights
export HF_HOME="${HF_HOME:-$PWD/hf_cache}"                          # diffusers models download here
# The HF login token lives in $HF_HOME/token. If you logged in with the default
# HF_HOME (~/.cache/huggingface), reuse that token so gated repos (FLUX) work.
if [[ -z "${HF_TOKEN:-}" && ! -f "$HF_HOME/token" && -f "$HOME/.cache/huggingface/token" ]]; then
  export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
fi
export PIXELPROBE_OUTPUTS="${PIXELPROBE_OUTPUTS:-$PWD/outputs}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

conda_activate() {
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$1"
}
