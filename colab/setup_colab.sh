#!/usr/bin/env bash
# Set up a Colab (or any Ubuntu + NVIDIA GPU) machine for GPU Batch A.
# Run from the repo root: bash colab/setup_colab.sh [--with-vllm] [--skip-q8]
#   1. Rust toolchain (rustup, into $HOME) and `cargo build --release` of lfqlm-bench
#   2. llama.cpp b6000 built with CUDA for this GPU's architecture
#   3. Qwen3-4B-Instruct-2507 GGUF Q4_K_M (sha256 checked) and Q8_0 (hash printed)
#   4. with --with-vllm: a separate venv .work/venv-vllm with vllm (large download)
# Not run on a real GPU when written. Each step is idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
WITH_VLLM=0
SKIP_Q8=0
for a in "$@"; do
  case "$a" in
    --with-vllm) WITH_VLLM=1 ;;
    --skip-q8) SKIP_Q8=1 ;;
    *) echo "unknown arg $a" >&2; exit 2 ;;
  esac
done

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv

echo "== Rust + lfqlm-bench"
if ! command -v cargo >/dev/null 2>&1 && [ ! -x "$HOME/.cargo/bin/cargo" ]; then
  curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release

echo "== llama.cpp b6000 with CUDA"
if ! command -v nvcc >/dev/null 2>&1; then
  for d in /usr/local/cuda/bin /usr/local/cuda-*/bin; do
    [ -x "$d/nvcc" ] && export PATH="$d:$PATH" && break
  done
fi
command -v nvcc >/dev/null 2>&1 || { echo "nvcc not found: the CUDA toolkit is needed to build llama.cpp" >&2; exit 1; }
CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')"
export LLAMA_CMAKE_ARGS="-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CC"
if [ ! -x .work/llama.cpp-b6000/build/bin/llama-server ]; then
  scripts/setup_llama_cpp.sh b6000
fi

echo "== Models"
scripts/download_model.sh
if [ "$SKIP_Q8" = 0 ]; then
  scripts/download_model.sh unsloth/Qwen3-4B-Instruct-2507-GGUF Qwen3-4B-Instruct-2507-Q8_0.gguf
fi

if [ "$WITH_VLLM" = 1 ]; then
  echo "== vLLM (separate venv, does not touch Colab's torch)"
  [ -d .work/venv-vllm ] || python3 -m venv .work/venv-vllm
  .work/venv-vllm/bin/pip install --upgrade pip
  .work/venv-vllm/bin/pip install vllm
  .work/venv-vllm/bin/python -c "import vllm; print('vllm', vllm.__version__)"
fi
echo "setup done"
