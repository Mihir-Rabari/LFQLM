#!/usr/bin/env bash
# Build llama.cpp (CPU) from a pinned release tarball into .work/llama.cpp-<tag>.
# Uses the GitHub tag tarball because plain `git clone` may be blocked in the sandbox.
# Usage: scripts/setup_llama_cpp.sh [tag]      (default tag below)
# GPU build: set LLAMA_CMAKE_ARGS="-DGGML_CUDA=ON" (needs the CUDA toolkit).
set -euo pipefail
TAG="${1:-b6000}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/.work"
SRC="$WORK/llama.cpp-$TAG"
mkdir -p "$WORK"
if [ ! -d "$SRC" ]; then
  curl -fsSL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$TAG.tar.gz" -o "$WORK/llama-$TAG.tgz"
  # GitHub does not guarantee stable hashes for generated archives, so the hash is printed for the log, not enforced.
  sha256sum "$WORK/llama-$TAG.tgz"
  mkdir -p "$SRC"
  tar -xzf "$WORK/llama-$TAG.tgz" -C "$SRC" --strip-components=1
  rm "$WORK/llama-$TAG.tgz"
fi
# shellcheck disable=SC2086
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF ${LLAMA_CMAKE_ARGS:-}
cmake --build "$SRC/build" --config Release -j "$(nproc)" --target llama-server llama-bench
echo "built: $SRC/build/bin/llama-server"
