#!/usr/bin/env bash
# Start llama-server on 127.0.0.1:${LLAMA_PORT:-8080} with a GGUF from models/.
# Usage: scripts/run_llama_server.sh [model.gguf] [extra llama-server args...]
# GPU: add `-ngl 99`. Context: override with `-c 8192` (last flag wins).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${LLAMA_TAG:-b6000}"
MODEL="${1:-$ROOT/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf}"
shift || true
exec "$ROOT/.work/llama.cpp-$TAG/build/bin/llama-server" -m "$MODEL" --host 127.0.0.1 --port "${LLAMA_PORT:-8080}" -c 4096 "$@"
