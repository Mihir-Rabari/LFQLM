#!/usr/bin/env bash
# Download a GGUF into models/ (gitignored, never commit weights).
# Default: Qwen3-4B-Instruct-2507 Q4_K_M from unsloth (Apache-2.0 per the repo card).
# Usage: scripts/download_model.sh [repo] [file]
set -euo pipefail
REPO="${1:-unsloth/Qwen3-4B-Instruct-2507-GGUF}"
FILE="${2:-Qwen3-4B-Instruct-2507-Q4_K_M.gguf}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/models"
curl -fL -C - "https://huggingface.co/$REPO/resolve/main/$FILE" -o "$ROOT/models/$FILE"
ls -l "$ROOT/models/$FILE"
