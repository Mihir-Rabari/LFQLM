#!/usr/bin/env bash
# Download a GGUF into models/ (gitignored, never commit weights).
# Default: Qwen3-4B-Instruct-2507 Q4_K_M from unsloth (Apache-2.0 per the repo card).
# Usage: scripts/download_model.sh [repo] [file] [sha256]
# Optional 3rd arg or MODEL_SHA256 env: expected sha256. For the default file the
# value recorded in docs/EXPERIMENT_LOG.md (EXP-E2-1) is used. Other files are
# not verified unless a hash is given; the script then prints the hash.
set -euo pipefail
REPO="${1:-unsloth/Qwen3-4B-Instruct-2507-GGUF}"
FILE="${2:-Qwen3-4B-Instruct-2507-Q4_K_M.gguf}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -n "${3:-}" ]; then
  EXPECTED="$3"
elif [ -n "${MODEL_SHA256:-}" ]; then
  EXPECTED="$MODEL_SHA256"
elif [ "$REPO/$FILE" = "unsloth/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_K_M.gguf" ]; then
  EXPECTED=3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
else
  EXPECTED=""
fi
mkdir -p "$ROOT/models"
curl -fL -C - "https://huggingface.co/$REPO/resolve/main/$FILE" -o "$ROOT/models/$FILE"
ls -l "$ROOT/models/$FILE"
ACTUAL="$(sha256sum "$ROOT/models/$FILE" | cut -d' ' -f1)"
if [ -n "$EXPECTED" ] && [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "sha256 mismatch for $FILE: expected $EXPECTED, got $ACTUAL" >&2
  exit 1
fi
echo "sha256 $ACTUAL${EXPECTED:+ (verified)}"
