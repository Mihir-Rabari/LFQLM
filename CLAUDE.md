# CLAUDE.md (handoff for Claude Code; same content as AGENTS.md)

## Goal
LFQLM: Lightning Fast Qwen Live Model. Make ~4B models (Qwen3-4B-Instruct-2507 primary, Apache-2.0; Gemma 3 4B secondary, Gemma Terms of Use) very fast, with somewhat larger context and very fast action output (JSON or a faster format), for an agentic product.

## Read first
1. `README.md` for status and layout.
2. `docs/ROADMAP.md` for ranked experiments and the GPU working agreement.
3. `docs/research/action-format.md` and `docs/licenses/MODELS.md`.
4. `.agents/tasks/` for task and feature state (FEAT-001 research docs done, FEAT-002 Rust bench workspace).

## Layout
See `README.md`. Docs in `docs/`, scripts in `scripts/`, Rust crates in `crates/` (planned).

## Commands
- Token counts: create a venv, `pip install "tokenizers<0.30"` (note: the newest `tokenizers` release on PyPI may not be the Hugging Face API), download the tokenizer JSON from the model repo, run `python3 scripts/count_action_tokens.py <tokenizer.json>`.
- Rust (once FEAT-002 lands): `cargo build --release`, `cargo test`, `cargo clippy`.
- Network in the sandbox: huggingface.co, arxiv.org, pypi.org reachable; no GPU; 8 cores, 30 GB RAM. `/tmp` may not persist between commands, keep working files in a gitignored dir such as `.work/`.

## Rules
- Never fabricate numbers, citations or model facts. Verify papers via arXiv and model facts via Hugging Face or vendor pages. Log every measurement in `docs/EXPERIMENT_LOG.md`.
- Never commit weights or large binaries (`models/`, `*.gguf`, `*.safetensors`, `*.bin` are ignored).
- No em dash characters in any written content.
- Work and commit on `main`. Do not push unless the user asks.
- Keep Gemma-derived artifacts separate from the Apache-2.0 Qwen line (licence note in `docs/licenses/MODELS.md`).
- Use the GPU only in prepared batches: prep on CPU, ask the user for the GPU with a concrete command list, run, log, release, repeat.

## Next steps
1. FEAT-002: Rust workspace with `crates/lfqlm-bench` (tokens/s, TTFT, ITL; mock backend plus HTTP backend for llama.cpp or vLLM servers) and an action-format crate (verbose JSON, compact JSON, line format, round-trip tests).
2. Run E1 (corpus token counts) and E2 (CPU baseline with llama.cpp) from the roadmap.
3. Prepare GPU Batch A and ask the user for the GPU, stating GPU type and VRAM needed.
