# CLAUDE.md (handoff for Claude Code; same content as AGENTS.md)

## Goal
LFQLM: Lightning Fast Qwen Live Model. Make ~4B models (Qwen3-4B-Instruct-2507 primary, Apache-2.0; Gemma 3 4B secondary, Gemma Terms of Use) very fast, with somewhat larger context and very fast action output (JSON or a faster format), for an agentic product.

## Read first
1. `README.md` for status and layout.
2. `docs/ROADMAP.md` for ranked experiments and the GPU working agreement.
3. `docs/research/action-format.md` and `docs/licenses/MODELS.md`.
4. `.agents/tasks/` for task and feature state (FEAT-001 research docs done, FEAT-002 Rust bench workspace done).

## Layout
See `README.md`. Docs in `docs/`, scripts in `scripts/`, Rust crates in `crates/` (`lfqlm-actions` codecs, `lfqlm-bench` CLI). GPU batch commands in `docs/GPU_BATCH_A.md`.

## Commands
- Token counts: create a venv, `pip install "tokenizers<0.30"` (note: the newest `tokenizers` release on PyPI may not be the Hugging Face API), download the tokenizer JSON from the model repo, run `python3 scripts/count_action_tokens.py <tokenizer.json>`.
- Rust: `cargo build --release`, `cargo test`, `cargo clippy --all-targets`. The sandbox `~/.cargo` is read-only, so set `CARGO_HOME=$PWD/.work/cargo` (crates.io works with that).
- Bench CLI: `target/release/lfqlm-bench {run,actions,mock} --help`. Test without a model: `lfqlm-bench mock &` then `lfqlm-bench run --url http://127.0.0.1:8099`.
- Real model on CPU: `scripts/setup_llama_cpp.sh` (tag tarball, `git clone` of llama.cpp is blocked), `scripts/download_model.sh`, `LLAMA_PORT=8181 scripts/run_llama_server.sh` (port 8080 is occupied in the sandbox). Background processes die when a tool call ends, so start the server and run the benchmark in one script.
- Network in the sandbox: huggingface.co, arxiv.org, pypi.org reachable; no GPU; 8 cores, 30 GB RAM. `/tmp` may not persist between commands, keep working files in a gitignored dir such as `.work/`.

## Rules
- Never fabricate numbers, citations or model facts. Verify papers via arXiv and model facts via Hugging Face or vendor pages. Log every measurement in `docs/EXPERIMENT_LOG.md`.
- Never commit weights or large binaries (`models/`, `*.gguf`, `*.safetensors`, `*.bin` are ignored).
- No em dash characters in any written content.
- Work and commit on `main`. Do not push unless the user asks.
- Keep Gemma-derived artifacts separate from the Apache-2.0 Qwen line (licence note in `docs/licenses/MODELS.md`).
- Use the GPU only in prepared batches: prep on CPU, ask the user for the GPU with a concrete command list, run, log, release, repeat.

## Next steps
1. E2 remainder: run Q8_0 against the Q4_K_M baseline in `docs/EXPERIMENT_LOG.md` (EXP-E2-1).
2. E1 corpus token counts and E3 action accuracy over a varied eval set (EXP-E1b-1 is one prompt only).
3. Add to `lfqlm-bench`: multi-turn trace mode (E5), then E4 and E6 on CPU (GBNF grammar for the line format).
4. Finish the unchecked prep items in `docs/GPU_BATCH_A.md`, then ask the user for the GPU, stating GPU type and VRAM needed.
