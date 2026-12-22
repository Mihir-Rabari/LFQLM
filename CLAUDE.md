# CLAUDE.md (handoff for Claude Code; same content as AGENTS.md)

## Goal
LFQLM: Lightning Fast Qwen Live Model. Make ~4B models (Qwen3-4B-Instruct-2507 primary, Apache-2.0; Gemma 3 4B secondary, Gemma Terms of Use) very fast, with somewhat larger context and very fast action output (JSON or a faster format), for an agentic product.

## Read first
1. `README.md` for status and layout.
2. `docs/ROADMAP.md` for ranked experiments and the GPU working agreement.
3. `docs/research/action-format.md` and `docs/licenses/MODELS.md`.
4. `.agents/tasks/` for task and feature state (FEAT-001 research docs done, FEAT-002 Rust bench workspace done, `task-cpu-experiments` FEAT-001 to FEAT-008 CPU experiments done).

## Layout
See `README.md`. Docs in `docs/`, scripts in `scripts/`, Rust crates in `crates/` (`lfqlm-actions` codecs, `lfqlm-bench` CLI). GPU batch commands in `docs/GPU_BATCH_A.md`, Colab notebook and runner in `colab/` (`python3 colab/make_notebook.py` regenerates the three notebooks; `python3 colab/run_batch_a.py --plan-only --gpu T4` and `--dry-run` work on CPU).

## Commands
- Token counts: create a venv, `pip install "tokenizers<0.30"` (note: the newest `tokenizers` release on PyPI may not be the Hugging Face API), download the tokenizer JSON from the model repo, run `python3 scripts/count_action_tokens.py <tokenizer.json> [--corpus [out.json]]`. The venv used so far is `.work/venv`.
- Rust: `cargo build --release`, `cargo test`, `cargo clippy --all-targets`. The sandbox `~/.cargo` is read-only, so set `CARGO_HOME=$PWD/.work/cargo` (crates.io works with that).
- Bench CLI: `target/release/lfqlm-bench {run,trace,eval,actions,mock} --help` (`trace`: E5 cache replay; `eval`: action accuracy, optional `--grammar-file`). Test without a model: `lfqlm-bench mock &` then `lfqlm-bench run --url http://127.0.0.1:8099`.
- Real model on CPU: `scripts/setup_llama_cpp.sh` (tag tarball, `git clone` of llama.cpp is blocked), `scripts/download_model.sh`, `LLAMA_PORT=8181 scripts/run_llama_server.sh <gguf> -t 8 -np 1` (port 8080 is occupied in the sandbox). Background processes die when a tool call ends, so start the server and run the benchmark in one script.
- Network in the sandbox: huggingface.co, arxiv.org, pypi.org reachable; no GPU; 8 cores, 30 GB RAM. `/tmp` may not persist between commands, keep working files in a gitignored dir such as `.work/`.

## Rules
- Never fabricate numbers, citations or model facts. Verify papers via arXiv and model facts via Hugging Face or vendor pages. Log every measurement in `docs/EXPERIMENT_LOG.md`.
- Never commit weights or large binaries (`models/`, `*.gguf`, `*.safetensors`, `*.bin` are ignored).
- No em dash characters in any written content.
- Work and commit on `main`. Do not push unless the user asks.
- Keep Gemma-derived artifacts separate from the Apache-2.0 Qwen line (licence note in `docs/licenses/MODELS.md`).
- Use the GPU only in prepared batches: prep on CPU, ask the user for the GPU with a concrete command list, run, log, release, repeat.

## Handoff state
- CPU phase done and logged in `docs/EXPERIMENT_LOG.md`: E1, E2 (Q4_K_M and Q8_0), E3 (40 tasks EXP-E3-1, 185 tasks EXP-E3-2), E4 (`llama-lookup`; EXP-E4-2 equal output on a copy prompt, but EXP-E4-3 on four agent prompts shows divergent text on 2 of 4; EXP-E4-4 explains n_drafted 74: `--draft-max 1` is 1-token speculation, the true baseline is `--draft-max 0`), E5 (EXP-E5-2 Qwen, EXP-E5-3 Gemma), E6 (EXP-E6-1, EXP-E6-3 Qwen, EXP-E6-2 Gemma), E7 CPU needle runs at up to 5.9K tokens with f16 and q8_0 KV (EXP-E7-2; the real E7 needs the GPU), E11 (Gemma tokenizer counts in EXP-E1-2; Gemma 3 4B Q4_K_M from the ungated unsloth mirror, kept under `models/gemma/` and `results/gemma/`).
- GPU Batch A ran on a Colab Tesla T4 (2026-12-19, llama.cpp b6000 CUDA, llama.cpp only) and is logged as EXP-BATCHA-1, EXP-E10-1, EXP-E7-3, EXP-E7-4, EXP-E5-4, EXP-E6-4. Headline: Q4_K_M decodes 51.7 tok/s (CPU 11.5), Q8_0 35.2; E5 warm 66 ms against cold 887 ms; needle 27 of 27 at up to 30K tokens for KV f16, q8_0, q4_0; eval exact match f16 98.4%, q8_0 KV 98.4%, q4_0 KV 95.1%, Q8_0 weights 99.5%, grammar 98.9%. Caveats: single runs, three eval result files are copies of one run (runner design), KV memory not recorded, no f16 repeat to separate drift. No vLLM, FP8, AWQ, EAGLE or LoRA run exists yet.
- Raw results are in `results/`. Experiment servers were started by a throwaway script (`.work/run_exp.sh`, not committed): start `llama-server`, wait for `/health`, run the bench, kill the server, all in one tool call.
- `llama-lookup` and `llama-cli` were built with `cmake --build .work/llama.cpp-b6000/build --target llama-lookup llama-cli`; `scripts/setup_llama_cpp.sh` only builds `llama-server` and `llama-bench`.
- `lfqlm-bench` reports `cached_tokens` as `usage.prompt_tokens - timings.prompt_n` because llama-server b6000 does not send `timings.cache_n`.
- `scripts/gen_eval_large.py`, `scripts/gen_lookup_traces.py` regenerate the 185-task eval and the `traces/lookup-agent-*.txt` prompts; `scripts/parse_lookup.py` summarises `llama-lookup` runs. `llama-lookup` needs `-b 4096` for prompts over 2048 tokens.
- Needle script prompt lengths are nominal; true length is about 0.75x.

## Next steps
1. Batch A llama.cpp part: done on the T4. Remaining: the vLLM part (bf16 baseline, prefix cache, FP8 weights and KV, AWQ) needs an L4, A100 or H100 and the same notebook (`python3 colab/run_batch_a.py --only <job>`, `--include-vllm` on a T4 is untested). Optional small T4 batch (Batch A2, notebook `colab/lfqlm_gpu_batch_a2.ipynb`, written and dry-run on CPU, not yet run on a GPU): f16 job last to measure drift, real KV sizes, free VRAM, `scripts/needle2.py`. Log results in `docs/EXPERIMENT_LOG.md` only when they arrive.
2. Open CPU items: prompt lookup on logs of a real agent and with a draft model (`llama-server -md`, small same-tokenizer Qwen3 GGUF), a prompt that states the default button (all JSON failures in EXP-E3-2 are a missing `button`), E3 on Gemma with the 185-task set. Done: E5 and E6 on Gemma, larger eval set (`eval/actions-large.jsonl`).
3. E9 LoRA fine-tune is prepared as `colab/lfqlm_e9_qlora.ipynb` (QLoRA on a free T4; data `scripts/gen_sft_data.py`, checks `scripts/e9_check.py`, `scripts/e9_train.py`, `scripts/e9_eval.py`; CPU-tested with a random tiny model only, GPU parts untested). Run it, then log before/after exact match and prompt tokens. Steps and test status: `docs/COLAB_T4_BATCHES.md`. Colab links: `https://colab.research.google.com/github/Mihir-Rabari/LFQLM/blob/main/colab/lfqlm_gpu_batch_a2.ipynb` and `.../colab/lfqlm_e9_qlora.ipynb`. The remaining line errors are key-name aliases (`Page Down`, `right arrow`) and one wrong id, which a fine-tune or a key list in the prompt can address.
