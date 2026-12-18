# GPU Batch A: command list (prepared, not run)

Status: **ready, not run.** All CPU prep items below are done (checked at the end of the CPU batch, see `EXPERIMENT_LOG.md`). No GPU has been provided yet; ask the user for one and state the needs below. This follows the GPU working agreement in `ROADMAP.md`.

Experiments: E5 (prefix caching, GPU part), E6 (grammar-constrained decoding, GPU part), E7 (KV cache quantisation), E10 (weight quantisation).

## Needs

- GPU type and VRAM: ask the user, but the request is **one NVIDIA GPU with at least 24 GB VRAM** (for example L4, A10G, RTX 3090 or 4090; an A100 or H100 is faster but not needed). Sizing from the numbers in `licenses/MODELS.md`: 16-bit weights are about 8 GB (4.02 B params x 2 bytes), and the 16-bit KV cache is 144 KiB per token, so 32K tokens is 4.5 GiB and 64K tokens is 9 GiB for one sequence. That is about 12.5 GB for 32K and 17 GB for 64K before activations, CUDA context and the engine memory reserve. vLLM reserves a fraction of VRAM (`--gpu-memory-utilization`, default 0.9), so a 16 GB card would fit 32K only barely and not 64K; 24 GB leaves room for 64K with 16-bit KV. These are arithmetic estimates and have not been tried on a GPU. If the user only has 16 GB, run 32K contexts only and skip the fp16 64K case.
- Disk: about 10 GB for the 16-bit HF checkpoint plus the GGUF.
- Network: huggingface.co, pypi.org.
- Check the `errors` field of every JSON report: `lfqlm-bench run` exits non-zero only when every measured run fails. A stream that ends before `[DONE]` now counts as a failed run.
- Bring back: the raw JSON output of each `lfqlm-bench run` (small files) and the server logs, copied into `results/` and summarised in `EXPERIMENT_LOG.md`.

## Prepare on CPU first

- [x] `lfqlm-bench` builds and passes tests (`cargo test`), tested against the mock server and llama.cpp on CPU.
- [x] llama.cpp scripts (`scripts/setup_llama_cpp.sh`, `download_model.sh`, `run_llama_server.sh`).
- [x] Multi-turn trace for E5: `traces/browser-20turn.json` (20 turns, ~1000 token stable prefix). Replay with `lfqlm-bench trace`; measured on CPU in EXP-E5-1. It sends `cache_prompt`, a llama.cpp field, so for vLLM (prefix caching is automatic) run it with the `cache_prompt` pass as the warm pass and compare against a server started without `--enable-prefix-caching`. Unknown fields may be ignored or rejected by vLLM, so check the `errors` field.
- [x] GBNF grammar for the line format (E6): `grammars/line.gbnf`, used on CPU in EXP-E6-1. For vLLM use structured outputs with the same grammar (vLLM accepts a grammar through its structured output options; check the installed version's docs, this was not run).
- [x] Accuracy eval for E6, E7 and E10: `lfqlm-bench eval` on `eval/actions.jsonl` (40 tasks, EXP-E3-1). Run it for each KV cache type and weight quantisation and compare exact match to the f16 result.
- [x] Needle-in-a-haystack check for E7: `scripts/needle.py` (dry run on CPU, EXP-E7-0). Run it at about 9K, 18K and 32K true tokens (the true prompt length is about 0.75 of the nominal `--lengths` value, so use 12000,24000,42000) for each KV type, with `-c` large enough.
- [x] Server flags checked against `llama-server --help` of b6000, see below.

## Commands

Flags were checked against `llama-server --help` of the pinned tag b6000 (CPU build). In b6000 `-fa` is a plain switch with no value; newer llama.cpp builds take `-fa on|off|auto`, so if the GPU build uses a newer tag change that flag and re-read `--help`. Checked in b6000:
- `-fa`, `-ctk TYPE`, `-ctv TYPE` exist; allowed types `f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1`, default f16. A server started on CPU with `-c 2048 -fa -ctk q8_0 -ctv q8_0 --grammar-file grammars/line.gbnf` loaded, served a line action that parsed, and printed a KV buffer of 153 MiB, against 288 MiB for f16 at the same context (144 KiB x 2048 tokens), so q8_0 KV was 0.53x the size. A quantised V cache is expected to need flash attention (not tested without `-fa`).
- `--grammar-file`, `-np`, `--cache-reuse N`, `-ngl`, `-md` (draft model) exist. A later `-c` overrides the script's default `-c 4096` (the log showed n_ctx 2048).
- `llama-server` has no prompt-lookup speculation in b6000 (only `-md`); prompt lookup is the separate `llama-lookup` tool (EXP-E4-1).
- The vLLM commands (`--enable-prefix-caching`, `--quantization fp8`, `--kv-cache-dtype fp8`, `--max-model-len`) are NOT verified here; run `vllm serve --help` on the GPU machine first.

1. Set up the machine (GPU build of llama.cpp, vLLM in a venv):
   ```
   LLAMA_CMAKE_ARGS="-DGGML_CUDA=ON" scripts/setup_llama_cpp.sh
   scripts/download_model.sh
   python3 -m venv .work/venv-vllm && .work/venv-vllm/bin/pip install vllm
   cargo build --release
   ```
2. llama.cpp on GPU. Run the f16 KV baseline, then the quantised KV variant (E7), benchmarking each:
   ```
   LLAMA_PORT=8181 scripts/run_llama_server.sh models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf -ngl 99 -c 32768 -fa
   LLAMA_PORT=8181 scripts/run_llama_server.sh models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf -ngl 99 -c 32768 -fa -ctk q8_0 -ctv q8_0
   target/release/lfqlm-bench run --url http://127.0.0.1:8181 -n 20 --warmup 3 --max-tokens 128 --output json
   target/release/lfqlm-bench run --url http://127.0.0.1:8181 -n 20 --warmup 3 --max-tokens 32 --action-format line --output json
   target/release/lfqlm-bench run --url http://127.0.0.1:8181 -n 20 --warmup 3 --max-tokens 64 --action-format verbose-json --output json
   target/release/lfqlm-bench eval --url http://127.0.0.1:8181 --action-format line --output json
   python3 scripts/needle.py --url http://127.0.0.1:8181 --lengths 12000,24000,42000 --depths 0.1,0.5,0.9 --out results/exp-e7-1-needle.json
   target/release/lfqlm-bench trace --url http://127.0.0.1:8181 --trace traces/browser-20turn.json --output json
   ```
   For the 32K context runs the server flag `-c 32768` is already set above; the `-c 4096` default in `run_llama_server.sh` is overridden.
3. vLLM prefix caching (E5) and quantisation (E10), one server per variant:
   ```
   .work/venv-vllm/bin/vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8181 --max-model-len 32768 --enable-prefix-caching
   .work/venv-vllm/bin/vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8181 --max-model-len 32768 --quantization fp8
   .work/venv-vllm/bin/vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8181 --max-model-len 32768 --kv-cache-dtype fp8
   ```
   Pass `--model Qwen/Qwen3-4B-Instruct-2507` to `lfqlm-bench run` for vLLM, which checks the model name.
4. Constrained decoding (E6): start the server with a grammar (llama.cpp `--grammar-file`, vLLM structured outputs), or pass `--grammar-file grammars/line.gbnf` to `lfqlm-bench eval`, then compare invalid rate and latency with EXP-E6-1 (CPU: 100% valid, 792 ms mean vs 778 ms).

## After the session

Log every run in `EXPERIMENT_LOG.md` with hardware (GPU model, VRAM, driver), exact command and engine version. Then release the GPU and plan Batch B on CPU.
