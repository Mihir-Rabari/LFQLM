# GPU Batch A: command list (prepared, not run)

Status: not run. No GPU has been provided yet. Before starting, ask the user for the GPU and state the needs below. This follows the GPU working agreement in `ROADMAP.md`.

Experiments: E5 (prefix caching, GPU part), E6 (grammar-constrained decoding, GPU part), E7 (KV cache quantisation), E10 (weight quantisation).

## Needs

- GPU type and VRAM: unknown, ask the user. For sizing: the Q4_K_M GGUF is 2.32 GiB, 16-bit weights are about 8 GB (4.02 B params x 2 bytes). KV cache is 144 KiB per token at 16-bit (see `licenses/MODELS.md`), so 32K tokens is 4.5 GiB and 64K tokens is 9 GiB for one sequence.
- Disk: about 10 GB for the 16-bit HF checkpoint plus the GGUF.
- Network: huggingface.co, pypi.org.
- Check the `errors` field of every JSON report: `lfqlm-bench run` exits non-zero only when every measured run fails. A stream that ends before `[DONE]` now counts as a failed run.
- Bring back: the raw JSON output of each `lfqlm-bench run` (small files) and the server logs, copied into `results/` and summarised in `EXPERIMENT_LOG.md`.

## Prepare on CPU first

- [x] `lfqlm-bench` builds and passes tests (`cargo test`), tested against the mock server and llama.cpp on CPU.
- [x] llama.cpp scripts (`scripts/setup_llama_cpp.sh`, `download_model.sh`, `run_llama_server.sh`).
- [ ] Multi-turn trace file for E5 (20 turns with a stable prefix). `lfqlm-bench` sends a single prompt per run today, so a trace mode must be added first.
- [ ] GBNF grammar for the line format (E6).
- [ ] Needle-in-haystack and trace replay check for E7.

## Commands

The flags below come from memory of the tools and have not been run here. In newer llama.cpp builds `-fa` takes a value (`-fa on`), and the GPU build may use a different tag than the pinned b6000, so check `llama-server --help` first. Check them against the installed versions with `--help` before the session.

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
   ```
3. vLLM prefix caching (E5) and quantisation (E10), one server per variant:
   ```
   .work/venv-vllm/bin/vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8181 --max-model-len 32768 --enable-prefix-caching
   .work/venv-vllm/bin/vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8181 --max-model-len 32768 --quantization fp8
   .work/venv-vllm/bin/vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8181 --max-model-len 32768 --kv-cache-dtype fp8
   ```
   Pass `--model Qwen/Qwen3-4B-Instruct-2507` to `lfqlm-bench run` for vLLM, which checks the model name.
4. Constrained decoding (E6): start the server with a grammar (llama.cpp `--grammar-file`, vLLM structured outputs), then rerun the action-format benchmarks above and compare invalid rate and latency.

## After the session

Log every run in `EXPERIMENT_LOG.md` with hardware (GPU model, VRAM, driver), exact command and engine version. Then release the GPU and plan Batch B on CPU.
