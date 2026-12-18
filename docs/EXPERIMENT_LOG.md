# Experiment log

Append one entry per experiment run. Only measured values. Copy the template below. Keep raw output files small (no weights, no large binaries) under `results/`.

## Template

```
### EXP-<ID>-<run number>: <title>
- Date (UTC):
- Roadmap ID:
- Git commit of this repo:
- Hardware: (CPU model, cores, RAM / GPU model, VRAM, driver)
- Software: (engine + version/commit, quant, flags)
- Model: (HF id + revision hash, licence)
- Workload: (dataset/trace file, number of prompts, prompt/output lengths)
- Command:
- Metrics: (tokens/s, TTFT ms, ITL ms, action accuracy, memory) with n runs and spread
- Raw results file:
- Observations:
- Conclusion / next step:
```

## Entries

### Pre-experiment measurement (not a model run)
- Date (UTC): 2026-12-18 (sandbox clock). Git commit of this repo: 6aa70ce (added `scripts/count_action_tokens.py` and the table).
- Roadmap ID: E1 (partial, hand-written samples only).
- Hardware: sandbox, no GPU. Software: HF `tokenizers` 0.23.3.
- Tokenizer: Qwen/Qwen3-4B-Instruct-2507 `tokenizer.json`.
- Command: `python3 scripts/count_action_tokens.py <tokenizer.json>`
- Results: see the table in `docs/research/action-format.md` (the 23-token verbose JSON figure there uses spaced JSON; the model in EXP-E1b-1 emitted unspaced JSON, 17 tokens, so the two numbers differ for that reason). Example: `click 42 left` = 5 tokens vs 23 for verbose JSON.
- Conclusion: corpus-level confirmation still required (E1).

### EXP-E2-1: llama.cpp CPU baseline, Qwen3-4B-Instruct-2507 Q4_K_M (Q8_0 not run)
- Date (UTC): 2026-12-18 (sandbox clock).
- Roadmap ID: E2 (Q4_K_M only; the Q8_0 comparison has not been run).
- Git commit of this repo: 2c9bf7b (bench code). Scripts were run from this commit.
- Hardware: Intel Xeon Platinum 8488C, 8 vCPUs, 30 GB RAM, no GPU. AVX2, AVX-512, AMX_INT8 reported by llama.cpp.
- Software: llama.cpp release tag b6000 (`scripts/setup_llama_cpp.sh`, CPU build, OpenMP), `llama-server -c 4096`, temperature 0 sent by the client. The server default was 4 threads; also run with `-t 8`.
- Model: `unsloth/Qwen3-4B-Instruct-2507-GGUF` file `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, HF repo revision a06e946bb6b655725eafa393f4a9745d460374c9, sha256 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597, 2.32 GiB, 4.95 bits per weight, licence apache-2.0 per the repo card. KV cache f16 (576 MiB at 4096 ctx, as printed by the server).
- Workload: one prompt, 16 prompt tokens, chat endpoint, streaming. Free text with `max_tokens` 128; the model stopped itself at 99 tokens. 5 measured runs after 1 warmup.
- Commands (server and client on the same host; the server used port 8181 because 8080 was occupied):
  - `LLAMA_PORT=8181 scripts/run_llama_server.sh models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf -t <4|8>`
  - `lfqlm-bench run --url http://127.0.0.1:8181 -n 5 --warmup 1 --max-tokens 128 --output json`
- Metrics (mean, with min and max in brackets, n=5; decode tok/s = (tokens-1)/(total-TTFT) as in `crates/lfqlm-bench/src/metrics.rs`):

| Threads | TTFT ms | Decode tok/s | Total latency ms |
|---|---|---|---|
| 4 (server default) | 114.0 (92.2 to 139.9) | 11.0 (10.7 to 11.1) | 9056 (8966 to 9275) |
| 8 | 89.0 (80.4 to 98.6) | 11.4 (11.2 to 11.5) | 8669 (8583 to 8876) |

- Raw results files: `results/exp-e2-1-t4.json` and `results/exp-e2-1-t8.json`.
- Observations: decode is about 11 tok/s on this CPU and changes little between 4 and 8 threads, which fits a memory-bandwidth-bound decode (hypothesis, not tested here; a test would compare quantisations or measured bandwidth). The sandbox is a shared VM, so absolute numbers may vary.
- Conclusion / next step: run Q8_0 for the E2 comparison. Real speed targets need the GPU batch.

### EXP-E1b-1: action output latency by format on the real model (Q4_K_M, CPU)
- Date (UTC): 2026-12-18 (sandbox clock).
- Roadmap ID: E1 and E3 (partial: one prompt, validity only, not accuracy).
- Git commit of this repo: 2c9bf7b. Hardware, software and model: same as EXP-E2-1.
- Workload: one prompt per format that shows an example of the format and asks for one click action on element 17. 10 measured runs after 1 warmup, temperature 0. The output must parse with `lfqlm-actions`. Token counts are the server-reported `completion_tokens` (probably includes the end-of-turn token).
- Commands: `lfqlm-bench run --url http://127.0.0.1:8181 -n 10 --warmup 1 --max-tokens 32 --action-format line --output json` and the same with `--max-tokens 64 --action-format verbose-json`.
- Metrics (mean over n=10, shown as 8 threads / 4 threads):

| Format | Output | Completion tokens | Total latency ms | Parse success |
|---|---|---|---|---|
| line | `click 17 left` | 6 | 521 / 600 | 10 of 10 |
| verbose JSON | `{"action":"click","arguments":{"id":17,"button":"left"}}` | 17 | 1488 / 1547 | 10 of 10 |

- Observations: with the same model and settings the line format produced 6 tokens against 17. Total latency was about 2.9x lower at 8 threads (521 ms vs 1488 ms) and 2.6x lower at 4 threads. TTFT was 86 ms (line) and 88 ms (verbose JSON) at 8 threads, so the saving is decode time. This is one task at temperature 0 with an example in the prompt, so it says nothing about accuracy on varied tasks.
- Raw results files: `results/exp-e1b-1-line_t{4,8}.json` and `results/exp-e1b-1-verbose_t{4,8}.json`.
- Conclusion / next step: run E3 with a varied eval set before relying on the line format.

### EXP-A1-1: action codec size and speed (no model)
- Date (UTC): 2026-12-18 (sandbox clock).
- Roadmap ID: supports E1 (bytes only, not tokens).
- Git commit of this repo: 2c9bf7b. Hardware: Intel Xeon Platinum 8488C, 8 vCPUs (one thread used).
- Command: `target/release/lfqlm-bench actions --iters 200000` (release build, the 5 sample actions in `lfqlm_actions::samples()`).
- Metrics (one run):

| Format | mean bytes | vs verbose | decode ns/action | encode ns/action |
|---|---|---|---|---|
| verbose_json | 62.0 | 1.00x | 414 | 475 |
| compact_json | 37.8 | 0.61x | 297 | 217 |
| line | 21.0 | 0.34x | 41 | 65 |

- Raw results file: none (table printed to stdout, reproducible with the command above; timings vary run to run).
- Observations: parsing costs under 0.5 microseconds per action in every format, negligible against the roughly 90 ms per token decode time in EXP-E2-1. The value of the line format is fewer tokens, not parse speed.
