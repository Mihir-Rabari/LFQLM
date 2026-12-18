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

### EXP-E2-1: llama.cpp CPU baseline, Qwen3-4B-Instruct-2507 Q4_K_M (Q8_0 comparison is in EXP-E2-2)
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

## CPU experiment batch (E1, E2, E3, E4, E5, E6, E7 dry run, E11)

Common setup for the entries below unless stated: Intel Xeon Platinum 8488C, 8 vCPUs, 30 GB RAM, no GPU, shared VM. llama.cpp tag b6000 CPU build, `-t 8 -np 1`, `-c 4096` (script default), temperature 0. Qwen model: `unsloth/Qwen3-4B-Instruct-2507-GGUF` revision a06e946bb6b655725eafa393f4a9745d460374c9, licence apache-2.0 per the repo card. Bench code: commit ced59a1 (new `trace` and `eval` subcommands and `--grammar-file`). Dates are the sandbox clock, 2026-12-18. Servers were started and stopped inside one script per experiment (`.work/run_exp.sh`, not committed).

### EXP-E1-1: action token counts on a 55-action corpus (Qwen tokenizer)
- Roadmap ID: E1 (Qwen tokenizer only; the Gemma tokenizer is gated on the official repo and was not counted).
- Git commit: 011b2ff (script `scripts/count_action_tokens.py --corpus`).
- Tokenizer: `Qwen/Qwen3-4B-Instruct-2507` `tokenizer.json` (model repo revision cdbee75f17c01a7cc42f958dc650907174af0554, file sha256 aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4), HF `tokenizers` 0.23.3 in a venv.
- Workload: 55 actions written in the script: 15 click, 15 type, 10 navigate, 8 scroll, 7 key. Encoded in the three codec formats as `lfqlm-actions` writes them (no spaces, same key order). Counts exclude the end-of-turn token, so the server-reported `completion_tokens` in other entries is one higher.
- Command: `.work/venv/bin/python scripts/count_action_tokens.py .work/qwen_tokenizer.json --corpus results/exp-e1-1-corpus.json`
- Metrics (tokens per action):

| Format | mean | p95 | max | mean vs verbose JSON |
|---|---|---|---|---|
| verbose JSON | 17.07 | 25.6 | 31 | 1.00x |
| compact JSON | 15.07 | 23.6 | 29 | 0.88x |
| line | 6.71 | 15.6 | 22 | 0.39x |

By verb, mean tokens verbose / compact / line: click 15.9 / 13.9 / 4.9, type 19.5 / 17.5 / 8.6, navigate 20.6 / 18.6 / 11.6, scroll 15.1 / 13.1 / 4.1, key 11.4 / 9.4 / 2.4.
- Raw results file: `results/exp-e1-1-corpus.json`.
- Observations: the line format needs 61% fewer tokens than verbose JSON on this corpus, more than the 50% hypothesis. The saving shrinks for actions with free text or urls (navigate: 44% fewer) because the payload tokens are the same in every format. Compact JSON saves only 12%.
- Conclusion / next step: the hypothesis holds on this corpus. The corpus is hand-written, not from real agent traces.

### EXP-E2-2: Q8_0 against Q4_K_M, same benchmark as EXP-E2-1 (8 threads)
- Roadmap ID: E2.
- Model: Q8_0 file `Qwen3-4B-Instruct-2507-Q8_0.gguf`, 4,280,405,600 bytes (3.99 GiB), sha256 391c1e410fd9f4cf2de2b510273b56a84c19ce18f4fa3bfb3774031dac4ef068 (matches the Hugging Face LFS hash). Q4_K_M is the 2.32 GiB file from EXP-E2-1 (2,497,281,120 bytes), re-run in the same session for a fair comparison.
- Workload and commands: as EXP-E2-1 (one 16-token prompt; free text n=5, line action n=10, verbose JSON action n=10, 1 warmup each): `.work/body_e2.sh` (`lfqlm-bench run --url http://127.0.0.1:8181 ...`).
- Metrics (mean over runs, decode tok/s with min to max):

| Quant | Free text decode tok/s | Free text tokens | Line action total ms | Verbose JSON total ms | TTFT ms (free text) |
|---|---|---|---|---|---|
| Q4_K_M | 11.5 (11.4 to 11.6) | 99 | 520 | 1483 | 88.8 |
| Q8_0 | 9.3 (9.25 to 9.43) | 121 | 633 | 1838 | 106.2 |

Line and verbose JSON actions parsed in 10 of 10 runs for both quants, 6 and 17 completion tokens in both. The free-text answers differ in length (99 vs 121 tokens), so compare tok/s, not total time.
- Raw results files: `results/exp-e2-2-{Q4_K_M,Q8_0}-{free,line,verbose}.json`.
- Observations: Q8_0 has 1.71x the file size of Q4_K_M but decodes only 1.23x slower per token (11.5 vs 9.3 tok/s). If decode were purely bound by weight bytes the ratio would be near 1.7x, so on this CPU it is not simply proportional to weight size (not investigated further; dequantisation cost and other overheads are possible factors). TTFT for a 16-token prompt is 19% higher with Q8_0.
- Conclusion / next step: Q4_K_M is the faster CPU choice. Quality of Q4_K_M against Q8_0 was not measured here; run the E3 eval on Q8_0 if the quality question matters.

### EXP-E3-1: action accuracy per format (Qwen3-4B Q4_K_M, few-shot)
- Roadmap ID: E3.
- Workload: `eval/actions.jsonl`, 40 tasks (18 click, 8 type, 4 navigate, 5 scroll, 5 key) on 7 small page element lists. Same system prompt layout and the same 6 few-shot examples (one chat turn pair each, none overlapping the eval) in every format; only the encoding of the format changes. Exact match is on the parsed action, so an output that does not parse counts as wrong. Single run, temperature 0, `max_tokens` 64.
- Command: `lfqlm-bench eval --url http://127.0.0.1:8181 --action-format <line|compact-json|verbose-json> --max-tokens 64`
- Metrics (n=40, one run per format):

| Format | Parses | Exact match | Mean completion tokens | Mean total latency ms | p95 total latency ms |
|---|---|---|---|---|---|
| line | 97.5% | 95.0% | 6.1 | 778 | 1446 |
| compact JSON | 75.0% | 72.5% | 13.7 | 1498 | 2231 |
| verbose JSON | 87.5% | 85.0% | 16.2 | 1720 | 2384 |

- Raw results files: `results/exp-e3-1-{line,compact-json,verbose-json}.json` (every output and its score).
- Observations: most JSON failures are the same mistake: for plain clicks the model leaves out the `button` field (`{"a":"click","id":2}`), which the codec rejects because the field is required; 10 of 18 click tasks in compact JSON and 5 of 18 in verbose JSON. Two compact outputs also ended with a stray `"`. The line format has one parse failure (`key Page Down`, the key name needs to be one word) and one wrong answer (`click 1 left` for a right-click task). So the scored difference is partly a strictness effect of required fields, and a prompt that states the default button would probably narrow it; that was not tested. n=40 and one run, so differences of one or two tasks are noise.
- Conclusion / next step: the line format was not less accurate than JSON here, and was the fastest. Larger eval and real traces are still needed.

### EXP-E6-1: GBNF grammar for the line format (Qwen3-4B Q4_K_M)
- Roadmap ID: E6 (CPU part).
- Grammar: `grammars/line.gbnf`, passed as the `grammar` request field (`lfqlm-bench eval --grammar-file grammars/line.gbnf`). Stricter than the codec in two places: button and direction are limited to the listed values, numbers to 9 digits.
- Workload and command: as EXP-E3-1 line format with the grammar added, `--max-tokens 64`, one run, n=40.
- Metrics:

| Variant | Parses | Exact match | Mean completion tokens | Mean total latency ms | p95 total latency ms |
|---|---|---|---|---|---|
| unconstrained (EXP-E3-1) | 97.5% | 95.0% | 6.075 | 778 | 1446 |
| grammar | 100% | 97.5% | 6.075 | 792 | 1503 |

- Raw results file: `results/exp-e6-1-line-grammar.json`.
- Observations: the grammar removed the one invalid output (it forced `key PageDown`) and that task became correct. Tokens per action are identical, so there is no saving in decode steps (jump-forward decoding was not tried). Latency was 14 ms (1.8%) higher with the grammar, within the spread of one run. Unconstrained validity was already 97.5%, so there was little to gain on this eval. The grammar did not fix the wrong-button error.
- Conclusion / next step: constrained decoding costs little on CPU and guarantees parseable output. Its GPU cost (XGrammar in vLLM) is in Batch A.

### EXP-E4-1: prompt-lookup speculation with `llama-lookup` (Qwen3-4B Q4_K_M)
- Roadmap ID: E4.
- Software: `llama-lookup` and `llama-cli` built from the b6000 tree (`cmake --build build --target llama-lookup llama-cli`). `llama-server` in b6000 offers draft-model speculation (`-md`) but not prompt lookup, so the CLI example was used.
- Workloads (raw prompts in Qwen chat format, `-n 160 --temp 0 --top-k 1 -t 8`): `traces/lookup-copy.txt` (1493 prompt tokens: a 45-line service log, asked to copy the 5 ERROR lines, so the output repeats prompt text) and `traces/lookup-free.txt` (24 prompt tokens: a short story, no copying).
- Commands: `llama-lookup -m <gguf> -f traces/lookup-<copy|free>.txt -n 160 --temp 0 --top-k 1 --draft-max <1|8|16> --seed 1`, 2 runs each. `--draft-max 1` is the baseline.
- Metrics (decode tok/s, runs 1 and 2):

| Workload | draft-max 1 | draft-max 8 | draft-max 16 |
|---|---|---|---|
| copy | 11.51, 11.50 | 27.64, 27.59 | 26.33, 25.81 |
| free | 11.48, 11.15 | 11.32, 11.21 | 11.12, 10.91 |

Draft acceptance (reported by the tool): copy 90.6% at draft-max 8 and 66.2% at 16; free 0% at both. As a second baseline, `llama-cli` with the copy prompt decoded at 9.53 tok/s (`results/exp-e4-1-llama-cli-baseline.txt`).
- Raw results file: `results/exp-e4-1-lookup.json` (parsed from the tool's stderr), `results/exp-e4-1-llama-cli-baseline.txt`.
- Observations: when the output copies prompt text, prompt lookup gave 2.4x (draft-max 8) and 2.3x (draft-max 16) over the draft-max 1 baseline, which matches the plain decode speed of the server (11.5 tok/s). On free text there was no gain and a loss of up to 2% (within run-to-run spread). The tool prints the draft candidates on stdout, so the generated text was not compared with the baseline. Greedy verification should give the same output, but that was not checked here. The `n_drafted` counter of the draft-max 1 runs (74) looks odd for a baseline and was not investigated; the decode speed matches plain decoding. Only a log-copy task was tried, not a real agent trace.
- Conclusion / next step: promising only for outputs that copy from the prompt (quoting page text, repeating ids and urls). For short action lines the gain is bounded by the few tokens produced. Not available in `llama-server` b6000.

### EXP-E5-1: prefix cache, TTFT per turn on a 20-turn trace (Qwen3-4B Q4_K_M)
- Roadmap ID: E5 (CPU part, llama.cpp prompt cache).
- Workload: `traces/browser-20turn.json`: a ~730-word system prompt (rules) that stays fixed, then 20 user turns, each request carrying the earlier turns and the model's earlier replies. `max_tokens` 16, so replies are short. Prompt grows from 995 to 1770 tokens. Two passes with identical prompts: warm (`cache_prompt: true`) and cold (`cache_prompt: false`, reusing the warm pass replies as history). Server `-c 4096 -np 1`.
- Command: `lfqlm-bench trace --url http://127.0.0.1:8181 --trace traces/browser-20turn.json --max-tokens 16 --output json`
- Metrics (TTFT over turns 2 to 20, n=19 each; turn 1 has no earlier prefix):

| | mean ms | p50 ms | p95 ms | min ms | max ms |
|---|---|---|---|---|---|
| warm cache | 785 | 816 | 945 | 480 | 955 |
| cold (no cache) | 20084 | 19841 | 25843 | 14464 | 26467 |

Mean TTFT ratio cold / warm: 25.6x. Turn 1: 13778 ms warm pass vs 13637 ms cold pass (both process all 995 tokens). The server log shows the warm pass evaluated 29 to 44 new prompt tokens per turn (mean 35.9) and the cold pass the whole prompt (1029 to 1770 tokens, about 72 tokens/s on this CPU).
- Raw results files: `results/exp-e5-1-trace.json` (per turn numbers), `results/exp-e5-1-server-prompt-eval.txt` (server log lines).
- Observations: cold TTFT grows with prompt length at the CPU prefill rate, warm TTFT stays under 1 s. The cache hit count is not in the stream for llama-server b6000, so `cached_tokens` is null in the JSON; the evidence is the server log. One run, one trace. The warm TTFT includes prefill of about 36 new tokens plus the first decode step.
- Conclusion / next step: the hypothesis holds strongly on CPU. Keeping the prefix byte-stable is the main lever for multi-turn agents. The GPU part (vLLM prefix caching) is in Batch A.

### EXP-E7-0: needle-in-a-haystack dry run on CPU (script check, not the E7 measurement)
- Roadmap ID: E7 prep. Software and model as above, KV cache f16, `-c 4096`.
- Command: `python3 scripts/needle.py --url http://127.0.0.1:8181 --lengths 1024,3072 --depths 0.1,0.5,0.9`
- Metrics: 6 of 6 passed. True prompt lengths 774 to 788 and 2218 to 2268 tokens; the 3 depths at each length. Request time was 11 s and 36 s (CPU prefill).
- Raw results file: `results/exp-e7-0-needle-cpu-f16.json`.
- Observations: shows the script works and the model finds a passcode at 2.3K tokens with f16 KV. It says nothing about quantised KV or 32K contexts, which need the GPU.

### EXP-E11-1: Gemma 3 4B it on the same harness (Q4_K_M, CPU)
- Roadmap ID: E11 (E2-style speed and E3-style accuracy; E5 and E6 not run on Gemma).
- Model: `unsloth/gemma-3-4b-it-GGUF` file `gemma-3-4b-it-Q4_K_M.gguf`, repo revision 5a3566e716d80f709ed7b79817eaf7733d2a1fce, sha256 04a43a22e8d2003deda5acc262f68ec1005fa76c735a9962a8c77042a74a7d19, 2.31 GiB (5.12 BPW). Licence: Gemma Terms of Use (see `docs/licenses/MODELS.md`). The official `google/gemma-3-4b-it-qat-q4_0-gguf` repo needs manual approval on HF; this is the ungated third-party mirror (the original `google/gemma-3-4b-it-GGUF` returned an error). The file stays under the gitignored `models/gemma/`, results under `results/gemma/`.
- Commands: as EXP-E2-2 and EXP-E3-1 (`.work/body_gemma.sh`), 8 threads.
- Metrics (Gemma | Qwen Q4_K_M from EXP-E2-2 and EXP-E3-1):

| Metric | Gemma 3 4B | Qwen3-4B-2507 |
|---|---|---|
| Free text decode tok/s | 11.4 | 11.5 |
| TTFT ms (16-token prompt) | 88.0 | 88.8 |
| Line action total ms (completion tokens) | 623 (7) | 520 (6) |
| Verbose JSON action total ms (completion tokens) | 1498 (17) | 1483 (17) |
| Eval exact match, line | 77.5% | 95.0% |
| Eval exact match, compact JSON | 75.0% | 72.5% |
| Eval exact match, verbose JSON | 90.0% | 85.0% |
| Eval parse rate, line / compact / verbose | 85% / 77.5% / 95% | 97.5% / 75% / 87.5% |

- Raw results files: `results/gemma/exp-e11-1-*.json`.
- Observations: raw decode speed is equal to Qwen on this CPU. Line format accuracy is lower on Gemma (77.5%): many outputs drop the button (`click 13`), plus `click 1 contextmenu`, one wrong id and `navigate 44` for a click task. Gemma was best on verbose JSON. Single runs, n=40, so the ranking between formats is weak evidence. Gemma tokenizer token counts (E1) were not run because the official tokenizer is gated.
- Conclusion / next step: the line format advantage in accuracy is not model independent. The Gemma tokenizer counts are open.
