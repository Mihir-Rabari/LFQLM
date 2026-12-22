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
- Observations: when the output copies prompt text, prompt lookup gave 2.4x (draft-max 8) and 2.3x (draft-max 16) over the draft-max 1 baseline, which matches the plain decode speed of the server (11.5 tok/s). On free text there was no gain and a loss of up to 2% (within run-to-run spread). The generated text was not compared in this entry; see EXP-E4-2 (identical). The `n_drafted` counter of the draft-max 1 runs (74) looks odd for a baseline and was not investigated; the decode speed matches plain decoding. Only a log-copy task was tried, not a real agent trace.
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
- Observations: cold TTFT grows with prompt length at the CPU prefill rate, warm TTFT stays under 1 s. `cached_tokens` is null in this run's JSON because the client read `timings.cache_n`, which b6000 does not send; the evidence here is the server log. EXP-E5-2 re-runs it with the cache hit count in the response. One run, one trace. The warm TTFT includes prefill of about 36 new tokens plus the first decode step.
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
- Observations: raw decode speed is equal to Qwen on this CPU. Line format accuracy is lower on Gemma (77.5%): many outputs drop the button (`click 13`), plus `click 1 contextmenu`, one wrong id and `navigate 44` for a click task. Gemma was best on verbose JSON. Single runs, n=40, so the ranking between formats is weak evidence. Gemma tokenizer counts are in EXP-E1-2.
- Conclusion / next step: the line format advantage in accuracy is not model independent. 

## Follow-up batch (E4 output check, E5 cache counts, E11 tokenizer counts, E7 CPU run)

Same hardware and software as the CPU batch above (8 vCPUs, llama.cpp b6000 CPU build, `-t 8 -np 1`, Qwen3-4B-Instruct-2507 Q4_K_M, temperature 0). Dates are the sandbox clock.

### EXP-E4-2: does prompt lookup change the output text? (llama-lookup, Qwen3-4B Q4_K_M)
- Roadmap ID: E4 (correctness check for EXP-E4-1).
- Method: stdout of the 20 runs in EXP-E4-1 (`traces/lookup-copy.txt` and `traces/lookup-free.txt`, `-n 160`, draft-max 1, 8, 16, 2 runs each), with the tool's ` - draft candidate: token=N` debug lines removed, compared with the draft-max 1 run. Plus a new pair of runs on the copy prompt with `-n 400` so the model ended on its own: draft-max 1 and 8, `--temp 0 --top-k 1 --seed 1`.
- Metrics:
  - free prompt: all 5 other runs are byte-identical to draft-max 1 (816 characters).
  - copy prompt, `-n 160`: the draft-max 1 text is a strict prefix of every draft-max 8 and 16 text. The longer outputs only continue past the 160 token limit, because `llama-lookup` accepts a whole draft batch and can overshoot `-n` (draft-max 8 decoded 166 tokens, draft-max 1 stopped at 160). The text up to the limit is the same.
  - copy prompt, `-n 400`, natural end: both runs decoded 179 tokens and the texts are byte-identical (3517 characters, same sha256). Decode speed 11.62 tok/s (draft-max 1) vs 27.25 tok/s (draft-max 8), 2.35x; acceptance 88.5% at draft-max 8.
- Raw results file: `results/exp-e4-2-output-equality.json` (character counts, equality flags, sha256 of the full-length texts).
- Observations: at temperature 0 the prompt-lookup output equals the baseline output on both prompts, so the 2.4x of EXP-E4-1 is a speed-up at equal output on this log-copy task. The `n_drafted` oddity for draft-max 1 in EXP-E4-1 was not investigated. One prompt for copy and one for free text, one model.
- Conclusion / next step: the speed claim holds for exact-copy outputs. Not tested on real agent traces.

### EXP-E5-2: prefix cache with measured cache hits (20-turn trace, Qwen3-4B Q4_K_M)
- Roadmap ID: E5 (CPU part), repeat of EXP-E5-1 with cache hit counts.
- Git commit of the bench code: d19b436.
- Finding: llama-server b6000 does not send `timings.cache_n`. Its streamed final chunk (with `stream_options.include_usage`) carries `usage.prompt_tokens` (whole prompt) and `timings.prompt_n` (prompt tokens it evaluated). The bench now reports `cached_tokens = prompt_tokens - timings.prompt_n` (and uses `cache_n` if a newer server sends it). Check with a manual request pair: first request `prompt_n` 56 of 56, an identical second request `prompt_n` 1 of 56 (the last token is always re-evaluated). Non-streaming responses carry the same `usage` and `timings` fields.
- Command: `lfqlm-bench trace --url http://127.0.0.1:8181 --trace traces/browser-20turn.json --max-tokens 16 --output json`, `-c 4096`.
- Metrics (turns 2 to 20, n=19):
  - warm pass: `cached_tokens` 1000 to 1736, prompt 1029 to 1770; new (uncached) tokens per turn 29 to 44, mean 35.9; 97.4% of prompt tokens served from the cache. Turn 1: 0 cached of 995.
  - cold pass (`cache_prompt: false`): `cached_tokens` 0 on all 20 turns.
  - TTFT mean ms: warm 809 (p50 888, p95 938, min 496, max 952), cold 20034 (p50 19849, p95 26033, min 13972, max 26283), ratio 24.8x. EXP-E5-1 gave 785 and 20084 (25.6x), so the two runs agree.
- Raw results file: `results/exp-e5-2-trace.json`.
- Observations: the per-turn new-token counts now come from the API response and match what the server log showed in EXP-E5-1 (29 to 44). Warm TTFT includes about 36 tokens of prefill plus the first decode step. One run, one trace.
- Conclusion / next step: cache hits are now measured, not inferred from the log. Not run on Gemma.

### EXP-E1-2: action token counts on the Gemma 3 tokenizer (same 55-action corpus as EXP-E1-1)
- Roadmap ID: E1 / E11.
- Tokenizer: `unsloth/gemma-3-4b-it` `tokenizer.json` (repo revision bf46152c47f5dd20b896357cb51abc4c03b8ee8c, file sha256 4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795, not gated). It is an ungated mirror, not the official `google/gemma-3-4b-it` repo (gated).
- Check against the model: all 165 texts (55 actions x 3 formats) were also tokenized by `llama-server /tokenize` on the Gemma 3 4B Q4_K_M GGUF (`add_special: false`). The token count matched the HF tokenizer on all 165. The BOS token is not counted (the script now passes `add_special_tokens=False`; the Qwen corpus result is unchanged by this).
- Command: `.work/venv/bin/python scripts/count_action_tokens.py .work/gemma_tokenizer.json --corpus results/gemma/exp-e1-2-corpus-gemma.json`
- Metrics (tokens per action; Qwen from EXP-E1-1 in brackets):

| Format | mean | p95 | max | mean vs verbose JSON |
|---|---|---|---|---|
| verbose JSON | 17.58 (17.07) | 25.9 (25.6) | 34 (31) | 1.00x |
| compact JSON | 15.58 (15.07) | 23.9 (23.6) | 32 (29) | 0.886x (0.88x) |
| line | 7.24 (6.71) | 16.3 (15.6) | 25 (22) | 0.412x (0.39x) |

By verb on Gemma, mean tokens verbose / compact / line: click 15.93 / 13.93 / 4.93, type 19.73 / 17.73 / 8.80, navigate 23.20 / 21.20 / 14.20, scroll 15.12 / 13.12 / 4.12, key 11.29 / 9.29 / 2.43.
- Raw results file: `results/gemma/exp-e1-2-corpus-gemma.json`.
- Observations: the line format needs 58.8% fewer tokens than verbose JSON on Gemma, against 60.7% on Qwen. Gemma uses about 0.5 more tokens per action in every format (0.51 verbose, 0.51 compact, 0.53 line), and navigate urls cost 2.6 tokens more. The hypothesis (more than 50% fewer) holds on both tokenizers. Same hand-written corpus, not real traces.
- Conclusion / next step: format choice does not depend on which of the two tokenizers is used.

### EXP-E7-2: needle-in-a-haystack on CPU, f16 against q8_0 KV (limited, NOT the E7 measurement)
- Roadmap ID: E7 (CPU-sized part only). The planned test is 9K to 32K true tokens, 3 depths, on the GPU (`docs/GPU_BATCH_A.md`); that has not been run.
- Setup: `-c 8192`. Variant f16: default KV. Variant q8_0: `-fa -ctk q8_0 -ctv q8_0`. KV buffer printed by the server: 1152 MiB (f16) and 612 MiB (q8_0), 0.53x.
- Command: `python3 scripts/needle.py --url http://127.0.0.1:8181 --lengths 2048,8192 --depths 0.1,0.5,0.9 --timeout 1200 --out results/exp-e7-2-needle-cpu-<f16|q8>.json`
- Metrics: both variants passed 6 of 6 (same needles, true prompt lengths 1521 to 1531 and 5879 to 5896 tokens, depths 0.1, 0.5, 0.9). Request time: f16 22.7 s (about 1.5K tokens) and 127.9 to 130.5 s (about 5.9K); q8_0 33.7 to 34.0 s and 384 to 389 s, so q8_0 KV with `-fa` made CPU prefill 1.5x slower at 1.5K and 3.0x slower at 5.9K tokens.
- Raw results files: `results/exp-e7-2-needle-cpu-f16.json`, `results/exp-e7-2-needle-cpu-q8.json`.
- Observations and limits: 18 requests in total across both variants, one needle type (a short passcode) and one run per cell. Contexts are at most 5.9K true tokens, far below the 32K to 64K that motivates E7. A 100% pass rate at this length gives little power to see a quality loss from KV quantisation. The CPU slow-down comes from the CPU flash-attention path with a quantised cache and says nothing about GPU speed. No accuracy eval (E3) was run with quantised KV.
- Conclusion / next step: q8_0 KV halves KV memory and did not break retrieval at 5.9K tokens on CPU. The real E7 (long context, speed, accuracy) stays in GPU Batch A.

## CPU follow-up 2 (E5 and E6 on Gemma, larger E3 set, E4 on agent prompts, n_drafted explained)

Same hardware and software as the CPU batches above (8 vCPUs, shared VM, llama.cpp b6000 CPU build, `-t 8 -np 1`, `-c 4096`, temperature 0), Qwen3-4B-Instruct-2507 Q4_K_M and Gemma 3 4B it Q4_K_M (files as in EXP-E2-1 and EXP-E11-1). Dates are the sandbox clock, 2026-12-18. Repo commit before these runs: f6ad8b5. The VM load average was about 9 during the runs (our own 8 threads), and latencies drift between sessions (see EXP-E3-2), so compare numbers only within one entry.

### EXP-E6-2: grammar-constrained line format on Gemma 3 4B (40-task eval)
- Roadmap ID: E6 / E11 (CPU part).
- Workload: `eval/actions.jsonl` (40 tasks), line format, `grammars/line.gbnf`, same prompts as EXP-E11-1. Single run.
- Command: `lfqlm-bench eval --url http://127.0.0.1:8181 --action-format line --max-tokens 64 --grammar-file grammars/line.gbnf` (script `.work/body_g56.sh`, Gemma server).
- Metrics (n=40; unconstrained numbers from EXP-E11-1):

| Variant | Parses | Exact match | Mean completion tokens | Mean total ms | p95 total ms |
|---|---|---|---|---|---|
| unconstrained | 85% | 77.5% | 6.15 | 745 | 1429 |
| grammar | 100% | 92.5% | 6.275 | 753 | 1459 |

Exact match by verb (correct / tasks), grammar vs unconstrained: click 16/18 vs 10/18, type 7/8 vs 7/8, navigate 4/4, scroll 5/5, key 5/5.
- Raw results file: `results/gemma/exp-e6-2-eval-line-grammar.json`.
- Observations: the grammar forces a button after the id, which removes the missing-button outputs (`click 13`) that caused most of the Gemma line failures. 6 more tasks became correct, all clicks. The remaining wrong outputs are `click 1 middle` (expected right), `type 10 hunter2` (wrong id) and `navigate 44` for a click task. Decode steps per action are unchanged (6.275 vs 6.15 tokens), latency is 8 ms (1.2%) higher, inside the spread of a single run. n=40 and one run per variant.
- Conclusion / next step: on Gemma, the grammar takes the line format from 77.5% to 92.5% exact, mostly by fixing a missing field that a prompt change might also fix. Qwen is in EXP-E6-1 and EXP-E6-3.

### EXP-E5-3: prefix cache on a 20-turn trace, Gemma 3 4B Q4_K_M
- Roadmap ID: E5 (CPU part) / E11.
- Workload and command: as EXP-E5-2 (`traces/browser-20turn.json`, `--max-tokens 16`, warm pass then cold pass with `cache_prompt: false`), `-c 4096`. The Gemma chat template adds BOS and a different wrapper, so prompt lengths differ (1043 to 1804 tokens).
- Metrics (turns 2 to 20, n=19; Qwen EXP-E5-2 in brackets):
  - warm: TTFT mean 612 ms (809), p50 665 (888), p95 742 (938), min 393 (496), max 750 (952). `cached_tokens` 1049 to 1770 of 1078 to 1804 prompt tokens; new tokens per turn 29 to 44, mean 36.1 (35.9); 97.5% of prompt tokens from cache (97.4%).
  - cold: TTFT mean 16090 ms (20034), p50 16117, p95 20094, min 11649, max 20435; `cached_tokens` 0 on all turns.
  - ratio cold / warm mean: 26.3x (24.8x). Turn 1: 11243 ms warm pass (5 tokens of 1043 cached, from the shared start of the earlier run's prompt), 11254 ms cold pass.
- Raw results file: `results/gemma/exp-e5-3-trace.json`.
- Observations: prefix caching works on Gemma 3 in llama-server b6000 with the same pattern as Qwen: only the 29 to 44 new tokens are evaluated per turn. Absolute TTFTs are lower than Qwen's here because Gemma's prefill ran at about 90 tokens/s against about 72 for Qwen in EXP-E5-1 (mean cold TTFT per prompt token 11.2 ms vs 14.3 ms; the Qwen run may also have been slowed by other load on the shared VM, not checked). Gemma 3 uses sliding-window attention layers, and the cache hits were still full-prefix, so on this build and `-c 4096` the window did not force re-evaluation. One run, one trace, 4096 context only.
- Conclusion / next step: E5 holds on both models on CPU (about 25x to 26x mean TTFT cut over turns 2 to 20).

### EXP-E3-2: larger action eval (185 tasks), Qwen3-4B Q4_K_M, three formats
- Roadmap ID: E3.
- Workload: `eval/actions-large.jsonl`, 185 tasks written by `scripts/gen_eval_large.py` (fixed seed): 102 click (20 of them, 19.6%, use the right or middle button: 13 right, 7 middle; the generator draws them with probability 0.22), 28 type, 27 key, 16 scroll, 12 navigate; 18 page layouts (4 to 5 elements with ids from 7 to 625), 4 to 5 wordings per verb. None of the 6 few-shot examples and none of the 40 original task strings is reused (`eval/actions.jsonl` is unchanged so EXP-E3-1 stays reproducible). Same system prompt and the same 6 few-shot turns as EXP-E3-1. Single run per format.
- Command: `lfqlm-bench eval --url http://127.0.0.1:8181 --eval-file eval/actions-large.jsonl --action-format <line|compact-json|verbose-json> --max-tokens 64` (script `.work/body_e3b.sh`).
- Metrics (n=185; EXP-E3-1 n=40 in brackets):

| Format | Parses | Exact match | Mean completion tokens | Mean total ms | p95 total ms |
|---|---|---|---|---|---|
| line | 98.9% (97.5%) | 97.8% (95.0%) | 7.41 (6.1) | 1361 (778) | 2175 (1446) |
| compact JSON | 70.3% (75.0%) | 69.2% (72.5%) | 14.75 (13.7) | 2083 (1498) | 3083 (2231) |
| verbose JSON | 79.5% (87.5%) | 78.4% (85.0%) | 17.11 (16.2) | 2292 (1720) | 3186 (2384) |

Exact match by verb, correct / tasks (line, compact, verbose): click 101/102, 46/102, 63/102; type 28/28 in all three; navigate 12/12 in all three; scroll 16/16 in all three; key 24/27, 26/27, 26/27.
- Raw results files: `results/exp-e3-2-{line,compact-json,verbose-json}.json`.
- Observations: every JSON parse failure is a click without the `button` field (compact 55 of 102 click tasks, verbose 38 of 102); no other JSON verb failed to parse. The line format missed 4 tasks: 3 key tasks (`type 419 backspace`, `key right arrow`, `key Page Down` instead of `key PageDown`) and one wrong id (`click 422 middle` for `click 421 left`). With n=185 the binomial standard error of the line exact rate is about 1.1 points (95% interval roughly 95.6% to 99.9%), of compact JSON about 3.4 points. The gaps between line and JSON (19 to 29 points) are far outside that, the 2.8-point gap to the 40-task line number is not. Latencies are 1.5x to 1.7x higher than in EXP-E3-1 for the same formats and similar token counts, so the VM was slower in this session (other load, not investigated); token counts are the reliable comparison. Mean completion tokens for the line format rose from 6.1 to 7.4 because this set has more type, key and navigate tasks with longer payloads.
- Conclusion / next step: the earlier result holds on a set 4.6x larger: the line format is both the most accurate and the shortest, and JSON loses on a missing default field rather than on the model's understanding. Testing a prompt that states the default button is still open.

### EXP-E6-3: line grammar on the 185-task set (Qwen3-4B Q4_K_M)
- Roadmap ID: E6.
- Workload and command: as EXP-E3-2 line format with `--grammar-file grammars/line.gbnf`, same server session, single run.
- Metrics (n=185; unconstrained line from EXP-E3-2):

| Variant | Parses | Exact match | Mean completion tokens | Mean total ms | p95 total ms |
|---|---|---|---|---|---|
| unconstrained | 98.9% | 97.8% | 7.41 | 1361 | 2175 |
| grammar | 100% | 98.4% | 7.41 | 1371 | 2224 |

- Raw results file: `results/exp-e6-3-line-grammar-large.json`.
- Observations: the grammar removed both parse failures (181 to 182 exact, 183 to 185 valid; one task changed from wrong to right). Remaining wrong: `type 419 backspace`, `key rightarrow` (grammar allows any single word, the expected value is `ArrowRight`), `click 422 middle`. Tokens per action are identical and latency is 10 ms (0.7%) higher, inside single-run spread. The grammar cannot fix wrong ids or wrong key names.
- Conclusion / next step: constrained decoding costs about nothing on CPU here and guarantees parseable output, but its accuracy effect on Qwen is one task out of 185.

### EXP-E4-3: prompt lookup on multi-turn agent prompts, with a draft-max 0 control
- Roadmap ID: E4.
- Workload: four raw Qwen chat-format prompts generated by `scripts/gen_lookup_traces.py` (system prompt with tool schemas, earlier assistant `<tool_call>` turns, tool results as `<tool_response>` user turns, deterministic content). `traces/lookup-agent-web-answer.txt` (2117 prompt tokens, snapshot of two shop pages, ask for a list with names, prices and links copied from them), `lookup-agent-web-action.txt` (2094, same snapshots, ask to add the cheapest Aero laptop to the cart), `lookup-agent-code-edit.txt` (842, a 55-line Python file, ask for an `edit_file` call), `lookup-agent-api-triage.txt` (1354, a JSON list of 12 issues, ask for a triage list with ids and urls). The content is synthetic but the structure follows real tool-calling transcripts. They are not logs of a real deployed agent.
- Command: `llama-lookup -m models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf -t 8 -c 4096 -b 4096 -f traces/<prompt>.txt -n 300 --temp 0 --top-k 1 --draft-max <0|1|8|16> --seed 1`, 2 runs each (32 runs, `.work/e43.sh`). `-b 4096` is needed because the default batch size 2048 aborts on prompts above 2048 tokens (assertion `n_tokens_all <= n_batch`). `--draft-max 0` is a true no-speculation baseline (no drafts are ever proposed). Parsed with `scripts/parse_lookup.py`.
- Metrics (decode tok/s, mean of 2 runs, speed-up against draft-max 0; run to run spread was under 0.5 tok/s except api-triage draft-max 1, 9.96 to 10.54):

| Prompt | draft-max 0 | draft-max 1 | draft-max 8 | draft-max 16 |
|---|---|---|---|---|
| web-answer (copy names, prices, links) | 8.97 | 9.38 (1.05x) | 14.60 (1.63x) | 13.21 (1.47x) |
| web-action (short tool call after reasoning) | 9.04 | 9.03 (1.00x) | 10.73 (1.19x) | 9.19 (1.02x) |
| code-edit (`edit_file` with copied code) | 10.41 | 11.59 (1.11x) | 16.35 (1.57x) | 13.98 (1.34x) |
| api-triage (ids, titles, urls from JSON) | 9.80 | 10.25 (1.05x) | 14.03 (1.43x) | 13.22 (1.35x) |

Draft acceptance (n_accept / n_drafted) at draft-max 8 / 16: web-answer 196/427 = 45.9% and 204/581 = 35.1%; web-action 105/352 = 29.8% and 107/533 = 20.1%; code-edit 118/271 = 43.5% and 123/422 = 29.1%; api-triage 166/350 = 47.4% and 174/511 = 34.1%.
- Output check against the draft-max 0 text (generated part only, at temperature 0):
  - code-edit and api-triage: identical until the end of the answer; the speculative runs differ only in the last 4 characters after the `-n` limit or end-of-turn (`llama-lookup` verifies whole draft batches and can emit a token or two past the end). For code-edit draft-max 1 equals the baseline except for a trailing newline.
  - web-answer: draft-max 8 and 16 byte-identical (667 characters); draft-max 1 diverged at character 410 and ended earlier (224 tokens vs 282).
  - web-action: all draft-max 1, 8 and 16 runs diverged from the baseline at character 107 (second sentence of the reasoning: "Looking at the results on page 2" instead of "From the second page results"), and the three speculative settings agree with each other except for the end. Both versions end with a valid `browser_click` call, but with different element ids (baseline 51, speculative 50), neither of which was checked against the page.
  - The runs repeat exactly (the two runs per setting have the same hash), so this is deterministic, not run-to-run noise.
- Raw results file: `results/exp-e4-3-agent-traces.json` (per run: tokens, seconds, tok/s, n_drafted, n_accept, equality flags, first differing character).
- Observations: on agent prompts where the answer copies ids, urls and code from the tool results, prompt lookup gave 1.4x to 1.6x at draft-max 8, less than the 2.8x on the log copy prompt of EXP-E4-1, because only part of each answer is copy (the model also writes its own reasoning and markup) and acceptance falls to 30% to 47%. Draft-max 8 beat 16 on every prompt. When the answer is mostly new text (web-action) the gain is 1.19x, and a bare action line of 5 to 10 tokens leaves little to speculate on. Output equality does not hold in general: with a quantised model on this CPU the logits of a multi-token verification batch differ slightly from single-token decoding, and when two candidate tokens are close the greedy choice flips. This was not checked at the logit level; it is the inference from deterministic divergence that appears only with drafting. EXP-E4-2's byte equality was on prompts with a sharp, copy-dominated output.
- Conclusion / next step: prompt lookup is a 1.2x to 1.6x gain on agent turns that quote tool output and about nothing for short actions, and it may change the text of free-form reasoning. Not available in `llama-server` b6000. The draft-model variant (`-md` with a small Qwen3 GGUF) was not run.

### EXP-E4-4: why `n_drafted` was 74 at `--draft-max 1` (EXP-E4-1, EXP-E4-2)
- Roadmap ID: E4 (investigation).
- Source reading (`examples/lookup/lookup.cpp`, `common/ngram-cache.cpp` in b6000): the loop drafts up to `--draft-max` tokens from the n-gram cache after every accepted token (`common_ngram_cache_draft(..., n_draft, ...)`), then verifies the whole draft in one `llama_decode`. `--draft-max 1` therefore means 1 drafted token per step, not "no drafting". `n_drafted` adds `draft.size() - 1` each step. The repeated-text prompt gives n-gram matches nearly every step.
- Controlled run: `llama-lookup` on `traces/lookup-copy.txt`, `-n 160`, `--draft-max 0` (no drafts), 2 runs: n_drafted 0, decode 9.81 and 9.86 tok/s, 160 target runs. Earlier draft-max 1 runs on the same prompt: n_drafted 74, n_accept 72 (97.3%), decode 11.51 and 11.50 tok/s, only 14 single-token target runs in the tool's own `eval time` line (the rest are 2-token batches, which `llama_perf` counts as prompt eval, so the line looks like 14 tokens decoded).
- Results (draft-max 0 / 1 / 8 / 16, tok/s mean of 2): 9.84 / 11.51 / 27.61 / 26.07, so speed-ups over the true baseline are 1.17x / 2.81x / 2.65x. EXP-E4-1 used draft-max 1 as its baseline and reported 2.4x and 2.3x for draft-max 8 and 16; those numbers understated the gain over no speculation. The free-text prompt is not affected: its draft-max 1 runs had n_drafted 3 and 0 accepted, so they were already close to plain decoding (11.48 tok/s).
- Output check on the copy prompt against draft-max 0: identical at draft-max 1; at draft-max 8 and 16 identical up to the `-n 160` limit and different only in the 2 to 8 characters that the final draft batch adds beyond it.
- Raw results file: `results/exp-e4-3-copy-draft0.json`.
- Conclusion: explained. The 74 drafted tokens are real drafts (one per step with a 97% hit rate), not a counter bug. The "baseline" in EXP-E4-1 was a 1-token speculation run that happened to equal the server's decode speed (11.5 tok/s). The server figure itself differs between sessions (here 9.8 for a 1.5K-token context, 9.0 to 10.4 on the agent prompts), so speed-ups are only valid within one run set.

### Note: Colab path for GPU Batch A prepared (not measured)
- A Colab notebook and runner were added under `colab/` (see `docs/GPU_BATCH_A.md`). They were dry-run on CPU against the mock server only. Nothing here is a GPU measurement.

## GPU Batch A on Colab T4 (llama.cpp only: E10 weights, E7 KV, E5, E6)

Common setup for EXP-BATCHA-1 and the five entries after it. Dates are 2026-12-19, 10:19 to 10:36 UTC (run time from `started_unix` and `finished_unix` in the status file; the result commit is ec3baaa, 11:03 UTC). The user ran `colab/lfqlm_gpu_batch_a.ipynb` on Google Colab and the notebook pushed the results to branch `colab-results-20261219-110332`. I did not run anything on the GPU; the numbers below were computed from the raw files in `results/`.
- GPU: Tesla T4, 15360 MiB, compute capability 7.5, driver 580.82.07, CUDA toolkit nvcc 13.0.88 (`cuda_13.0.r13.0/compiler.36424714_0`). Python 3.13.18 on the Colab VM (the VM CPU and RAM are not recorded in the status file).
- Software: llama.cpp tag b6000 built from source with CUDA (arch 75, as reported by the user; the exact commit hash is not recorded in the status file), `llama-server -ngl 99 -fa -np 1`, temperature 0. Repo commit used by the notebook: 70a6b68. Clients: `lfqlm-bench` from that commit.
- Model: Qwen3-4B-Instruct-2507, Q4_K_M and Q8_0 GGUF (files as in EXP-E2-1 and EXP-E2-2).
- Four jobs: `llama-q4-kvf16` (`-c 34816`), `llama-q4-kvq8_0` (`-c 34816 -ctk q8_0 -ctv q8_0`), `llama-q4-kvq4_0` (`-c 34816 -ctk q4_0 -ctv q4_0`), `llama-q8_0-kvf16` (`-c 8192`).
- Limits that apply to every entry: one run of each task, one GPU, one server session per job, llama.cpp only (no vLLM, no FP8, no AWQ, no speculation, no LoRA). The jobs ran in sequence, so GPU clock or thermal drift between jobs is not separable from the variant effect (see EXP-E10-1 and EXP-E7-3).

### EXP-BATCHA-1: run status and integrity check
- Date (UTC): 2026-12-19.
- Roadmap ID: E5, E6, E7, E10 (GPU part).
- Raw results file: `results/exp-batch-a-gpu-status.json`.
- Metrics: 4 of 4 jobs `ok`, 18 of 18 tasks `ok` (job `llama-q4-kvf16`: 8 tasks, `llama-q4-kvq8_0` and `llama-q4-kvq4_0`: bench_line, eval_line and needle each, `llama-q8_0-kvf16`: bench_free, bench_line, bench_verbose, eval_line; the longest task is the needle at 193.5 to 199.9 s). Whole batch 1001 s (16.7 min) wall time from the status timestamps, not counting setup. `errors` is 0 in every bench file, `request_errors` is 0 in every eval file (185 tasks each), and all 27 needle requests returned an answer. The final server log tail of each job shows `truncated = 0` and a normal shutdown. No failed task, no skipped task inside a job, no `.json.failed` file in `results/`. The run plan skipped vLLM on purpose (`capabilities.vllm` false on cc 7.5: "no bf16, no FP8, no FlashAttention-2").
- Observations on the data:
  - Three eval files are byte-identical copies of one measurement (md5 4e8f90a7508bb6f8e3b517fc47e13f9d): `exp-e10-1-llama-Q4_K_M-eval_line.json`, `exp-e7-1-llama-kvf16-eval_line.json` and `exp-e6-3-gpu-llama-nogrammar-eval_line.json`. The runner copies one measurement to every experiment that needs it (`colab/run_batch_a.py`). They are not three independent runs, so their equal accuracy says nothing about run to run repeatability. The same holds for the Q4_K_M `bench_*` files, which serve as both the E10 baseline and the kvf16 baseline (there is no separate `exp-e7-1-llama-kvf16-bench_line.json`).
  - KV buffer sizes are not in the result files (the status file keeps only the last lines of each server log), so no KV memory was measured on the GPU. EXP-E7-3 gives sizes computed from the per-token cost.
  - Real needle prompt lengths were 8.6K, 17.2K and 30.0K tokens (not the nominal 12K, 24K, 42K and not 9K, 18K, 32K). The needle script's nominal length is about 0.7x in true tokens.
  - The `-fa` flag was passed on every job, including the f16 baseline.

### EXP-E10-1: weight quant on GPU, Q4_K_M against Q8_0 (T4, llama.cpp b6000)
- Date (UTC): 2026-12-19.
- Roadmap ID: E10 (GGUF part only; vLLM FP8 and AWQ not run).
- Hardware, software, model: as in the section header. KV f16, `-fa`, `-ngl 99`, `-np 1`. Q4_K_M server `-c 34816`, Q8_0 server `-c 8192`.
- Workload: `lfqlm-bench run` with 3 warmup requests and 20 measured runs per task. Free text: "Write a short paragraph about fast inference.", max_tokens 128. Line action and verbose JSON action: the same prompts as EXP-E2-1, max_tokens 32 and 64.
- Metrics (mean of 20 runs, min to max in brackets; CPU from EXP-E2-2 for comparison; errors 0 in all six files):

| Quant | Free text decode tok/s | Free text TTFT ms | Line action total ms (tokens) | Verbose JSON total ms (tokens) |
|---|---|---|---|---|
| Q4_K_M GPU | 51.70 (49.58 to 53.76) | 22.5 (20.6 to 28.3) | 122.1 (6) | 342.7 (17) |
| Q8_0 GPU | 35.24 (32.76 to 37.65) | 30.8 (27.8 to 35.8) | 160.6 (6) | 444.6 (17) |
| Q4_K_M CPU, 8 threads | 11.5 | 88.8 | 520 | 1483 |
| Q8_0 CPU, 8 threads | 9.3 | 106.2 | 633 | 1838 |

  Decode tok/s for the action prompts: Q4_K_M line 51.36, verbose 50.00; Q8_0 line 38.68, verbose 38.47. Free text completions were 98 tokens (Q4_K_M) and 90 tokens (Q8_0) in every run. `action_ok_rate` is 1.0 for both formats and both quants.
- Ratios (computed): GPU against CPU decode 4.50x for Q4_K_M and 3.79x for Q8_0; TTFT 3.9x lower for Q4_K_M (22.5 vs 88.8 ms) and 3.4x for Q8_0; line action total time 4.26x lower and verbose JSON 4.33x lower (Q4_K_M). Q8_0 against Q4_K_M on the GPU: 1.47x slower decode (35.24 vs 51.70), against 1.23x on the CPU, with a file size ratio of 1.71x.
- Raw results files: `results/exp-e10-1-llama-{Q4_K_M,Q8_0}-{bench_free,bench_line,bench_verbose}.json`.
- Observations: on the T4 the Q8_0 slowdown (1.47x) is closer to the file-size ratio (1.71x) than on the CPU (1.23x). That fits a decode speed that depends more on weight bytes on the GPU, but this was not tested (no profiler run). The CPU numbers come from a different day and VM session (decode drifted from 9.0 to 11.5 tok/s between CPU sessions, see EXP-E4-4), so the GPU/CPU ratios are approximate within about 10%. The prompts are 16 to 60 tokens, so TTFT here is a short-prompt number. A single request carries about 20 ms of fixed overhead before the first token (TTFT 21 to 25 ms for every prompt), and for a 6-token action the TTFT is a fifth of the 122 ms total.
- Conclusion / next step: GGUF Q4_K_M decodes about 4.5x faster on a T4 than on the 8-thread CPU and Q8_0 is 32% lower in tok/s than Q4_K_M. The accuracy side of the Q4_K_M and Q8_0 comparison is in EXP-E7-4. vLLM FP8 and AWQ need another GPU (cc 8.0 or higher) and are untouched.

### EXP-E7-3: needle-in-a-haystack and speed at long context, KV f16, q8_0 and q4_0 (T4)
- Date (UTC): 2026-12-19.
- Roadmap ID: E7.
- Hardware, software, model: as in the section header. Q4_K_M weights, `-fa`, `-c 34816`, `-np 1`; KV variants `f16` (default), `-ctk q8_0 -ctv q8_0` and `-ctk q4_0 -ctv q4_0`.
- Workload: `scripts/needle.py --lengths 12000,24000,42000` with depths 0.1, 0.5 and 0.9: 9 requests per KV type, one passcode per request (the same 9 needles and answers in all three KV types). Each request returns about 8 tokens.
- Metrics, needle: 9 of 9 passed for f16, 9 of 9 for q8_0 and 9 of 9 for q4_0 (`pass_rate` 1.0 in all three files; every answer was the exact expected passcode). True prompt lengths: 8604 to 8667 (nominal 12K), 17123 to 17272 (nominal 24K), 29933 to 30033 (nominal 42K) tokens.
- Metrics, request time in seconds (mean over the 3 depths; per request values are in the files; resolution 0.1 s; time includes prefill and about 8 generated tokens):

| True prompt length | f16 | q8_0 (vs f16) | q4_0 (vs f16) |
|---|---|---|---|
| about 8.6K | 7.10 | 7.33 (+3.2%) | 7.23 (+1.9%) |
| about 17.2K | 17.60 | 17.97 (+2.1%) | 17.93 (+1.9%) |
| about 30.0K | 39.77 | 41.27 (+3.8%) | 41.00 (+3.1%) |

  Prefill rate at 30K from the server log of the q8_0 and q4_0 jobs (last request, 29990 tokens): 738.6 and 742.3 tok/s; decode of the 8 answer tokens at that depth: 13.03 tok/s (q8_0) and 14.27 tok/s (q4_0) (8 tokens, one sample each, no f16 value because the f16 job's log tail ends at a later task). The f16 request times imply about 754 tok/s overall at 30K, 1212 at 8.6K and 982 at 17.2K. For comparison, decode on the short action prompt was 51.4 tok/s (f16), 46.2 (q8_0) and 46.8 (q4_0) (`bench_line`, 20 runs each, same line prompt, errors 0). CPU for reference: prefill about 46 tok/s at 5.9K tokens (EXP-E7-2, f16: 128 to 130 s), so the T4 handled 30K tokens in 40 s, where the CPU rate of about 46 tok/s would imply roughly 11 minutes if it held at 30K (not measured, and CPU speed falls as context grows).
- KV memory (computed, not measured on the GPU): per token 144 KiB at f16 (576 MiB at 4096 context in EXP-E2-1, 1152 MiB at 8192 in EXP-E7-2). q8_0 uses 34 bytes per 32 values (0.531x, matches 612 MiB / 1152 MiB on the CPU in EXP-E7-2) and q4_0 18 bytes per 32 values (0.281x). Per token count used (MiB): at 8.6K tokens 1210 f16, 643 q8_0, 340 q4_0; at 17.2K 2417, 1284, 680; at 30.0K 4223, 2244, 1188. The server allocates the whole `-c 34816` buffer up front: 4896, 2601 and 1377 MiB. The q4_0 values assume the same per-token layout; the real allocation was not read from the log.
- Raw results files: `results/exp-e7-1-llama-kv{f16,q8_0,q4_0}-needle.json`, `results/exp-e7-1-llama-kv{q8_0,q4_0}-bench_line.json`, `results/exp-e10-1-llama-Q4_K_M-bench_line.json` (f16 bench), `results/exp-batch-a-gpu-status.json` (server log tails).
- Observations and limits: the needle test is saturated (27 of 27) and cannot separate the KV types; one needle style (a 9-character passcode), one run per cell, 3 depths, at most 30K tokens (not 64K). A 100% pass rate over 9 cells leaves a one-sided 95% lower bound of about 72% on the true pass rate for each KV type, so this says only that no large failure was seen. KV quantisation slowed the long requests by 2% to 4% and the short decode by about 9% to 10%, but the f16 job ran first and the T4 may have lowered its clocks later (the grammar bench in EXP-E6-4 ran on the f16 server after the f16 bench and also shows 46 tok/s), so the short-decode drop is not attributable to KV quantisation without a repeat in a different order. No VRAM reading (`nvidia-smi`) was taken. That the 15 GB card holds a 34816-token context is shown only by the servers starting and answering all requests (with KV f16 for the f16 job); free VRAM was not recorded.
- Conclusion / next step: on this test and card, q8_0 and q4_0 KV needed 0.53x and 0.28x of the f16 cache memory (computed), passed all 27 needle requests and cost 2% to 4% request time at 8.6K to 30K tokens. The accuracy effect on action tasks is in EXP-E7-4, where q4_0 KV lost 6 tasks. A harder retrieval test (several needles, multi-hop, 64K) and a run of the f16 job again at the end of the session are the open items.

### EXP-E5-4: prefix cache on a 20-turn trace on GPU (Qwen3-4B Q4_K_M, T4)
- Date (UTC): 2026-12-19.
- Roadmap ID: E5 (GPU part, llama.cpp only; the file is named `exp-e5-3-gpu-llama-trace.json` because the runner prefix `exp-e5-3` was fixed before the Gemma CPU entry took EXP-E5-3).
- Workload and command: `lfqlm-bench trace` on `traces/browser-20turn.json`, `--max-tokens 16`, warm pass then cold pass with `cache_prompt: false`, as EXP-E5-2. Server of job `llama-q4-kvf16` (`-c 34816`, KV f16). Prompt lengths 995 to 1770 tokens.
- Metrics (turns 2 to 20, n=19; CPU values from EXP-E5-2 in brackets):
  - warm TTFT: mean 65.7 ms (809), p50 64.9 (888), p95 78.8 (938), min 47.1, max 81.8.
  - cold TTFT: mean 886.7 ms (20034), p50 892.9, p95 1114.8, min 643.4, max 1180.3.
  - ratio cold / warm mean: 13.5x (24.8x on CPU).
  - cache: 97.4% of prompt tokens served from the cache on turns 2 to 20 (97.4% on CPU), mean 35.9 new tokens per turn (35.9). Turn 1: 609.6 ms warm (1 token cached) and 608.5 ms cold (995 tokens).
- Raw results file: `results/exp-e5-3-gpu-llama-trace.json`.
- Observations: cache behaviour is the same as on CPU (same hit share and same 35.9 new tokens per turn). The absolute gain shrinks because the GPU prefills fast: the cold TTFT is already 887 ms (23x lower than on the CPU), and the warm TTFT of 66 ms is 12x lower than on the CPU. About 20 ms of that is fixed request overhead (see EXP-E10-1). One run, one trace, one 4B model, KV f16, no concurrency (`-np 1`), so this says nothing about cache eviction under several sessions.
- Conclusion / next step: prefix caching still pays on a GPU (13.5x TTFT cut here), but a cold start costs under a second instead of 20 s, so on a GPU the cache matters less for the first turn than for the CPU. vLLM prefix caching was not run.

### EXP-E6-4: grammar-constrained line format on GPU (185 tasks, Qwen3-4B Q4_K_M, T4)
- Date (UTC): 2026-12-19.
- Roadmap ID: E6 (GPU part, llama.cpp GBNF; XGrammar in vLLM or SGLang not run; the file prefix is `exp-e6-3-gpu`).
- Workload and command: `lfqlm-bench eval --eval-file eval/actions-large.jsonl --action-format line` with and without `--grammar-file grammars/line.gbnf`, same server as EXP-E5-4 (KV f16), plus `bench_line_grammar` (20 runs, 3 warmup, max_tokens 32). Single run each.
- Metrics (n=185; CPU EXP-E3-2 and EXP-E6-3 in brackets):

| Variant | Parses | Exact match | Mean completion tokens | Mean total ms | p95 total ms | Mean TTFT ms |
|---|---|---|---|---|---|---|
| no grammar GPU | 98.9% (98.9%) | 98.4%, 182 of 185 (97.8%, 181) | 7.39 (7.41) | 198.6 (1361) | 393.7 (2175) | 66.8 |
| grammar GPU | 100% (100%) | 98.9%, 183 of 185 (98.4%, 182) | 7.38 (7.41) | 208.6 (1371) | 400.3 (2224) | 69.0 |

  Short bench prompt (line action, 6 tokens, 20 runs): no grammar 122.1 ms total and 51.36 tok/s; grammar 134.9 ms and 45.83 tok/s (+10.5% total time). Errors 0.
  Wrong or unparseable outputs without grammar: `key right arrow` (expected `key ArrowRight`), `key Page Down` (expected `key PageDown`), `click 422 middle` (expected `click 421 left`). With grammar: `key right` (expected `key ArrowRight`) and the same `click 422 middle`. Only 2 of the 185 outputs differ between the two variants: the grammar fixed `key Page Down` to `key PageDown` and changed `key right arrow` (unparseable) into `key right` (parseable but wrong).
- Raw results files: `results/exp-e6-3-gpu-llama-nogrammar-eval_line.json`, `results/exp-e6-3-gpu-llama-eval_line_grammar.json`, `results/exp-e6-3-gpu-llama-bench_line_grammar.json`.
- Observations: the grammar again gives 100% parseable output and shifts the exact count by one task (182 to 183), which is inside the noise of 185 tasks. The grammar costs 5% of mean total time in the eval (208.6 vs 198.6 ms) and 10.5% on the short bench, against under 1% on CPU. The 10% bench figure shares the drift confound of EXP-E7-3 (same server, but run after other tasks), so the real grammar cost on GPU is between 0 and about 10%; I could not separate them. The no-grammar eval file is a copy of the E10 eval file (EXP-BATCHA-1).
- Conclusion / next step: constrained decoding is still a parse guarantee with at most one task of accuracy gain here. On CPU the grammar was free, on GPU it may cost up to 10% of an action's latency, which is worth a repeat in the reverse order before relying on it.

### EXP-E7-4: action accuracy across KV types and weight quants (185 tasks, T4)
- Date (UTC): 2026-12-19.
- Roadmap ID: E7 (accuracy), E10 (accuracy).
- Workload and command: `lfqlm-bench eval --eval-file eval/actions-large.jsonl --action-format line --max-tokens 64` (no grammar), one run per variant, 185 tasks, `request_errors` 0 everywhere.
- Metrics:

| Variant | Parses | Exact match | click | key | other verbs | Mean total ms | Mean TTFT ms |
|---|---|---|---|---|---|---|---|
| Q4_K_M, KV f16 | 183 (98.9%) | 182 (98.4%) | 101/102 | 25/27 | 56/56 | 198.6 | 66.8 |
| Q4_K_M, KV q8_0 | 183 (98.9%) | 182 (98.4%) | 101/102 | 25/27 | 56/56 | 215.7 | 70.7 |
| Q4_K_M, KV q4_0 | 181 (97.8%) | 176 (95.1%) | 98/102 | 22/27 | 56/56 | 212.7 | 70.3 |
| Q8_0, KV f16 | 184 (99.5%) | 184 (99.5%) | 102/102 | 26/27 | 56/56 | 239.4 | 70.8 |
| (CPU Q4_K_M, KV f16, EXP-E3-2) | 183 | 181 (97.8%) | 101/102 | 24/27 | 56/56 | 1361 | - |

  Output differences against Q4_K_M f16 (outputs compared as strings): KV q8_0 differs on 0 of 185 tasks (all 185 outputs identical). KV q4_0 differs on 8 tasks: it broke `click 624 left` and `click 622 left` (missing button), a `key Backspace` task (answered `type 419 ""`), `click 336 left` (id 338), `key ArrowLeft` (answered `key left arrow`), and changed two already wrong outputs (`key right arrow` to `key right`, `click 422 middle` to `click 422 left`, still wrong), and turned the correct `key ArrowRight` into `key right`, net 6 more wrong tasks (9 wrong against 3). Q8_0 differs on 2 tasks, both fixed: `click 422 middle` became the correct `click 421 left` and `key right arrow` became `key ArrowRight`. The `key Page Down` task stays wrong in all variants except the grammar run.
  Wilson 95% interval of the exact rate for n=185: Q4_K_M f16 95.3% to 99.4%, q4_0 KV 91.0% to 97.4%.
- Raw results files: `results/exp-e10-1-llama-{Q4_K_M,Q8_0}-eval_line.json`, `results/exp-e7-1-llama-kv{f16,q8_0,q4_0}-eval_line.json`, `results/exp-e6-3-gpu-llama-nogrammar-eval_line.json`.
- Observations: q8_0 KV changed no output on 185 tasks, so on this eval it is not distinguishable from f16. q4_0 KV lost 3.2 points (6 tasks); the interval overlaps with the f16 one, so n=185 and one run cannot confirm it, but the wrong outputs include new failure types (missing button, wrong verb, wrong id), not only the key-name aliases that Q4_K_M already got wrong. Q8_0 weights gained 2 tasks (3 errors down to 1), which is inside the noise of a single run. The CPU run of the same weights, same eval and same prompts scored 181 and the GPU run 182 (the CPU answered `type 419 backspace` for the Backspace task, the GPU `key Backspace`; the other 184 outputs are identical), so CPU and GPU numerics are not bit-identical and one task of difference is the cross-device noise floor. The three f16 files are one measurement (EXP-BATCHA-1), so run to run repeatability on the GPU was not tested.
- Conclusion / next step: for action accuracy, KV q8_0 is free on this set and KV q4_0 is not (95.1% against 98.4%); Q8_0 weights are at most 1.1 points better than Q4_K_M and 32% slower. The remaining errors are key-name aliases (`Page Down`, `right arrow`), which a prompt or the E9 fine-tune can address.

### EXP-E9-0: prompt length of the three E9 prompts (CPU, no model)
- Date (UTC): 2026-12-20.
- Roadmap ID: E9 (preparation only; no fine-tune has run).
- Command: `python3 scripts/e9_check.py --tokenizer .work/qwen_tokenizer.json` (Qwen3 tokenizer, Qwen chat framing built by hand, 185 tasks of `eval/actions-large.jsonl`).
- Metrics: mean prompt tokens per task: few-shot (what `lfqlm-bench eval` sends) 398.3, zero-shot 144.3, short prompt for the fine-tuned model 60.3. Difference few-shot to short: 338.0 tokens (84.9%).
- Observations: this is the ceiling of the E9 prompt saving. Whether the tuned model keeps the 98.4% exact match with the short prompt is not measured; the notebook `colab/lfqlm_e9_qlora.ipynb` does that on a T4.
