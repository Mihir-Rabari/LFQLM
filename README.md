# LFQLM

Lightning Fast Qwen Live Model.

Goal: make ~4B open models (primary: Qwen3-4B-Instruct-2507, Apache-2.0; secondary comparison: Gemma 3 4B, Gemma Terms of Use) extremely fast, with somewhat larger usable context and very fast action output (JSON or a faster alternative), as the base of an agentic product.

## Status

- Research and licence notes: done (FEAT-001), see `docs/`.
- Rust workspace with action codecs (`lfqlm-actions`) and a benchmark CLI (`lfqlm-bench`: `run`, `trace`, `eval`, `actions`, `mock`): done (FEAT-002; trace, eval and grammar option added in task-cpu-experiments).
- CPU experiments measured with llama.cpp on Qwen3-4B (Q4_K_M and Q8_0) and Gemma 3 4B: E1 (both tokenizers), E2, E3, E4, E5, E6, E11 (speed, accuracy, tokens), plus a limited E7 CPU run. Numbers and caveats are in `docs/EXPERIMENT_LOG.md`; no number is claimed anywhere without an entry there.
- GPU Batch A is prepared and ready (`docs/GPU_BATCH_A.md`): needs one NVIDIA GPU with at least 24 GB VRAM. No GPU experiments have been run.

## Layout

```
README.md, AGENTS.md, CLAUDE.md   project and agent handoff
docs/licenses/MODELS.md           verified model sizes, context, licences
docs/research/                    cited research notes (index in README.md there)
docs/research/action-format.md    JSON vs compact action formats, measured token counts
docs/ROADMAP.md                   ranked experiments and the GPU working agreement
docs/EXPERIMENT_LOG.md            results template and log
scripts/count_action_tokens.py    token counting for action formats (samples and the 55-action corpus)
scripts/needle.py                 needle-in-a-haystack check against a server
eval/actions.jsonl                40-task action accuracy eval set
traces/                           20-turn cache trace and prompt-lookup prompts
grammars/line.gbnf                GBNF grammar for the line action format
crates/lfqlm-actions              Action type, verbose JSON, compact JSON and line codecs
crates/lfqlm-bench                CLI: run (HTTP benchmark), trace (cache replay), eval (action accuracy), actions (codec bench), mock (fake server)
scripts/setup_llama_cpp.sh etc.   build llama.cpp, download GGUF, start server (weights are gitignored)
docs/GPU_BATCH_A.md               prepared GPU command list (ready, not run)
```

## Key findings so far (all measured on CPU, see the log for caveats)

- Prefix cache (E5): on a 20-turn trace with a ~1000 token stable prefix, mean TTFT for turns 2 to 20 was 785 ms with the cache and 20084 ms without (25.6x), because only about 36 new tokens are processed per turn (cache hits are now read from the server response: 97.4% of prompt tokens cached, EXP-E5-2: 809 vs 20034 ms, 24.8x).
- Action format (E1): on a 55-action corpus the line format needs 6.71 tokens per action against 17.07 for verbose JSON (0.39x, p95 15.6 vs 25.6).
- Action accuracy (E3, 40 tasks, one run): Qwen3-4B exact match 95% line, 72.5% compact JSON, 85% verbose JSON; the JSON failures are mostly a missing `button` field. Gemma 3 4B scored 77.5% line and 90% verbose JSON, so the ranking is not model independent.
- Decode speed (E2): Q4_K_M 11.5 tok/s, Q8_0 9.3 tok/s at 8 threads. Q8_0 is 1.71x larger but only 1.23x slower per token.
- Constrained decoding (E6): the line GBNF grammar gave 100% parseable output (97.5% without) at 792 ms vs 778 ms mean latency per action.
- Prompt lookup (E4): 2.4x decode speed when the output copies the prompt, no gain on free text; the generated text was identical to the baseline at temperature 0 (EXP-E4-2). Not available in `llama-server` b6000.
- Gemma tokenizer (E1, EXP-E1-2): line format 7.24 tokens per action vs 17.58 for verbose JSON (0.41x), against 0.39x on Qwen. Counts come from the ungated `unsloth/gemma-3-4b-it` tokenizer and matched the GGUF tokenizer on all 165 texts.
- E7 on CPU is only a limited check (EXP-E7-2): needle retrieval passed 6 of 6 with f16 and with q8_0 KV at up to 5.9K true tokens. The real long-context E7 needs the GPU.
- Qwen3-4B has 4,022,468,096 parameters, 8 KV heads, KV cache of 144 KiB per token at 16-bit.
- Gemma derivatives (including distillation from Gemma outputs) stay under the Gemma terms, so keep them separate from the Apache-2.0 Qwen line.
