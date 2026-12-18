# LFQLM

Lightning Fast Qwen Live Model.

Goal: make ~4B open models (primary: Qwen3-4B-Instruct-2507, Apache-2.0; secondary comparison: Gemma 3 4B, Gemma Terms of Use) extremely fast, with somewhat larger usable context and very fast action output (JSON or a faster alternative), as the base of an agentic product.

## Status

- Research and licence notes: done (FEAT-001), see `docs/`.
- Rust workspace with action codecs (`lfqlm-actions`) and a streaming benchmark CLI (`lfqlm-bench`): done (FEAT-002).
- CPU baseline measured with llama.cpp on Qwen3-4B Q4_K_M, see `docs/EXPERIMENT_LOG.md`. No GPU experiments yet. No performance numbers are claimed anywhere without an entry in that log.
- GPU experiments will run in prepared batches when the user provides a GPU (see `docs/ROADMAP.md`).

## Layout

```
README.md, AGENTS.md, CLAUDE.md   project and agent handoff
docs/licenses/MODELS.md           verified model sizes, context, licences
docs/research/                    cited research notes (index in README.md there)
docs/research/action-format.md    JSON vs compact action formats, measured token counts
docs/ROADMAP.md                   ranked experiments and the GPU working agreement
docs/EXPERIMENT_LOG.md            results template and log
scripts/count_action_tokens.py    token counting for action formats
crates/lfqlm-actions              Action type, verbose JSON, compact JSON and line codecs
crates/lfqlm-bench                CLI: run (HTTP benchmark), actions (codec bench), mock (fake server)
scripts/setup_llama_cpp.sh etc.   build llama.cpp, download GGUF, start server (weights are gitignored)
docs/GPU_BATCH_A.md               prepared GPU command list (not run)
```

## Key findings so far

- Hypothesis (untested here): single-stream decode is memory-bandwidth bound, so the levers would be fewer bytes per token, more tokens per pass, fewer output tokens, and cached prefixes. The only supporting measurement is 11.0 vs 11.4 tok/s at 4 vs 8 threads on CPU (EXP-E2-1). The GPU batch should test it.
- Qwen3-4B has 4,022,468,096 parameters, 8 KV heads, KV cache of 144 KiB per token at 16-bit.
- On the Qwen tokenizer, `click 42 left` is 5 tokens against 23 for verbose JSON (hand-written samples, see action-format.md).
- Gemma derivatives (including distillation from Gemma outputs) stay under the Gemma terms, so keep them separate from the Apache-2.0 Qwen line.
