# LFQLM

Lightning Fast Qwen Live Model.

Goal: make ~4B open models (primary: Qwen3-4B-Instruct-2507, Apache-2.0; secondary comparison: Gemma 3 4B, Gemma Terms of Use) extremely fast, with somewhat larger usable context and very fast action output (JSON or a faster alternative), as the base of an agentic product.

## Status

- Research and licence notes: done (FEAT-001), see `docs/`.
- Rust benchmark workspace and action-format crate: planned (FEAT-002).
- No experiments run on real models yet. No performance numbers are claimed anywhere without an entry in `docs/EXPERIMENT_LOG.md`.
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
crates/ (planned)                 lfqlm-bench, action-format
```

## Key findings so far

- Decode is memory-bandwidth bound, so the levers are fewer bytes per token, more tokens per pass, fewer output tokens, and cached prefixes.
- Qwen3-4B has 4,022,468,096 parameters, 8 KV heads, KV cache of 144 KiB per token at 16-bit.
- On the Qwen tokenizer, `click 42 left` is 5 tokens against 23 for verbose JSON (hand-written samples, see action-format.md).
- Gemma derivatives (including distillation from Gemma outputs) stay under the Gemma terms, so keep them separate from the Apache-2.0 Qwen line.
