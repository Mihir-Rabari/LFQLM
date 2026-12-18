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
- Date: FEAT-001 session.
- Roadmap ID: E1 (partial, hand-written samples only).
- Hardware: sandbox, no GPU. Software: HF `tokenizers` 0.23.3.
- Tokenizer: Qwen/Qwen3-4B-Instruct-2507 `tokenizer.json`.
- Command: `python3 scripts/count_action_tokens.py <tokenizer.json>`
- Results: see the table in `research/action-format.md`. Example: `click 42 left` = 5 tokens vs 23 for verbose JSON.
- Conclusion: corpus-level confirmation still required (E1).
