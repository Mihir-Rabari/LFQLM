# Roadmap: ranked experiments

Ordering: expected gain per unit effort, CPU-only experiments first. Every experiment records results in `EXPERIMENT_LOG.md`. No numbers go in docs unless measured and logged.

Targets: **Q** = Qwen3-4B-Instruct-2507 (Apache-2.0, primary), **G** = Gemma 3 4B it (Gemma terms, secondary comparison).

## GPU working agreement

The user will provide a GPU and wants limited GPU time fully used. Rules:

1. Do all preparation on CPU first: scripts, configs, datasets, eval harness, expected outputs, and a dry run on the mock backend.
2. Ask the user for the GPU only when a **GPU batch** is fully prepared. State: which experiments (IDs), the exact commands, expected runtime, GPU type and VRAM needed, and which files to bring back.
3. Run the whole batch in one session, log raw outputs into `EXPERIMENT_LOG.md` and `results/` (small files only), then release the GPU. Analyze and plan the next batch on CPU, then repeat.
4. Ask for GPU type and VRAM before sizing batch runs. Unknown until the user says.

## Ranked experiments

| ID | Experiment | Hypothesis | Expected gain | How to measure | Where |
|---|---|---|---|---|---|
| E1 | Corpus token count of action formats on Qwen and Gemma tokenizers | Line format cuts action tokens by more than 50% vs verbose JSON on a realistic action set | Directly proportional to output tokens | Extend `scripts/count_action_tokens.py` with a corpus; report mean and p95 tokens per action per format | CPU |
| E2 | Baseline decode speed: llama.cpp GGUF Q4_K_M vs Q8_0 on sandbox CPU | Q4 raises tokens/s by reading fewer bytes | Bandwidth-bound speedup | Rust bench: tokens/s, TTFT, 3+ runs, record CPU, threads, llama.cpp commit | CPU |
| E3 | Action accuracy per format with few-shot prompting | Compact formats stay within a small accuracy loss of JSON when prompted | Validity of E1 savings | Exact-match action accuracy on fixed eval set, same prompts across formats | CPU (small) then GPU |
| E4 | Prompt-lookup / n-gram speculation on agent traces | High acceptance because actions copy ids and schema text from the prompt | Fewer target passes per token | Acceptance length, tokens/s with and without, same outputs verified | CPU |
| E5 | Prefix caching on multi-turn agent loop | TTFT for turns 2..n drops a lot with stable prefixes | Large TTFT cut | TTFT cold vs warm cache over a 20-turn trace | CPU (llama.cpp prompt cache) and GPU (vLLM/SGLang) |
| E6 | Grammar-constrained decoding + jump-forward for the line format | Validity 100%, fewer sampled tokens | Fewer decode steps | Invalid rate, steps per action, mask overhead per token | CPU (llama.cpp GBNF) then GPU (XGrammar in vLLM/SGLang) |
| E7 | KV cache quantization (8-bit, 4-bit) at 32K to 64K context | Memory down 2x to 4x with small quality loss | Larger context, faster long decode | Needle test + trace replay accuracy; tokens/s at length; memory | GPU batch |
| E8 | EAGLE-3 or Medusa head for Q (check for existing public heads first) | Higher acceptance than n-gram; 2x class speedup is typical in the papers but unverified for this model | Tokens/s multiplier at batch 1 | Accepted tokens per step, tokens/s vs baseline | GPU batch |
| E9 | Fine-tune Q to emit the line format natively (LoRA) on distilled traces | Removes few-shot overhead and format errors; shorter prompts | Accuracy and prompt length | E3 eval before/after; prompt tokens saved | GPU batch |
| E10 | Weight quant on GPU: AWQ / GPTQ / FP8 in vLLM or SGLang | FP8 or AWQ cuts latency at small quality loss | Per-token latency | tokens/s, ITL, action accuracy | GPU batch |
| E11 | Same set (E2, E3, E5, E6) on Gemma 3 4B | Different tokenizer and attention layout change the ranking | Comparison data | Same harness, same metrics; keep outputs under Gemma terms | CPU then GPU |
| E12 | Token-ID action vocabulary (new special tokens) | Saves a few tokens per action beyond the line format | Small (see action-format.md) | Tokens per action vs E1 best; needs fine-tune | GPU batch, later |
| E13 | Draft model (small same-tokenizer Qwen) vs E8 | Simpler than training heads | Tokens/s | Same as E8 | GPU batch |

## CPU status

Measured on the sandbox CPU, see `EXPERIMENT_LOG.md`: E1 (EXP-E1-1 Qwen, EXP-E1-2 Gemma tokenizer), E2 (EXP-E2-1, EXP-E2-2), E3 (EXP-E3-1 on 40 tasks, EXP-E3-2 on 185 tasks), E4 (EXP-E4-1, EXP-E4-2 output equality, EXP-E4-3 agent prompts, EXP-E4-4 draft-max 1 explained; `llama-lookup` only, draft-model `-md` not run), E5 CPU part (EXP-E5-1, EXP-E5-2 with cache hit counts, EXP-E5-3 Gemma), E6 CPU part (EXP-E6-1, EXP-E6-3 on 185 tasks, EXP-E6-2 Gemma), E11 (EXP-E11-1: speed and E3; EXP-E1-2: tokenizer counts; E5 and E6 on Gemma in EXP-E5-3 and EXP-E6-2), E7 CPU-sized needle check only (EXP-E7-2, up to 5.9K tokens; the real E7 needs the GPU). Not run: E7 full, E8 to E10, E12, E13 (GPU batches).

## Suggested GPU batches

- **Batch A** (after E1 to E6 done on CPU): E7 + E10 + E5 (GPU part) + E6 (GPU part), all serving-engine runs on one model download. Command list and Colab path (notebook in `colab/`, plan per GPU from T4 to H100): `GPU_BATCH_A.md`.
- **Batch B**: E9 fine-tune (needs traces from earlier phases) then re-run E3.
- **Batch C**: E8 / E13 speculation with the fine-tuned model.

## Done when

A documented configuration for Q with measured tokens/s, TTFT, action latency, action accuracy and context length, each reproducible from the log.
