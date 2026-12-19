# Results summary (measured numbers only)

Model: Qwen3-4B-Instruct-2507. "CPU" is the sandbox VM (8 threads, llama.cpp b6000). "GPU" is a Google Colab Tesla T4 (15 GB), llama.cpp b6000 with CUDA, run on 2026-12-19. Every number is one run of the listed test and comes from `docs/EXPERIMENT_LOG.md`. The CPU numbers come from other sessions on a shared VM and drift by about 10%, so the ratios are approximate. The weights are 4-bit (Q4_K_M) unless noted.

## Speed: CPU against a T4 GPU

| What | CPU | T4 GPU | Ratio | Log entry |
|---|---|---|---|---|
| Free text, tokens per second | 11.5 | 51.7 | 4.5x | EXP-E2-2, EXP-E10-1 |
| Free text, same with 8-bit weights (Q8_0) | 9.3 | 35.2 | 3.8x | EXP-E2-2, EXP-E10-1 |
| One short action ("click 42 left", 6 tokens), total time | 520 ms | 122 ms | 4.3x | EXP-E2-2, EXP-E10-1 |
| One action in verbose JSON (17 tokens), total time | 1483 ms | 343 ms | 4.3x | EXP-E2-2, EXP-E10-1 |
| 20-turn agent trace, wait for the first token, cache warm | 809 ms | 66 ms | 12x | EXP-E5-2, EXP-E5-4 |
| Same trace, cache cold (no reuse) | 20034 ms | 887 ms | 23x | EXP-E5-2, EXP-E5-4 |
| Cache benefit (cold / warm) | 24.8x | 13.5x | | EXP-E5-2, EXP-E5-4 |
| Handling a 30K-token prompt (needle test) | not run (5.9K tokens took about 129 s) | about 40 s | | EXP-E7-2, EXP-E7-3 |

## Accuracy and size (185 action tasks, "line" format)

| Setting | Exact match | Where |
|---|---|---|
| CPU, Q4_K_M, no grammar | 97.8% (181 of 185) | EXP-E3-2 |
| CPU, with grammar | 98.4% (182) | EXP-E6-3 |
| GPU, Q4_K_M, KV 16-bit, no grammar | 98.4% (182) | EXP-E7-4 |
| GPU, with grammar | 98.9% (183), 100% parseable | EXP-E6-4 |
| GPU, KV 8-bit (q8_0) | 98.4% (182), same outputs as 16-bit | EXP-E7-4 |
| GPU, KV 4-bit (q4_0) | 95.1% (176) | EXP-E7-4 |
| GPU, Q8_0 weights | 99.5% (184) | EXP-E7-4 |

One run each. With 185 tasks the 95% range of a score near 98% is about 95% to 99.5%, so 1 or 2 tasks of difference mean nothing. The drop from 4-bit KV (6 tasks) is the only change larger than that noise and its interval still overlaps.

## Long context (T4, KV cache type)

| KV type | Needle found (3 lengths x 3 depths) | Time for a 30K-token request | Cache size per token (computed) | Cache size at 30K tokens (computed) |
|---|---|---|---|---|
| 16-bit | 9 of 9 | 39.8 s | 144 KiB | 4223 MiB |
| 8-bit (q8_0) | 9 of 9 | 41.3 s | 77 KiB | 2244 MiB |
| 4-bit (q4_0) | 9 of 9 | 41.0 s | 40.5 KiB | 1188 MiB |

Cache sizes are arithmetic from block sizes, matching the CPU measurement 1152 MiB against 612 MiB for 16-bit against 8-bit at 8192 tokens. The GPU run did not record the real allocation.

## What this does not show

- No vLLM, FP8, AWQ, speculative decoding with a trained draft, or fine-tuning has been run.
- One GPU model, one needle type, a prompt set written by us (not real agent logs), temperature 0.
- Latency here is single-request time on an idle GPU, not under load.
