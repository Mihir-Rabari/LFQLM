# Attention kernels, serving, batching, caching

| Topic | Source | Note |
|---|---|---|
| FlashAttention | [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) | IO-aware exact attention, less HBM traffic |
| FlashAttention-2 | [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) | Better parallelism and work partitioning |
| FlashAttention-3 | [arXiv:2407.08608](https://arxiv.org/abs/2407.08608) | Asynchrony and low precision, targets Hopper |
| GQA | [arXiv:2305.13245](https://arxiv.org/abs/2305.13245) | Qwen3-4B uses 32 query heads and 8 KV heads, a 4x KV reduction vs full MHA |
| PagedAttention / vLLM | [arXiv:2309.06180](https://arxiv.org/abs/2309.06180), [vLLM (Apache-2.0)](https://github.com/vllm-project/vllm) | Paged KV memory, less fragmentation, enables bigger batches and prefix sharing |
| Continuous batching | Orca (OSDI 2022, no arXiv link verified here); [Sarathi-Serve arXiv:2403.02310](https://arxiv.org/abs/2403.02310) | Iteration-level scheduling; chunked prefill trades throughput and latency |
| RadixAttention / SGLang | [arXiv:2312.07104](https://arxiv.org/abs/2312.07104), [SGLang (Apache-2.0)](https://github.com/sgl-project/sglang) | Radix-tree KV reuse across requests; also compressed FSM for constrained decoding |
| Prompt Cache | [arXiv:2311.04934](https://arxiv.org/abs/2311.04934) | Modular reuse of attention states for prompt segments |

## Applicability

- Agent loops resend a long stable prefix (system prompt, tool schemas, history). **Prefix caching** removes most prefill for turns 2..n, which dominates time to first token. Keep the prefix byte-stable and append-only so the cache hits.
- Chunked prefill (Sarathi-Serve idea) keeps decode latency steady when long observations arrive.
- Single-user live agent: batch size is about 1, so batching helps little; speculation, quantization and short outputs matter more. Multi-session hosting: batching and paging matter.
- Measure: TTFT (time to first token), inter-token latency, tokens/s, and end-to-end action latency, each with warm and cold prefix cache.
