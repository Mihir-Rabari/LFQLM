# Long context and KV compression

Goal: "somewhat larger context" than a stock short-context setup, without losing speed.

| Topic | Source | Note |
|---|---|---|
| Position Interpolation | [arXiv:2306.15595](https://arxiv.org/abs/2306.15595) | Rescale positions to extend RoPE models |
| YaRN | [arXiv:2309.00071](https://arxiv.org/abs/2309.00071) | RoPE scaling method; the Qwen3-4B card validates 131,072 tokens with YaRN (native 32,768) |
| Sliding window attention | [Mistral 7B, arXiv:2310.06825](https://arxiv.org/abs/2310.06825) | Bounded attention span, rolling KV buffer |
| Attention sinks | [StreamingLLM, arXiv:2309.17453](https://arxiv.org/abs/2309.17453) | Keep initial tokens plus recent window for streaming |
| Heavy hitters | [H2O, arXiv:2306.14048](https://arxiv.org/abs/2306.14048) | Evict KV entries by accumulated attention |
| SnapKV | [arXiv:2404.14469](https://arxiv.org/abs/2404.14469) | Select important prompt KV before generation |
| KV quantization | KIVI, KVQuant (see quantization.md) | Shrink KV bytes |
| GQA | [arXiv:2305.13245](https://arxiv.org/abs/2305.13245) | Already in Qwen3-4B (8 KV heads) |

## Plan

- Qwen3-4B-Instruct-2507 already has 262,144 native context per its config and card, so extension is not needed for the primary target; the cost is KV memory: 144 KiB per token at 16-bit (36 GiB at 262,144). Practical target is a working window (for example 32K to 64K) with quantized KV and prefix caching.
- Qwen3-4B (non-2507) needs YaRN beyond 32,768. Qwen's card notes static YaRN can affect short-text performance, so enable it only when needed.
- Gemma 3 4B: 128K input per Google's card; its local/global attention design is described in the [Gemma 3 report, arXiv:2503.19786](https://arxiv.org/abs/2503.19786), which is relevant to KV size (read the report before quoting figures).
- Test quality at length with needle-in-haystack plus our own agent-trace replay, not only perplexity.
