# Research index

All paper links were checked against the arXiv API (title and year matched) while writing these notes. Numbers from papers are not repeated here unless re-read from the paper; open the link for the headline results. Claims marked "hypothesis" are untested for ~4B models on our hardware and must be measured (see `../ROADMAP.md`).

| Topic | File |
|---|---|
| Speculative, EAGLE, Medusa, lookahead, MTP | [speculative-decoding.md](speculative-decoding.md) |
| Weight and KV quantization | [quantization.md](quantization.md) |
| FlashAttention, PagedAttention, batching, prefix caching | [serving-and-caching.md](serving-and-caching.md) |
| Grammar-constrained decoding, jump-forward | [constrained-decoding.md](constrained-decoding.md) |
| Long context, KV compression | [long-context.md](long-context.md) |
| Distillation and pruning | [distillation-pruning.md](distillation-pruning.md) |
| Rust and native inference stacks | [rust-stacks.md](rust-stacks.md) |
| JSON vs compact action formats | [action-format.md](action-format.md) |

## Why decode is slow (frame for everything)

Single-stream decode of a dense 4B model is memory-bandwidth bound: each new token reads all weights (about 8.0 GB at bf16 for 4,022,468,096 params, less when quantized) plus the KV cache. Upper bound tokens/s ~ memory bandwidth / bytes read per token. Levers therefore are: (1) read fewer bytes per token (quantization, KV quantization, GQA), (2) emit more tokens per weight read (speculative decoding, MTP, batching), (3) emit fewer tokens (compact action format, constrained/jump-forward decoding), (4) skip work already done (prefix caching), (5) cut time to first token (prefill chunking, caching). The agent loop adds a sixth: fewer round trips.
