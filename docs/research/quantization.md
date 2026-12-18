# Quantization (weights, activations, KV cache)

Smaller weights mean fewer bytes per decoded token, which is the main single-stream speed lever. Quality loss must be measured per model and task (action accuracy), never assumed.

| Technique | Source | Note |
|---|---|---|
| GGUF K-quants (Q4_K_M, Q5_K_M, Q8_0, etc.) | [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) | Practical CPU/GPU format; no dedicated paper. Q4_K_M is the common default size/quality point. Exact bits per weight: read llama.cpp docs and measure file sizes ourselves |
| GPTQ | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | One-shot weight-only PTQ using approximate second-order info |
| AWQ | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) | Activation-aware weight-only quantization |
| SmoothQuant | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438) | W8A8 by migrating activation outliers into weights |
| FP8 formats | [arXiv:2209.05433](https://arxiv.org/abs/2209.05433) | E4M3 and E5M2; needs hardware support (Hopper/Ada class GPUs) for speed |
| KIVI | [arXiv:2402.02750](https://arxiv.org/abs/2402.02750) | Tuning-free asymmetric 2-bit KV cache |
| KVQuant | [arXiv:2401.18079](https://arxiv.org/abs/2401.18079) | KV cache quantization aimed at very long context |

## For Qwen3-4B

- Weights bf16: 4,022,468,096 params x 2 bytes = about 8.04 GB (arithmetic).
- KV cache per token at 16-bit: 147,456 bytes (see `../licenses/MODELS.md`). 8-bit KV halves it, 4-bit quarters it, before method overhead.
- Because embeddings are tied (`tie_word_embeddings: true`), the 151,936 x 2560 embedding matrix (about 389M params) is read at the output projection every token, so it is part of the bandwidth cost. Quantizing it matters.
- Experiments: GGUF Q4_K_M vs Q8_0 vs bf16 on llama.cpp CPU (sandbox), AWQ/GPTQ and FP8 on vLLM/SGLang (GPU). Quality gate: action-exact-match on a fixed eval set, not perplexity alone.
