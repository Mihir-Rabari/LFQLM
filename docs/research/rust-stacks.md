# Rust and native inference stacks

Licences read from the GitHub API on the verification date.

| Stack | Language | Licence | Link | Relevance |
|---|---|---|---|---|
| llama.cpp | C/C++ | MIT | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF, CPU and GPU backends, speculative decoding, grammar (GBNF) support. Baseline for CPU numbers. Rust can call it via a server or FFI |
| mistral.rs | Rust | MIT | [EricLBuehler/mistral.rs](https://github.com/EricLBuehler/mistral.rs) | Rust LLM engine; check its supported architectures, quant formats and speculative features in its README before committing to it |
| candle | Rust | Apache-2.0 | [huggingface/candle](https://github.com/huggingface/candle) | Minimal ML framework; Qwen3 and quantized models are supported by examples (verify the Qwen3 example exists in the pinned version) |
| burn | Rust | Apache-2.0 | [tracel-ai/burn](https://github.com/tracel-ai/burn) | Training and inference framework with multiple backends; heavier to adopt for LLM decode |
| llguidance | Rust | MIT | [guidance-ai/llguidance](https://github.com/guidance-ai/llguidance) | Constrained decoding engine in Rust |
| vLLM / SGLang | Python | Apache-2.0 | [vllm](https://github.com/vllm-project/vllm), [sglang](https://github.com/sgl-project/sglang) | GPU serving references for prefix caching, speculation, grammar |

## Direction

- FEAT-002 builds a Rust bench harness that talks to a backend trait. First backends: a mock backend (for harness testing, numbers from it are not model numbers) and an HTTP client to a local llama.cpp server or vLLM/SGLang server. In-process Rust inference (candle or mistral.rs) comes after the harness exists.
- Keep the action-format crate independent of any inference stack so it can be reused by the final agent product.
