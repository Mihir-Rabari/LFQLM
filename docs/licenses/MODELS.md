# Model and licence record

Verified on the date below by fetching the Hugging Face API/model cards and Google's Gemma pages. Re-verify before any release. This is engineering notes, not legal advice.

Verification date: 2026-12-18 (sandbox clock; Hugging Face API and Google pages fetched that day). Data source: `https://huggingface.co/api/models/<id>` (field `cardData.license`, `safetensors.total`) and `config.json`.

## Summary

| Model | Params (safetensors total) | Native context | Licence | Gated on HF |
|---|---|---|---|---|
| [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | 4,022,468,096 (card: 4.0B, 3.6B non-embedding) | 32,768 native, 131,072 with YaRN (card). `config.json` max_position_embeddings = 40960 | Apache-2.0 | no |
| [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 4,022,468,096 | 262,144 native (card and config) | Apache-2.0 | no |
| [Qwen/Qwen3-4B-Thinking-2507](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507) | 4,022,468,096 | 262,144 (config) | Apache-2.0 | no |
| [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it) | 4,300,079,472 (includes vision tower) | 128K input (Google model card) | Gemma Terms of Use + Prohibited Use Policy (HF tag `gemma`) | yes, manual approval |
| [google/gemma-3n-E4B-it](https://huggingface.co/google/gemma-3n-E4B-it) | 7,849,978,192 raw, "effective 4B" via selective parameter activation | 32K input (Google model card) | Gemma Terms of Use + Prohibited Use Policy (HF tag `gemma`) | yes, manual approval |

Qwen3-4B architecture (from `config.json`, identical for the three Qwen variants): 36 layers, hidden size 2560, 32 attention heads, 8 KV heads (GQA), head_dim 128, vocab 151,936, tied embeddings. `rope_theta` is 1,000,000 for Qwen3-4B and 5,000,000 for the 2507 variants.

Derived (arithmetic, not measured): KV cache per token at 16-bit = 2 (K and V) x 36 layers x 8 KV heads x 128 x 2 bytes = 147,456 bytes (144 KiB). At 32,768 tokens that is 4.5 GiB; at 262,144 tokens it is 36 GiB. This is why KV-cache quantization and KV compression matter for "somewhat larger context".

Sources for the Gemma rows: [Gemma 3 model card](https://ai.google.dev/gemma/docs/core/model_card_3) (128K input for 4B, 12B, 27B; 32K for 1B and 270M), [Gemma 3n model card](https://ai.google.dev/gemma/docs/gemma-3n/model_card) (32K input, effective 2B and 4B sizes). Gated model pages on HF return "restricted", so config.json for Gemma was not read directly. The raw parameter count comes from the HF API.

## Qwen (Apache-2.0)

Apache-2.0 permits use, modification, redistribution of weights and derivatives (fine-tunes, quantizations, distilled models), and commercial use. Obligations: keep the licence text and notices, mark modified files, keep NOTICE content if any. Output ownership is not restricted by the licence. Check each model repo's LICENSE file when redistributing.

## Gemma (Gemma Terms of Use, NOT Apache-2.0)

Source: [Gemma Terms of Use](https://ai.google.dev/gemma/terms) (page states "Last modified: April 1, 2026" and notes separate Gemma 4 terms) and [Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). Points read on the page:

- "Model Derivatives" includes modifications, works based on Gemma, and any model created by transferring patterns of weights, parameters, operations or outputs of Gemma, including distillation and training on synthetic Gemma outputs. Outputs themselves are not Model Derivatives.
- "Distribution" includes sharing weights and also offering Gemma or its functionality as a hosted service via API or web.
- When distributing Gemma or Model Derivatives you must pass on the use restrictions (section 3.2) as an enforceable agreement, give recipients a copy of the Terms, mark modified files, and (except for hosted services) include a Notice text file.
- Use restrictions include the Prohibited Use Policy and applicable law. Google reserves the right to restrict usage remotely or otherwise if it believes the terms are violated.
- Google claims no rights in Outputs; the user is responsible for them.

Implications for LFQLM:
- Any LFQLM artifact derived from Gemma (fine-tune, quantized GGUF, draft model distilled from Gemma outputs) inherits the Gemma terms, so it cannot be relicensed as Apache-2.0.
- Do not mix Gemma-generated synthetic data into training for the Qwen line if the Qwen line is to stay purely Apache-2.0 (the distillation clause would make the result a Model Derivative).
- Keep Gemma work in clearly separated paths (`models/gemma/`, separate release notes) and never commit weights.
- Gated access: downloading needs an HF account that accepted the terms.

## Default decision

Primary target: Qwen3-4B-Instruct-2507 (Apache-2.0, 262,144 native context, non-thinking, suited to low-latency action output). Qwen3-4B (hybrid thinking, 40,960 config context) is the fallback when a thinking mode is wanted. Gemma 3 4B is a secondary comparison target under its own terms.
