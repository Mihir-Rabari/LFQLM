# Speculative decoding and multi-token methods

Idea: a cheap proposer drafts k tokens, the 4B target verifies all k in one forward pass, and accepted tokens are exact for the target distribution (for the sampling-correct schemes). Gain depends on acceptance rate and draft cost. Agent actions are short and highly predictable (schema keys, repeated ids), which suggests high acceptance (hypothesis).

| Method | Paper / source | Note |
|---|---|---|
| Speculative decoding | [Leviathan et al. 2022, arXiv:2211.17192](https://arxiv.org/abs/2211.17192) | Original draft-and-verify with exact output distribution |
| Speculative sampling | [Chen et al. 2023, arXiv:2302.01318](https://arxiv.org/abs/2302.01318) | Concurrent DeepMind formulation |
| SpecInfer | [arXiv:2305.09781](https://arxiv.org/abs/2305.09781) | Tree-based speculation and verification |
| Medusa | [arXiv:2401.10774](https://arxiv.org/abs/2401.10774), [code (Apache-2.0)](https://github.com/FasterDecoding/Medusa) | Extra decoding heads on the target, no separate draft model |
| Hydra | [arXiv:2402.05109](https://arxiv.org/abs/2402.05109) | Sequentially dependent Medusa heads |
| EAGLE | [arXiv:2401.15077](https://arxiv.org/abs/2401.15077), [code](https://github.com/SafeAILab/EAGLE) | Drafts at feature level; GitHub licence field reports NOASSERTION, check repo before use |
| EAGLE-2 | [arXiv:2406.16858](https://arxiv.org/abs/2406.16858) | Dynamic draft trees |
| EAGLE-3 | [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) | Training-time test, scaled drafting |
| Lookahead decoding | [arXiv:2402.02057](https://arxiv.org/abs/2402.02057) | Jacobi-style n-gram generation, no draft model or training |
| Prompt lookup decoding | [repo](https://github.com/apoorvumang/prompt-lookup-decoding) | Copy n-grams from the prompt as drafts; no paper found, GitHub shows no licence field |
| REST | [arXiv:2311.08252](https://arxiv.org/abs/2311.08252) | Retrieval-based drafts from a datastore |
| Multi-token prediction | [Gloeckle et al. 2024, arXiv:2404.19737](https://arxiv.org/abs/2404.19737) | Train with several future-token heads; usable for self-speculation |
| MTP in DeepSeek-V3 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) | MTP objective in a production model |

## Applicability to LFQLM

- **Prompt lookup / n-gram drafting**: zero training, and agent prompts contain the tool schemas, element ids and previous actions the model will copy. Cheapest first experiment (E2 in the roadmap).
- **EAGLE-3 or Medusa head for Qwen3-4B-Instruct-2507**: needs training data (generate with the target on agent traces) and GPU time. Check for existing public EAGLE heads for Qwen3-4B on the Hub before training (not verified in this session).
- **Draft model**: Qwen3 small sizes share a tokenizer family (the Qwen3 report [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) lists the model family). A small same-tokenizer model as draft is a standard baseline; verify tokenizer equality before use.
- **Constrained actions**: when the grammar forces a token (see constrained-decoding.md), that token needs no drafting at all, which is the cheapest "speculation".
- On CPU, verifying k tokens costs little more than 1 when bandwidth bound, so the same logic applies on our no-GPU sandbox, but measure.
