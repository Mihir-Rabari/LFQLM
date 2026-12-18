# Grammar-constrained decoding and jump-forward

Constrained decoding masks logits so only grammar-valid tokens can be sampled. It guarantees parseable actions (no retries) and, when the grammar forces tokens, lets the engine skip model calls.

| Tool / paper | Source | Note |
|---|---|---|
| XGrammar | [arXiv:2411.15100](https://arxiv.org/abs/2411.15100), [repo (Apache-2.0)](https://github.com/mlc-ai/xgrammar) | Fast CFG engine, precomputed token masks |
| llguidance | [repo (MIT)](https://github.com/guidance-ai/llguidance) | Rust implementation (relevant for our Rust stack); no paper cited here |
| Outlines | [Efficient Guided Generation, arXiv:2307.09702](https://arxiv.org/abs/2307.09702), [repo (Apache-2.0)](https://github.com/dottxt-ai/outlines) | Regex/CFG as finite-state machine over the vocabulary |
| Compressed FSM jump-forward | in [SGLang, arXiv:2312.07104](https://arxiv.org/abs/2312.07104) | Where the FSM has a single deterministic path (e.g. `{"action": "`), append all those tokens in one pass instead of decoding one by one |

## Why it matters here

With a verbose JSON action, much of the output is fixed scaffolding (keys, quotes, braces). Jump-forward turns that scaffolding into a prefill-style chunk. The remaining free tokens are the action name, ids and argument values. A schema designed so most positions have one or few legal tokens makes both masking and jump-forward more effective. See `action-format.md` for measured token counts.

Caveats: tokenizer-grammar boundary issues (tokens spanning grammar terminals) are handled differently per engine; mask computation cost on CPU must be measured; constraining can reduce quality if the schema forces the model off its natural path (hypothesis, test on action accuracy).
