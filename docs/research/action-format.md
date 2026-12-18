# Agent action format: JSON vs alternatives

Decode time per action is roughly (output tokens) x (time per token). The action format sets the output token count directly, so it is a first-order speed lever independent of the inference engine.

## Measured token counts

Tokenizer: Qwen3-4B-Instruct-2507 `tokenizer.json` (HF `tokenizers` 0.23.3). Reproduce with `scripts/count_action_tokens.py`. Counts are for the action text only.

| Action | Format | Tokens | vs verbose JSON |
|---|---|---|---|
| click (id 42, left) | verbose JSON `{"action": "click", "arguments": {...}}` | 23 | 1.00x |
| click | Qwen `<tool_call>` wrapper + verbose JSON | 26 | 1.13x |
| click | compact JSON `{"a":"click","id":42,"b":"left"}` | 14 | 0.61x |
| click | tagged `<act>click\|42\|left</act>` | 12 | 0.52x |
| click | JSON array `["click",42,"left"]` | 8 | 0.35x |
| click | line `click 42 left` | 5 | 0.22x |
| type (id 7, "hello world") | verbose JSON | 23 | 1.00x |
| type | compact JSON | 14 | 0.61x |
| type | line `type 7 hello world` | 5 | 0.22x |
| navigate (url) | verbose JSON | 20 | 1.00x |
| navigate | compact JSON | 14 | 0.70x |
| navigate | line | 7 | 0.35x |

Special tokens in the Qwen3 vocabulary (measured): `<tool_call>` = id 151657, `</tool_call>` = 151658, `<|im_end|>` = 151645, each a single token. So the Qwen function-call wrapper costs only 2 tokens of tags; the cost is in the JSON body.

These are single hand-written examples, not a corpus. Ratios will shift with real argument values. A corpus-level measurement is a roadmap item (E1).

## Options compared

1. **Verbose JSON (OpenAI-style tool call)**: universal, tooling everywhere, models are heavily trained on it (Qwen3 emits `<tool_call>` JSON natively). Costs the most tokens, mostly scaffolding.
2. **Compact JSON (short keys, positional)**: keeps JSON parsers and grammar tooling; 0.61x to 0.70x in samples. Short keys may hurt accuracy of an untuned model, needs fine-tuning or few-shot.
3. **Line/tagged formats** (`verb arg arg`): smallest (0.22x to 0.52x). Needs a custom parser and a grammar (GBNF/Lark) for constrained decoding. Free-text arguments need an unambiguous terminator (newline or escaped delimiter).
4. **Token-ID action vocabulary**: add new special tokens (one per verb, maybe per common argument) so `click` is one token and the action name needs no spelling. Requires embedding resizing plus fine-tuning, and changes the tokenizer, so GGUF/engine support must be checked. Highest compression, highest cost and risk. In our measurements `click 42 left` is already 5 tokens, so verb tokens save at most 1 to 2 tokens per action; large gains need argument-level vocabularies (hypothesis).
5. **Function-call special tokens (Qwen `<tool_call>`)**: free boundary detection for streaming (single-token markers), no format training needed. Keep as the outer frame for compatibility if desired.
6. **Grammar-constrained short schema**: orthogonal to 2 to 4. Guarantees validity, enables jump-forward over forced scaffolding. Verbose JSON plus jump-forward can approach the decode cost of a compact format because forced tokens skip sampling, though not the prefill-style cost of those tokens (hypothesis, measure).

## Recommendation

1. Define the action set as a typed schema in the Rust `lfqlm-actions` crate (`crates/lfqlm-actions`). Note: the line format only represents non-empty single-word button, direction and key name values and a non-empty url, and its encoder rejects others. Key names with spaces (for example "Page Down") must be written without the space. The JSON formats have no such limit with several serializers: verbose JSON (compat baseline), compact JSON, and line format, all round-trip tested.
2. Default target for the fast path: **line format with a constrained grammar**, with verb at the start so streaming execution can begin when the verb and first args arrive.
3. Keep compact JSON as the fallback if the line format loses accuracy after fine-tuning.
4. Run E1 and E3 in `../ROADMAP.md` to confirm with corpus token counts and an accuracy comparison before locking in. Token-ID vocabularies are deferred until the line format is measured.
5. Streaming: parse and dispatch as tokens arrive rather than waiting for the end of generation.

## Corpus measurement (EXP-E1-1)

On a 55-action corpus (`scripts/count_action_tokens.py --corpus`, Qwen tokenizer, no end-of-turn token counted) the mean tokens per action were 17.07 for verbose JSON, 15.07 for compact JSON and 6.71 for the line format (0.39x), p95 25.6, 23.6 and 15.6. Details and caveats: `docs/EXPERIMENT_LOG.md`.
