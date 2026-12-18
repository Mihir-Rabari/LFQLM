#!/usr/bin/env python3
"""Count tokens of example agent actions in several encodings.

Usage:
  pip install tokenizers   # (use a venv if the system site-packages are read-only)
  curl -sL -o /tmp/qwen_tokenizer.json \
    https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/main/tokenizer.json
  python3 scripts/count_action_tokens.py /tmp/qwen_tokenizer.json

The tokenizer file is not committed. Output feeds docs/research/action-format.md.
"""
import sys

from tokenizers import Tokenizer

SAMPLES = {
    "click": {
        "json_verbose": '{"action": "click", "arguments": {"element_id": 42, "button": "left"}}',
        "json_compact": '{"a":"click","id":42,"b":"left"}',
        "json_array": '["click",42,"left"]',
        "qwen_tool_call": '<tool_call>\n{"name": "click", "arguments": {"element_id": 42, "button": "left"}}\n</tool_call>',
        "tagged_pipe": "<act>click|42|left</act>",
        "line": "click 42 left",
    },
    "type": {
        "json_verbose": '{"action": "type", "arguments": {"element_id": 7, "text": "hello world"}}',
        "json_compact": '{"a":"type","id":7,"t":"hello world"}',
        "line": "type 7 hello world",
    },
    "navigate": {
        "json_verbose": '{"action": "navigate", "arguments": {"url": "https://example.com/pricing"}}',
        "json_compact": '{"a":"navigate","u":"https://example.com/pricing"}',
        "line": "navigate https://example.com/pricing",
    },
}


def main() -> None:
    tok = Tokenizer.from_file(sys.argv[1])
    for action, variants in SAMPLES.items():
        base = len(tok.encode(variants["json_verbose"]).ids)
        print(f"[{action}]")
        for name, text in variants.items():
            n = len(tok.encode(text).ids)
            print(f"  {name:16s} {n:3d} tokens  ({n / base:5.2f}x of json_verbose)  {text!r}")


if __name__ == "__main__":
    main()
