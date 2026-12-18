#!/usr/bin/env python3
"""Count tokens of example agent actions in several encodings.

Usage:
  pip install tokenizers   # (use a venv if the system site-packages are read-only)
  curl -sL -o /tmp/qwen_tokenizer.json \
    https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/main/tokenizer.json
  python3 scripts/count_action_tokens.py /tmp/qwen_tokenizer.json

  python3 scripts/count_action_tokens.py /tmp/qwen_tokenizer.json --corpus [results/out.json]

Without `--corpus` it prints the hand-written samples (EXP pre-experiment table).
With `--corpus` it encodes CORPUS (60 actions, all five types) in the three
formats of crates/lfqlm-actions and prints mean and p95 tokens per action per
format (E1). Encoders mirror `Action::to_verbose_json`, `to_compact_json` and
`to_line` (key order as in Rust, serde_json `preserve_order`, no spaces).

Special tokens (BOS) are not added, so Gemma counts are comparable with Qwen.
The tokenizer file is not committed. Output feeds docs/research/action-format.md.
"""
import json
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


# (verb, args...) with the same fields as lfqlm_actions::Action.
CORPUS = (
    [("click", i, b) for i, b in [(3, "left"), (12, "left"), (27, "right"), (41, "middle"), (58, "left"),
                                  (7, "left"), (104, "left"), (230, "left"), (9, "right"), (66, "left"),
                                  (15, "left"), (88, "middle"), (301, "left"), (4, "left"), (19, "left")]]
    + [("type", i, t) for i, t in [
        (4, "wireless mouse"), (10, "alice@example.com"), (11, "hunter2"), (41, "see you at noon"),
        (61, "Maria"), (63, "Berlin"), (7, "how do I reset my password"), (2, "best pizza near me"),
        (15, "2025-03-14"), (22, "Quarterly report final v2"), (31, "+49 30 123456"),
        (5, "rust async runtime comparison"), (8, "42"), (19, "Thank you for your help with the order."),
        (27, "john.smith@company.org")]]
    + [("navigate", u) for u in [
        "https://news.ycombinator.com", "https://www.wikipedia.org", "https://example.com/docs/intro",
        "https://github.com/ggml-org/llama.cpp", "https://www.google.com/search?q=lightning+fast",
        "https://mail.example.com/inbox", "https://docs.python.org/3/library/json.html",
        "https://shop.example.org/cart", "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ"]]
    + [("scroll", d, n) for d, n in [("down", 3), ("down", 5), ("up", 2), ("down", 10), ("right", 4),
                                     ("left", 1), ("down", 7), ("up", 8)]]
    + [("key", k) for k in ["Enter", "Escape", "Tab", "Backspace", "Space", "PageDown", "PageUp"]]
)


def encode(a):
    """Return {format: text} mirroring the Rust encoders."""
    j = lambda o: json.dumps(o, separators=(",", ":"), ensure_ascii=False)
    v = a[0]
    if v == "click":
        return {"verbose_json": j({"action": v, "arguments": {"id": a[1], "button": a[2]}}),
                "compact_json": j({"a": v, "id": a[1], "b": a[2]}),
                "line": f"click {a[1]} {a[2]}"}
    if v == "type":
        return {"verbose_json": j({"action": v, "arguments": {"id": a[1], "text": a[2]}}),
                "compact_json": j({"a": v, "id": a[1], "t": a[2]}),
                "line": f"type {a[1]} {a[2]}"}
    if v == "navigate":
        return {"verbose_json": j({"action": v, "arguments": {"url": a[1]}}),
                "compact_json": j({"a": v, "u": a[1]}),
                "line": f"navigate {a[1]}"}
    if v == "scroll":
        return {"verbose_json": j({"action": v, "arguments": {"direction": a[1], "amount": a[2]}}),
                "compact_json": j({"a": v, "d": a[1], "n": a[2]}),
                "line": f"scroll {a[1]} {a[2]}"}
    return {"verbose_json": j({"action": v, "arguments": {"name": a[1]}}),
            "compact_json": j({"a": v, "k": a[1]}),
            "line": f"key {a[1]}"}


def percentile(xs, p):
    xs = sorted(xs)
    r = p / 100 * (len(xs) - 1)
    lo, hi = int(r), min(int(r) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (r - lo)


def corpus_report(tok) -> dict:
    fmts = ["verbose_json", "compact_json", "line"]
    per = {f: [] for f in fmts}
    by_verb = {}
    for a in CORPUS:
        for f, text in encode(a).items():
            n = len(tok.encode(text, add_special_tokens=False).ids)
            per[f].append(n)
            by_verb.setdefault(a[0], {}).setdefault(f, []).append(n)
    out = {"actions": len(CORPUS), "formats": {}, "by_verb": {}}
    base = sum(per["verbose_json"]) / len(CORPUS)
    for f in fmts:
        m = sum(per[f]) / len(CORPUS)
        out["formats"][f] = {"mean": round(m, 2), "p95": round(percentile(per[f], 95), 2),
                             "max": max(per[f]), "mean_vs_verbose": round(m / base, 3)}
    for v, d in by_verb.items():
        out["by_verb"][v] = {"n": len(d["line"]), **{f: round(sum(x) / len(x), 2) for f, x in d.items()}}
    return out


def main() -> None:
    tok = Tokenizer.from_file(sys.argv[1])
    if "--corpus" in sys.argv:
        rep = corpus_report(tok)
        print(json.dumps(rep, indent=1))
        rest = [a for a in sys.argv[2:] if a != "--corpus"]
        if rest:
            with open(rest[0], "w") as fh:
                json.dump(rep, fh, indent=1)
        return
    for action, variants in SAMPLES.items():
        base = len(tok.encode(variants["json_verbose"], add_special_tokens=False).ids)
        print(f"[{action}]")
        for name, text in variants.items():
            n = len(tok.encode(text, add_special_tokens=False).ids)
            print(f"  {name:16s} {n:3d} tokens  ({n / base:5.2f}x of json_verbose)  {text!r}")


if __name__ == "__main__":
    main()
