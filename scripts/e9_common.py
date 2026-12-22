#!/usr/bin/env python3
"""Shared pieces for E9 (LoRA fine-tune for the line action format). Stdlib only.

- the prompts: `fewshot` and `zeroshot` copy crates/lfqlm-bench/src/eval.rs (checked by
  scripts/e9_check.py), `tuned` is the short prompt the fine-tuned model sees
- a Python port of Action::from_line (crates/lfqlm-actions/src/lib.rs) and of the
  exact-match scoring in eval.rs (`score`): the output is trimmed, parsed, and compared
  as a parsed action, so `click 3 left` and `click 3 left\n` are equal
"""
import json

SPEC = ("click <id> <button>   (button: left, right or middle)\ntype <id> <text>\nnavigate <url>\n"
        "scroll <direction> <amount>   (direction: up, down, left or right)\nkey <name>")
SYSTEM_FULL = ("You control a web browser. Given the page elements and a task, reply with exactly one "
               "action and nothing else. The available actions are:\n" + SPEC)

# (page, task, expected line). Same six examples as few_shot() in eval.rs.
FEW_SHOT = [
    ("[1] link About\n[2] button Subscribe\n[3] input Name", "Subscribe to the newsletter.", "click 2 left"),
    ("[7] input Username\n[8] input Password\n[9] button Enter", "Type the username bob99.", "type 7 bob99"),
    ("[1] input Address bar\n[2] button Go", "Open https://www.rust-lang.org/learn.",
     "navigate https://www.rust-lang.org/learn"),
    ("[5] article Long story\n[6] link Comments", "Scroll down by 7.", "scroll down 7"),
    ("[4] dialog Cookie notice\n[5] button Accept", "Press the Space key.", "key Space"),
    ("[11] image Banner\n[12] link Shop", "Open the Shop link with the right mouse button.", "click 12 right"),
]


def user_message(page, task):
    return f"Page elements:\n{page}\nTask: {task}"


def build_messages(mode, page, task, answer=None):
    """mode: fewshot (what lfqlm-bench eval sends), zeroshot (spec only) or tuned (no system prompt)."""
    m = []
    if mode in ("fewshot", "zeroshot"):
        m.append({"role": "system", "content": SYSTEM_FULL})
    if mode == "fewshot":
        for p, t, a in FEW_SHOT:
            m.append({"role": "user", "content": user_message(p, t)})
            m.append({"role": "assistant", "content": a})
    elif mode not in ("zeroshot", "tuned"):
        raise ValueError(mode)
    m.append({"role": "user", "content": user_message(page, task)})
    if answer is not None:
        m.append({"role": "assistant", "content": answer})
    return m


def escape(s):
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r")


def unescape(s):
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c != "\\":
            out.append(c)
            i += 1
            continue
        nxt = s[i + 1] if i + 1 < len(s) else None
        if nxt == "\\":
            out.append("\\")
        elif nxt == "n":
            out.append("\n")
        elif nxt == "r":
            out.append("\r")
        else:
            raise ValueError(f"bad escape {nxt!r}")
        i += 2
    return "".join(out)


def _uint(r):
    # Rust u32::from_str: ASCII digits only (an optional leading + is also accepted), max 4294967295
    if r.startswith("+"):
        r = r[1:]
    if not r or not (r.isascii() and r.isdigit()) or int(r) > 4294967295:
        raise ValueError(f"invalid number {r!r}")
    return int(r)


def _word(r):
    if not r or " " in r:
        raise ValueError(f"expected one word, got {r!r}")
    return r


def parse_line(s):
    """Port of Action::from_line. Returns a tuple like ('click', 3, 'left'); raises ValueError."""
    if s.endswith("\n"):
        s = s[:-1]
    if s.endswith("\r"):
        s = s[:-1]
    verb, _, rest = s.partition(" ")
    has_rest = " " in s
    if verb == "click":
        if " " not in rest:
            raise ValueError("click needs id and button")
        i, b = rest.split(" ", 1)
        return ("click", _uint(i), _word(b))
    if verb == "type":
        if " " not in rest:
            raise ValueError("type needs id and text")
        i, t = rest.split(" ", 1)
        return ("type", _uint(i), unescape(t))
    if verb == "navigate":
        if not rest:
            raise ValueError("navigate needs url")
        return ("navigate", unescape(rest))
    if verb == "scroll":
        if " " not in rest:
            raise ValueError("scroll needs direction and amount")
        d, n = rest.split(" ", 1)
        return ("scroll", _word(d), _uint(n))
    if verb == "key":
        return ("key", _word(rest))
    raise ValueError(f"unknown verb {verb!r}")


def score(output, expected_line):
    """(valid, exact) like eval.rs score() for the line format."""
    try:
        got = parse_line(output.strip())
    except ValueError:
        return False, False
    return True, got == parse_line(expected_line)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
