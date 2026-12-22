#!/usr/bin/env python3
"""CPU checks for E9 (no GPU, no model needed). Exit code 1 on any failure.

  python3 scripts/e9_check.py [--data-dir .work/e9] [--tokenizer path/to/tokenizer.json]

1. e9_common prompts and few-shot examples match crates/lfqlm-bench/src/eval.rs (string literals)
2. every expected line in the eval files and in train/val parses, and a perfect output scores exact
3. scorer edge cases (trailing newline, wrong button, escapes)
4. train/val do not overlap the eval files (task text, page, (page,task)) or the few-shot examples
5. optional: prompt token counts per prompt mode with the Qwen3 tokenizer (needs `tokenizers`)
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e9_common as C

ROOT = Path(__file__).resolve().parent.parent
fails = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  {detail}" if detail and not ok else ""))
    if not ok:
        fails.append(name)


def rust_literal(s):
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / ".work" / "e9"))
    ap.add_argument("--tokenizer")
    a = ap.parse_args()

    src = (ROOT / "crates" / "lfqlm-bench" / "src" / "eval.rs").read_text()
    for p, t, _ in C.FEW_SHOT:
        check(f"few-shot page in eval.rs: {t[:28]}", rust_literal(p) in src)
        check(f"few-shot task in eval.rs: {t[:28]}", rust_literal(t) in src)
    check("spec text in eval.rs", rust_literal(C.SPEC) in src)
    check("system prefix in eval.rs", rust_literal(C.SYSTEM_FULL.split("\n")[0]) in src)
    check("user message format in eval.rs", 'format!("Page elements:\\n{page}\\nTask: {task}")' in src)

    ev = C.load_jsonl(ROOT / "eval" / "actions-large.jsonl") + C.load_jsonl(ROOT / "eval" / "actions.jsonl")
    d = Path(a.data_dir)
    sets = {"train": C.load_jsonl(d / "train.jsonl"), "val": C.load_jsonl(d / "val.jsonl")}
    for name, rows in [("eval", ev)] + list(sets.items()):
        bad = 0
        for r in rows:
            try:
                v, e = C.score(r["expected"], r["expected"])
                bad += not (v and e)
            except ValueError:
                bad += 1
        check(f"{name}: {len(rows)} expected lines parse and self-score exact", bad == 0, f"{bad} bad")

    check("score: trailing newline is trimmed", C.score("click 3 left\n", "click 3 left") == (True, True))
    check("score: wrong button is valid but inexact", C.score("click 3 right", "click 3 left") == (True, False))
    check("score: unknown verb is invalid", C.score("tap 3", "click 3 left") == (False, False))
    check("score: missing button is invalid", C.score("click 3", "click 3 left") == (False, False))
    check("score: escapes compare as parsed text", C.score("type 1 a\\nb", "type 1 a\\nb") == (True, True)
          and C.parse_line("type 1 a\\nb") == ("type", 1, "a\nb"))
    check("score: bad escape is invalid", C.score("type 1 a\\qb", "type 1 a") == (False, False))

    et = {r["task"] for r in ev}
    ep = {r["page"] for r in ev}
    ept = {(r["page"], r["task"]) for r in ev}
    few = {(p, t) for p, t, _ in C.FEW_SHOT}
    for name, rows in sets.items():
        check(f"{name}: no task text in eval", not any(r["task"] in et for r in rows))
        check(f"{name}: no page in eval", not any(r["page"] in ep for r in rows))
        check(f"{name}: no (page,task) in eval", not any((r["page"], r["task"]) in ept for r in rows))
        check(f"{name}: no few-shot example", not any((r["page"], r["task"]) in few for r in rows))
    tr = {(r["page"], r["task"]) for r in sets["train"]}
    check("val does not overlap train", not any((r["page"], r["task"]) in tr for r in sets["val"]))
    check("train and val cover all five verbs",
          {r["expected"].split()[0] for r in sets["train"]} == {"click", "type", "navigate", "scroll", "key"})

    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)

        def n_tokens(mode, r):
            # Qwen chat template, hand-rolled for counting: <|im_start|>role\ncontent<|im_end|>\n per message + generation prompt
            msgs = C.build_messages(mode, r["page"], r["task"])
            text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
            return len(tok.encode(text).ids)

        large = C.load_jsonl(ROOT / "eval" / "actions-large.jsonl")
        out = {m: sum(n_tokens(m, r) for r in large) / len(large) for m in ("fewshot", "zeroshot", "tuned")}
        print("mean prompt tokens per eval-large task:", json.dumps(out))
        check("tuned prompt is shorter than few-shot", out["tuned"] < out["fewshot"])

    print("\nFAILED: " + ", ".join(fails) if fails else "\nall checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
