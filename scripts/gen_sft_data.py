#!/usr/bin/env python3
"""Generate the E9 fine-tuning set (train and validation). Deterministic, stdlib only.

  python3 scripts/gen_sft_data.py [--out-dir .work/e9] [--train 2400] [--val 200] [--seed 9001]

Writes train.jsonl and val.jsonl with {"page","task","expected"} (same schema as
eval/actions-large.jsonl) plus split_report.json. Nothing is written to the repo tree
by default (.work/ is gitignored).

Held-out rule: the generator is given eval/actions.jsonl and eval/actions-large.jsonl
and drops any row whose task text or whole page equals an eval task text or eval page,
and any row equal to one of the six few-shot examples. Labels, values, URLs and task
wording are drawn from pools written for this file, not copied from gen_eval_large.py.
This is a template-level shift, not a domain shift: the eval verbs and the page format
are the same on purpose. scripts/e9_check.py re-checks the files.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import e9_common as C

ROOT = Path(__file__).resolve().parent.parent

# role -> labels (new pools; a few generic words may coincide with eval labels, whole pages never may)
LABELS = {
    "link": ["Features", "Careers", "Press", "Status", "Changelog", "Community", "Downloads", "Pricing plans", "Terms",
             "Support", "Team", "Roadmap", "Partners", "Security", "API reference", "Tutorials", "Forum", "Sitemap"],
    "button": ["Submit", "Apply filters", "Reset", "Add to cart", "Subscribe", "Sign out", "Upload file", "Export CSV",
               "Refresh", "Confirm", "Undo", "Load more", "Follow", "Download", "Send message", "Close", "Skip",
               "Buy now", "Save as draft", "Mark as read"],
    "input": ["Email", "Password", "Search box", "Full name", "City", "Coupon code", "Subject", "Website", "Age",
              "Order number", "Nickname", "Tag", "Amount", "Birthday", "License key"],
    "textarea": ["Message", "Bio", "Notes", "Review text", "Feedback"],
    "checkbox": ["Remember me", "Send me updates", "I agree to the terms", "Gift wrap", "Show archived", "Select all"],
    "select": ["Language", "Sort by", "Time zone", "Size", "Currency", "Rows per page"],
    "radio": ["Express shipping", "Standard shipping", "Monthly billing", "Yearly billing"],
    "tab": ["Details", "Reviews", "Specs", "Activity", "Files"],
}
CLICKABLE = ["link", "button", "checkbox", "select", "radio", "tab"]
TEXTY = ["input", "textarea"]

CLICK_T = [
    "Please click {l}.", "Select {l}.", "Tap {l}.", "I would like to use {l}.", "Activate {l}.",
    "Choose {l}.", "Use the {l} control.", "Go for {l}.", "Pick {l} on this page.", "{l}, please.",
]
LINK_T = ["Open {l}.", "Head over to {l}.", "Show me the {l} section.", "Visit the {l} link."]
SIDE_T = [("right", "Right click on {l}."), ("right", "Open the context menu of {l}."),
          ("right", "Use the secondary mouse button on {l}."),
          ("middle", "Middle click {l}."), ("middle", "Open {l} in a background tab (middle button)."),
          ("middle", "Click {l} with the wheel button.")]
TYPE_V = ["red shoes", "Berlin", "17", "anna.k@example.com", "good morning", "221B Baker Street", "hunter2!", "90210",
          "Globex Ltd", "weekly summary", "5500 0000 0000 0004", "arrived early, thanks", "Marcus", "2027-01-31",
          "dinner at eight", "python typing", "+44 20 7946 0000", "Product Manager", "yes", "invoice 2291",
          "C:\\Users\\me\\notes.txt", "a\\b", "it's 5 o'clock", "50% off", "x=1&y=2", "multi word value here",
          "SAVE20", "ünïcödé text", "tab\tseparated"]
TYPE_T = ["Write {v} in the {l} box.", "Enter \"{v}\" into {l}.", "Insert {v} as the {l}.", "Input {v} for {l}.",
          "Put the text {v} into {l}.", "In {l}, type {v}.", "Fill {l} with {v}.", "Type {v} in {l}."]
URLS = ["https://www.python.org/downloads/", "https://github.com/rust-lang/rust/issues", "https://www.wikipedia.org/",
        "https://stackoverflow.com/questions/tagged/rust", "https://www.nytimes.com/section/technology",
        "https://maps.example.com/search?q=cafe&z=14", "http://localhost:3000/dashboard", "https://pypi.org/project/peft/",
        "https://www.reddit.com/r/MachineLearning/", "https://shop.example.org/cart#items", "https://docs.rs/serde/latest/serde/",
        "https://www.example.com/a%20b/c.html", "https://mail.example.net/u/0/#inbox", "https://openai.example/blog/post-12",
        "https://www.youtube.com/watch?v=abc123", "https://news.example.co.uk/world"]
NAV_T = ["Go to {u}.", "Open the address {u}.", "Point the browser at {u}.", "Load the URL {u}.", "Head to {u} now."]
DIRS = ["up", "down", "left", "right"]
SCROLL_T = ["Scroll {d} by {n}.", "Move {d} {n} units.", "Pan the page {d} for {n}.", "Go {d} by {n} on the page.",
            "Scroll the view {d}, amount {n}."]
SCROLL_ALIAS = [("Scroll to read more below by {n}.", "down"), ("Scroll back up by {n}.", "up"),
                ("Scroll toward the top, {n} units.", "up"), ("Scroll further down, {n}.", "down")]
KEYS = [("Escape", ["Press Esc.", "Hit the escape key.", "Close the popup with the keyboard (Escape)."]),
        ("Enter", ["Press Return.", "Submit with the Enter key.", "Hit enter."]),
        ("Tab", ["Move focus with Tab.", "Press the Tab key."]),
        ("Space", ["Press the spacebar.", "Hit space."]),
        ("Delete", ["Press the Del key.", "Hit Delete."]),
        ("Backspace", ["Press backspace.", "Erase one character with Backspace."]),
        ("ArrowUp", ["Press the up arrow key.", "Hit the up arrow."]),
        ("ArrowDown", ["Press the down arrow key.", "Hit the arrow down key."]),
        ("ArrowLeft", ["Press the left arrow key.", "Hit arrow left."]),
        ("ArrowRight", ["Press the right arrow key.", "Hit arrow right."]),
        ("PageUp", ["Press Page Up.", "Hit the page up key."]),
        ("PageDown", ["Press Page Down.", "Hit the page down key."]),
        ("Home", ["Press the Home key.", "Jump to the start with Home."]),
        ("End", ["Press the End key.", "Jump to the end with End."]),
        ("F1", ["Press F1 for help."]), ("F11", ["Press F11 for full screen."]), ("F12", ["Open dev tools with F12."])]


def make_page(rng):
    n = rng.randint(3, 8)
    roles = [rng.choice(list(LABELS)) for _ in range(n)]
    els, used = [], set()
    for r in roles:
        for _ in range(8):
            l = rng.choice(LABELS[r])
            if l not in used:
                used.add(l)
                els.append((r, l))
                break
    i = rng.choice([1, 1, 2, 5, 10, 21, 40, 73, 150, 301, 999])
    ids = []
    for _ in els:
        ids.append(i)
        i += rng.choice([1, 1, 1, 2, 3, 7])
    page = "\n".join(f"[{n}] {r} {l}" for n, (r, l) in zip(ids, els))
    return els, ids, page


def make_row(rng):
    els, ids, page = make_page(rng)
    kind = rng.choices(["click", "type", "navigate", "scroll", "key"], [40, 25, 10, 12, 13])[0]
    if kind == "click":
        cands = [k for k, (r, l) in enumerate(els) if r in CLICKABLE]
        if not cands:
            return None
        k = rng.choice(cands)
        r, l = els[k]
        if rng.random() < 0.2:
            b, t = rng.choice(SIDE_T)
            return page, t.format(l=l), f"click {ids[k]} {b}"
        t = rng.choice(CLICK_T + (LINK_T if r == "link" else []))
        return page, t.format(l=l), f"click {ids[k]} left"
    if kind == "type":
        cands = [k for k, (r, l) in enumerate(els) if r in TEXTY]
        if not cands:
            return None
        k = rng.choice(cands)
        v = rng.choice(TYPE_V)
        return page, rng.choice(TYPE_T).format(v=v, l=els[k][1]), f"type {ids[k]} {C.escape(v)}"
    if kind == "navigate":
        u = rng.choice(URLS)
        return page, rng.choice(NAV_T).format(u=u), f"navigate {u}"
    if kind == "scroll":
        n = rng.choice([1, 2, 3, 4, 5, 6, 7, 10, 11, 13, 14, 18, 30, 50, 100, 120])
        if rng.random() < 0.3:
            t, d = rng.choice(SCROLL_ALIAS)
            return page, t.format(n=n), f"scroll {d} {n}"
        d = rng.choice(DIRS)
        return page, rng.choice(SCROLL_T).format(d=d, n=n), f"scroll {d} {n}"
    name, texts = rng.choice(KEYS)
    return page, rng.choice(texts), f"key {name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / ".work" / "e9"))
    ap.add_argument("--train", type=int, default=2400)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--eval-files", nargs="*", default=[str(ROOT / "eval" / "actions.jsonl"),
                                                       str(ROOT / "eval" / "actions-large.jsonl")])
    a = ap.parse_args()
    held = [r for p in a.eval_files for r in C.load_jsonl(p)]
    held_tasks = {r["task"] for r in held}
    held_pages = {r["page"] for r in held}
    few = {(p, t) for p, t, _ in C.FEW_SHOT}
    rng = random.Random(a.seed)
    rows, seen, dropped = [], set(), Counter()
    while len(rows) < a.train + a.val:
        r = make_row(rng)
        if r is None:
            continue
        page, task, exp = r
        C.parse_line(exp)  # generator must only emit valid lines
        if task in held_tasks:
            dropped["task text in eval"] += 1
        elif page in held_pages:
            dropped["page in eval"] += 1
        elif (page, task) in few:
            dropped["few-shot"] += 1
        elif (page, task) in seen:
            dropped["duplicate"] += 1
        else:
            seen.add((page, task))
            rows.append({"page": page, "task": task, "expected": exp})
    val, train = rows[:a.val], rows[a.val:]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rs in (("train", train), ("val", val)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = {"seed": a.seed, "train": len(train), "val": len(val), "dropped_for_overlap": dict(dropped),
           "verbs_train": dict(Counter(r["expected"].split()[0] for r in train)),
           "held_out_tasks": len(held), "held_out_distinct_task_texts": len(held_tasks)}
    (out / "split_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
