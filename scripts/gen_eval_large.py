#!/usr/bin/env python3
"""Generate eval/actions-large.jsonl (E3 larger set). Deterministic (fixed seed).

Usage: python3 scripts/gen_eval_large.py [out.jsonl]
Same schema as eval/actions.jsonl: {"page","task","expected"} (expected is the line format).
Pages, ids and wording are new; none of the 6 few-shot examples in
crates/lfqlm-bench/src/eval.rs and none of the 40 tasks in eval/actions.jsonl are reused.
"""
import json, random, sys

random.seed(20261218)
out = sys.argv[1] if len(sys.argv) > 1 else "eval/actions-large.jsonl"

# (start id, [(role, label)])
KITS = [
    (101, [("link", "Docs"), ("link", "Blog"), ("button", "Get started"), ("input", "Search docs"), ("button", "Dark mode")]),
    (207, [("input", "Username"), ("input", "Passcode"), ("checkbox", "Stay signed in"), ("button", "Continue"), ("link", "Create account")]),
    (312, [("link", "Orders"), ("link", "Wishlist"), ("button", "Checkout"), ("select", "Quantity"), ("button", "Remove item")]),
    (33, [("input", "From"), ("input", "To"), ("input", "Date"), ("button", "Find flights"), ("link", "Manage booking")]),
    (415, [("link", "Settings"), ("link", "Billing"), ("button", "Save changes"), ("button", "Cancel"), ("input", "Display name")]),
    (58, [("textarea", "Comment"), ("button", "Post"), ("button", "Like"), ("link", "Share"), ("link", "Report")]),
    (620, [("input", "Street"), ("input", "ZIP code"), ("select", "Country"), ("checkbox", "Same billing address"), ("button", "Place order")]),
    (7, [("link", "Inbox"), ("link", "Drafts"), ("link", "Sent"), ("button", "Compose"), ("input", "Search mail")]),
    (141, [("button", "Play"), ("button", "Pause"), ("button", "Next track"), ("input", "Volume"), ("link", "Playlist")]),
    (870, [("link", "Overview"), ("link", "Issues"), ("link", "Pull requests"), ("button", "Fork"), ("button", "Star")]),
    (92, [("input", "Title"), ("textarea", "Description"), ("select", "Category"), ("button", "Publish"), ("button", "Save draft")]),
    (253, [("link", "Men"), ("link", "Women"), ("link", "Sale"), ("button", "Cart"), ("input", "Search products")]),
    (14, [("button", "Accept all"), ("button", "Reject all"), ("link", "Privacy policy"), ("button", "Manage options")]),
    (505, [("input", "Phone"), ("input", "Company"), ("input", "Job title"), ("button", "Request demo"), ("link", "Contact sales")]),
    (66, [("table", "Invoices"), ("button", "Download PDF"), ("button", "Next"), ("button", "Previous"), ("input", "Filter")]),
    (333, [("link", "Maps"), ("link", "Images"), ("link", "News"), ("input", "Query"), ("button", "Go")]),
    (729, [("link", "Courses"), ("link", "Certificates"), ("button", "Enroll"), ("button", "Resume"), ("link", "Help center")]),
    (18, [("input", "Card number"), ("input", "Expiry"), ("input", "CVC"), ("button", "Pay now"), ("link", "Back to cart")]),
]

def page(kit):
    start, els = kit
    ids = []
    i = start
    for _ in els:
        ids.append(i)
        i += random.choice([1, 1, 1, 2, 3])
    return ids, "\n".join(f"[{n}] {r} {l}" for n, (r, l) in zip(ids, els))

CLICK_T = {
    "link": ["Go to {l}.", "Open the {l} page.", "Follow the {l} link.", "Take me to {l}."],
    "button": ["Press {l}.", "Hit the {l} button.", "Click {l}.", "I want to use {l}."],
    "checkbox": ["Toggle \"{l}\".", "Check the box labelled {l}."],
    "select": ["Open the {l} dropdown.", "Focus the {l} selector."],
}
SIDE_T = [("right", "Right-click {l}."), ("right", "Open the context menu for {l}."),
          ("middle", "Middle-click {l}."), ("middle", "Open {l} in a new tab with the middle button.")]
TYPE_V = ["blue jeans", "Tokyo", "42", "john.smith@mail.org", "Hello there", "12 Baker Street", "s3cret-pass", "SW1A 1AA",
          "Acme Corp", "monthly report", "4111 1111 1111 1111", "great product, fast delivery", "Lena", "2026-03-14",
          "lunch at one", "rust async", "+1 555 0100", "Senior Engineer", "ok", "release notes"]
TYPE_T = ["Type {v} into {l}.", "Fill in {l} with {v}.", "Enter {v} in the {l} field.", "Put {v} in {l}.", "Set {l} to {v}."]
URLS = ["https://www.rust-lang.org/", "https://docs.python.org/3/library/json.html", "https://en.wikipedia.org/wiki/Llama",
        "https://huggingface.co/models?sort=trending", "https://arxiv.org/abs/2302.01318", "https://example.org/a/b?x=1&y=2",
        "https://www.bbc.com/news", "https://crates.io/crates/clap", "https://news.ycombinator.com/newest",
        "https://mail.example.com/inbox", "https://localhost:8080/admin", "https://store.example.net/p/1234#reviews"]
NAV_T = ["Navigate to {u}.", "Visit {u}.", "Load {u} in the browser.", "Browse to {u}.", "Take the browser to {u}."]
DIRS = [("down", "down"), ("up", "up"), ("left", "left"), ("right", "right")]
SCROLL_T = ["Scroll {d} {n} units.", "Move the page {d} by {n}.", "Scroll {d} by {n} to see the rest.", "Go {d} {n} on the page."]
KEYS = [("Escape", "Press Escape."), ("Enter", "Hit the Enter key."), ("Tab", "Press Tab to go to the next field."),
        ("Delete", "Press the Delete key."), ("ArrowDown", "Press the ArrowDown key."), ("ArrowUp", "Press ArrowUp."),
        ("PageUp", "Press the PageUp key."), ("PageDown", "Press the Page Down key."), ("Home", "Press Home."),
        ("End", "Press the End key."), ("F5", "Press F5 to refresh."), ("Backspace", "Hit Backspace once."),
        ("ArrowLeft", "Press the left arrow key (ArrowLeft)."), ("ArrowRight", "Press the right arrow key (ArrowRight).")]

rows = []
def add(pg, task, exp):
    rows.append({"page": pg, "task": task, "expected": exp})

for rep in range(2):
    for kit in KITS:
        ids, pg = page(kit)
        els = kit[1]
        # clicks: 3 per page-pass, from clickable roles
        cands = [k for k, (r, l) in enumerate(els) if r in CLICK_T]
        for k in random.sample(cands, min(3, len(cands))):
            r, l = els[k]
            if random.random() < 0.22:
                b, t = random.choice(SIDE_T)
                add(pg, t.format(l=l), f"click {ids[k]} {b}")
            else:
                add(pg, random.choice(CLICK_T[r]).format(l=l), f"click {ids[k]} left")
        # type: one per page-pass if the page has a text field
        tf = [k for k, (r, l) in enumerate(els) if r in ("input", "textarea")]
        if tf:
            k = random.choice(tf)
            add(pg, random.choice(TYPE_T).format(v=(v := random.choice(TYPE_V)), l=els[k][1]), f"type {ids[k]} {v}")

# navigate, scroll, key tasks on pages picked round robin
rng_pages = [page(k) for k in KITS]
for n, u in enumerate(URLS):
    add(rng_pages[n % len(KITS)][1], random.choice(NAV_T).format(u=u), f"navigate {u}")
for n in range(16):
    d, dw = random.choice(DIRS)
    amt = random.choice([1, 2, 3, 4, 5, 6, 8, 9, 12, 15, 20, 25])
    add(rng_pages[(n * 5 + 2) % len(KITS)][1], random.choice(SCROLL_T).format(d=dw, n=amt), f"scroll {d} {amt}")
for n, (k, t) in enumerate(KEYS * 2):
    add(rng_pages[(n * 3 + 1) % len(KITS)][1], t if n < len(KEYS) else t.replace("Press", "Now press", 1) if t.startswith("Press") else "Then " + t[0].lower() + t[1:], f"key {k}")

random.shuffle(rows)
seen = set()
final = []
base = {json.loads(l)["task"] for l in open("eval/actions.jsonl")}
for r in rows:
    key = (r["page"], r["task"])
    if key in seen or r["task"] in base:
        continue
    seen.add(key)
    final.append(r)
with open(out, "w") as f:
    for r in final:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
from collections import Counter
print(len(final), Counter(r["expected"].split()[0] for r in final))
