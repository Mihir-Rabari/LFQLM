#!/usr/bin/env python3
"""Write the multi-turn agent prompts used for E4 (prompt lookup) to traces/lookup-agent-*.txt.

Raw Qwen chat-format prompts (system + tools, earlier assistant tool calls, tool
responses as user turns) that end after the last user turn, ready for
`llama-lookup -f`. Deterministic. Usage: python3 scripts/gen_lookup_traces.py
"""
import json, random

random.seed(7)
TOOLS = [
    {"name": "browser_snapshot", "description": "Return the accessibility tree of the current page with element ids.", "parameters": {}},
    {"name": "browser_click", "description": "Click an element.", "parameters": {"element_id": "int"}},
    {"name": "browser_type", "description": "Type text into an element.", "parameters": {"element_id": "int", "text": "string"}},
    {"name": "browser_navigate", "description": "Open a url.", "parameters": {"url": "string"}},
    {"name": "edit_file", "description": "Replace old_str with new_str in a file.", "parameters": {"path": "string", "old_str": "string", "new_str": "string"}},
    {"name": "read_file", "description": "Read a file.", "parameters": {"path": "string"}},
    {"name": "http_get", "description": "GET a url and return the body.", "parameters": {"url": "string"}},
]

def system():
    t = "\n".join(json.dumps({"type": "function", "function": f}) for f in TOOLS)
    return ("<|im_start|>system\nYou are a careful agent. Use tools to act and quote ids, urls and code exactly as they appear in tool results.\n\n"
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n" + t + "\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
            "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n")

def user(s): return f"<|im_start|>user\n{s}<|im_end|>\n"
def asst(s): return f"<|im_start|>assistant\n{s}<|im_end|>\n"
def call(name, **a): return "<tool_call>\n" + json.dumps({"name": name, "arguments": a}) + "\n</tool_call>"
def resp(s): return user("<tool_response>\n" + s + "\n</tool_response>")
OPEN = "<|im_start|>assistant\n"

BRANDS = ["Aero", "Nimbus", "Vertex", "Orbit", "Kestrel", "Lumen", "Strata", "Pixel"]
def shop_tree(page, n=11, start=40):
    rows = []
    i = start
    rows.append(f"[{i}] heading Laptops, page {page} of 4"); i += 1
    rows.append(f"[{i}] searchbox Search laptops"); i += 1
    for k in range(n):
        b = random.choice(BRANDS); m = random.choice(["Air 13", "Pro 14", "Slim 15", "Book 16", "Edge 14", "Go 12"])
        price = random.randrange(499, 1899, 10) + 0.99 - 0.0
        sku = random.randrange(10000, 99999)
        rows.append(f"[{i}] link {b} {m} ({random.choice([8,16,32])} GB RAM, {random.choice([256,512,1024])} GB SSD) ${price:.2f} href=/p/{sku}/{b.lower()}-{m.lower().replace(' ','-')}")
        rows.append(f"[{i+1}] button Add to cart ({b} {m})")
        i += 2
    rows.append(f"[{i}] link Next page href=/laptops?page={page+1}")
    return "\n".join(rows)

def web_prefix():
    s = system() + user("Find the laptops under $900 on the first two result pages of example-shop.test and give me name, price and link for each.")
    s += asst("I will open the shop first.\n" + call("browser_navigate", url="https://example-shop.test/laptops?page=1"))
    s += resp("Navigated to https://example-shop.test/laptops?page=1")
    s += asst(call("browser_snapshot"))
    s += resp(shop_tree(1))
    s += asst("Page 1 captured. Going to page 2.\n" + call("browser_click", element_id=64))
    s += resp("Navigated to https://example-shop.test/laptops?page=2")
    s += asst(call("browser_snapshot"))
    s += resp(shop_tree(2))
    return s

def code_file():
    return '''import json
import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("inventory")


@dataclass
class Item:
    sku: str
    name: str
    quantity: int
    price_cents: int


def load_items(path: Path) -> list[Item]:
    with path.open() as f:
        raw = json.load(f)
    items = []
    for row in raw["items"]:
        items.append(Item(row["sku"], row["name"], int(row["quantity"]), int(row["price_cents"])))
    return items


def total_value(items: list[Item]) -> int:
    total = 0
    for item in items:
        total += item.quantity * item.price_cents
    return total


def low_stock(items: list[Item], threshold: int = 5) -> list[Item]:
    result = []
    for item in items:
        if item.quantity < threshold:
            log.warning("low stock for %s: %d left", item.sku, item.quantity)
            result.append(item)
    return result


def format_report(items: list[Item]) -> str:
    lines = ["sku        name                 qty   value"]
    for item in items:
        value = item.quantity * item.price_cents / 100
        lines.append(f"{item.sku:<10} {item.name:<20} {item.quantity:>4} {value:>8.2f}")
    lines.append(f"total value: {total_value(items) / 100:.2f}")
    return "\\n".join(lines)


def main() -> None:
    items = load_items(Path("inventory.json"))
    print(format_report(items))
    for item in low_stock(items):
        print("reorder", item.sku)


if __name__ == "__main__":
    main()
'''

def code_prefix():
    s = system() + user("In inventory.py, make low_stock return items sorted by quantity (lowest first) and make the log message include the item name. Use edit_file.")
    s += asst(call("read_file", path="inventory.py"))
    s += resp(code_file())
    return s

def api_issues():
    titles = ["Crash when saving empty form", "Typo in settings page", "Slow search on large accounts", "Export CSV drops last row",
              "Dark mode flickers on load", "Webhook retries forever", "Password reset email delayed", "Wrong timezone in reports",
              "Avatar upload fails for PNG over 2 MB", "Pagination skips page 3", "OAuth callback returns 500", "Tooltip overlaps menu"]
    out = []
    for k, t in enumerate(titles):
        n = 4100 + k * 7 + random.randrange(0, 5)
        out.append({"id": n, "title": t, "state": random.choice(["open", "open", "closed"]), "labels": random.sample(["bug", "ui", "perf", "p1", "p2", "backend"], 2),
                    "assignee": random.choice(["maria", "chen", "olu", None]), "url": f"https://tracker.example.com/acme/app/issues/{n}"})
    return json.dumps(out, indent=1)

def api_prefix():
    s = system() + user("Fetch the issues from https://tracker.example.com/api/acme/app/issues and give me a triage list of the open bugs with id, title and url.")
    s += asst(call("http_get", url="https://tracker.example.com/api/acme/app/issues"))
    s += resp(api_issues())
    return s

traces = {
    "web-answer": web_prefix() + user("Now write the final answer: a markdown list of every laptop under $900 from both pages with name, price and link, exactly as shown in the snapshots.") + OPEN,
    "web-action": web_prefix() + user("Add the cheapest Aero laptop from the second page to the cart.") + OPEN,
    "code-edit": code_prefix() + OPEN,
    "api-triage": api_prefix() + OPEN,
}
for k, v in traces.items():
    with open(f"traces/lookup-agent-{k}.txt", "w") as f:
        f.write(v)
    print(k, len(v))
