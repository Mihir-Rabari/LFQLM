#!/usr/bin/env python3
"""Harder needle test (E7 follow-up). Stdlib only, same server API and filler as scripts/needle.py.

The first test (scripts/needle.py, one unique needle, 9 cells per setting) scored 9 of 9 for every KV type, so it
could not separate them. This one adds, to every cell:
  - 5 distractor facts with the same wording and different vault names and codes, spread over the text
  - mode `single`: ask for the code of one named vault (the model must not return a distractor code)
  - mode `two`: ask for the codes of two named vaults at different depths; pass only if both are in the answer
  - `--repeats` seeds per (length, depth, mode) cell, so the pass rate has more than a handful of trials
`pass_rate`, per-mode and per-length rates, and `distractor_answers` (a distractor code appeared, a wrong-fact error)
are written to --out. Lengths are nominal (4 characters per nominal token); the server's prompt_tokens is the truth.

  python3 scripts/needle2.py --url http://127.0.0.1:8181 --lengths 12000,24000,42000 --depths 0.1,0.5,0.9 \
      --repeats 2 --out results/x-needle2.json
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import needle as N

NAMES = ["Amber", "Birch", "Cobalt", "Dune", "Ember", "Fjord", "Garnet", "Harbor", "Indigo", "Juniper"]
WORDS = ["KELP", "MOSS", "FERN", "REED", "SAGE", "PINE", "OAK", "IVY"]


def fact(name, code):
    return f"The access code for the {name} vault is {code}."


def second_depth(d):
    return d + 0.35 if d < 0.5 else d - 0.35


def build(length, depth, mode, rng):
    names = rng.sample(NAMES, 7)  # 2 targets, 5 distractors
    codes = rng.sample([f"{rng.randint(1000, 9999)}-{w}" for w in WORDS * 2], 7)
    while len(set(codes)) < 7:
        codes = [f"{rng.randint(1000, 9999)}-{rng.choice(WORDS)}" for _ in range(7)]
    sents = N.filler(rng, length * 4)
    n = len(sents)
    placements = [(depth, 0)]
    if mode == "two":
        placements.append((second_depth(depth), 1))
    # distractors go to random free spots (in single mode the unused second vault is a distractor too)
    slots = [(d, k) for d, k in placements]
    extra = [k for k in range(7) if k not in {k for _, k in placements}]
    for k in extra:
        while True:
            d = rng.random()
            if all(abs(d - d0) > 0.03 for d0, _ in slots):
                break
        slots.append((d, k))
    for d, k in sorted(slots, key=lambda x: -x[0]):  # insert from the back so earlier indexes stay valid
        sents.insert(int(n * d), fact(names[k], codes[k]))
    text = " ".join(sents)
    targets = [0] if mode == "single" else [0, 1]
    if mode == "single":
        q = f"What is the access code for the {names[0]} vault? Answer with the code only."
    else:
        q = f"What are the access codes for the {names[0]} vault and the {names[1]} vault? Answer with both codes only."
    return f"{text}\n\n{q}", [codes[k] for k in targets], [codes[k] for k in range(7) if k not in targets]


def selftest(out):
    """Run against a local stub that reads the prompt (oracle) or answers a distractor (adversary). No model needed."""
    import re
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        adversary = False

        def log_message(self, *a):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = req["messages"][0]["content"]
            names = re.findall(r"the (\w+) vault", prompt.rsplit("\n\n", 1)[1])
            codes = []
            for nm in names:
                if H.adversary:
                    nm = next(x for x in NAMES if x not in names)
                codes.append(re.search(rf"access code for the {nm} vault is ([\w-]+)\.", prompt).group(1))
            body = json.dumps({"choices": [{"message": {"content": " and ".join(codes)}}],
                               "usage": {"prompt_tokens": len(prompt) // 4}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    results = {}
    for label, adv in (("oracle", False), ("adversary", True)):
        H.adversary = adv
        rows = []
        for mode in ("single", "two"):
            for d in (0.1, 0.5, 0.9):
                prompt, want, others = build(3000, d, mode, random.Random(7))
                ans, _, _ = N.ask(url, prompt, 40, 30)
                rows.append((all(c in ans for c in want), any(c in ans for c in others)))
        results[label] = {"pass": sum(r[0] for r in rows), "distractor": sum(r[1] for r in rows), "n": len(rows)}
    print(json.dumps(results))
    assert results["oracle"]["pass"] == 6 and results["oracle"]["distractor"] == 0, results
    assert results["adversary"]["pass"] == 0 and results["adversary"]["distractor"] == 6, results
    if out:
        Path(out).write_text(json.dumps({"selftest": results}))
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="check the cell builder and scoring against a local stub")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--lengths", default="12000,24000,42000")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--modes", default="single,two")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=40)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.out)
    rng = random.Random(a.seed)
    rows = []
    for rep in range(a.repeats):
        for n in [int(x) for x in a.lengths.split(",")]:
            for d in [float(x) for x in a.depths.split(",")]:
                for mode in a.modes.split(","):
                    prompt, want, others = build(n, d, mode, rng)
                    ans, ptok, sec = N.ask(a.url, prompt, a.max_tokens, a.timeout)
                    ok = all(c in ans for c in want)
                    wrong = any(c in ans for c in others)
                    rows.append({"target_tokens": n, "depth": d, "mode": mode, "repeat": rep, "prompt_tokens": ptok,
                                 "expected": want, "answer": ans.strip(), "pass": ok, "distractor_answer": wrong,
                                 "seconds": round(sec, 1)})
                    print(rows[-1], flush=True)

    def rate(f):
        sel = [r for r in rows if f(r)]
        return {"n": len(sel), "pass_rate": (sum(r["pass"] for r in sel) / len(sel)) if sel else None}

    res = {"pass_rate": sum(r["pass"] for r in rows) / len(rows), "n": len(rows),
           "distractor_answers": sum(r["distractor_answer"] for r in rows),
           "by_mode": {m: rate(lambda r, m=m: r["mode"] == m) for m in a.modes.split(",")},
           "by_length": {n: rate(lambda r, n=int(n): r["target_tokens"] == n) for n in a.lengths.split(",")},
           "runs": rows}
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
