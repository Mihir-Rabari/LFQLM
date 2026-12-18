#!/usr/bin/env python3
"""Needle-in-a-haystack check against an OpenAI-compatible server (E7 prep).

A random passcode sentence (the needle) is hidden at a given depth inside
filler text of about N tokens; the model is asked to repeat the passcode.
Stdlib only. `--lengths` is a nominal size (4 characters per nominal token). The
server-reported `prompt_tokens` is the true length; on the Qwen tokenizer it was
about 0.75 of the nominal value (788 for 1024, 2268 for 3072).

Usage:
  python3 scripts/needle.py --url http://127.0.0.1:8181 --lengths 1024,3072 \
      --depths 0.1,0.5,0.9 --out results/exp-e7-0-needle.json

Run once per KV cache setting (llama-server -ctk/-ctv) and compare pass rates.
"""
import argparse
import json
import random
import time
import urllib.request

SUBJ = ["The committee", "A small team", "The harbour office", "Our regional branch", "The night shift",
        "A visiting auditor", "The library board", "The maintenance crew", "A local farmer", "The city council"]
VERB = ["reviewed", "postponed", "approved", "documented", "inspected", "rescheduled", "archived", "discussed"]
OBJ = ["the quarterly budget", "a shipment of timber", "the bridge repair plan", "the new parking rules",
       "an updated safety checklist", "the winter timetable", "a request for more chairs", "the water report",
       "the archive of old maps", "a plan for the market square"]
TAIL = ["on Tuesday.", "before noon.", "without objections.", "after a short break.", "in the main hall.",
        "for the third time this year.", "with minor changes.", "as planned."]


def filler(rng, chars):
    out, n = [], 0
    while n < chars:
        s = f"{rng.choice(SUBJ)} {rng.choice(VERB)} {rng.choice(OBJ)} {rng.choice(TAIL)}"
        out.append(s)
        n += len(s) + 1
    return out


def build(length_tokens, depth, rng):
    code = f"{rng.randint(1000, 9999)}-{rng.choice(['KELP', 'MOSS', 'FERN', 'REED', 'SAGE'])}"
    needle = f"The secret passcode for the vault is {code}."
    sents = filler(rng, length_tokens * 4)
    sents.insert(int(len(sents) * depth), needle)
    text = " ".join(sents)
    prompt = f"{text}\n\nWhat is the secret passcode for the vault? Answer with the passcode only."
    return prompt, code


def ask(url, prompt, max_tokens, timeout):
    body = json.dumps({"model": "default", "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return d["choices"][0]["message"]["content"], d.get("usage", {}).get("prompt_tokens"), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--lengths", default="1024,3072")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    for n in [int(x) for x in a.lengths.split(",")]:
        for d in [float(x) for x in a.depths.split(",")]:
            prompt, code = build(n, d, rng)
            ans, ptok, sec = ask(a.url, prompt, a.max_tokens, a.timeout)
            ok = code in ans
            rows.append({"target_tokens": n, "depth": d, "prompt_tokens": ptok, "expected": code,
                         "answer": ans.strip(), "pass": ok, "seconds": round(sec, 1)})
            print(rows[-1], flush=True)
    res = {"pass_rate": sum(r["pass"] for r in rows) / len(rows), "runs": rows}
    print(json.dumps({"pass_rate": res["pass_rate"], "n": len(rows)}))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
