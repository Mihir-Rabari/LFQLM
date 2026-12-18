#!/usr/bin/env python3
"""Summarise llama-lookup runs (E4): parse stderr stats and compare stdout text with the draft-max 0 run.

Usage: parse_lookup.py <dir> <out.json> <name> [<name> ...]
Files are <dir>/<name>_d<draft-max>_r<run>.{out,err}. The draft-max 0 run 1 is the reference.
"""
import json, re, sys, glob, os, hashlib
d, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
P = re.compile(r" - draft candidate: token=\d+\n")
num = lambda pat, s: float(re.search(pat, s).group(1))
res = {}
for w in names:
    ref_full = P.sub("", open(f"{d}/{w}_d0_r1.out", errors="replace").read())
    ref = ref_full[ref_full.rfind("<|im_start|>assistant\n"):]
    for f in sorted(glob.glob(f"{d}/{w}_d*_r*.err")):
        stem = os.path.basename(f)[:-4]
        m = re.match(r".*_d(\d+)_r(\d+)", stem)
        e = open(f, errors="replace").read()
        t = P.sub("", open(f[:-4] + ".out", errors="replace").read())
        gen = t[t.rfind("<|im_start|>assistant\n"):]
        n = next((i for i, (a, b) in enumerate(zip(gen, ref)) if a != b), None)
        r = dict(prompt=w, draft_max=int(m[1]), run=int(m[2]),
                 prompt_tokens=int(num(r"encoded\s+(\d+) tokens", e)),
                 decoded_tokens=int(num(r"decoded\s+(\d+) tokens", e)),
                 decode_s=num(r"decoded\s+\d+ tokens in\s+([\d.]+) seconds", e),
                 decode_tps=num(r"decoded\s+\d+ tokens in\s+[\d.]+ seconds, speed:\s+([\d.]+)", e),
                 n_drafted=int(num(r"n_drafted\s+= (\d+)", e)), n_accept=int(num(r"n_accept\s+= (\d+)", e)),
                 generated_chars=len(gen), identical_to_draft0=gen == ref,
                 prefix_equal=gen.startswith(ref) or ref.startswith(gen),
                 first_diff_char=None if (gen.startswith(ref) or ref.startswith(gen)) else n,
                 sha256_12=hashlib.sha256(gen.encode()).hexdigest()[:12])
        res[stem] = r
json.dump(res, open(out, "w"), indent=1)
# table
import statistics as st
for w in names:
    base = [r["decode_tps"] for r in res.values() if r["prompt"] == w and r["draft_max"] == 0]
    for dm in (0, 1, 8, 16):
        rs = [r for r in res.values() if r["prompt"] == w and r["draft_max"] == dm]
        if not rs:
            continue
        tps = [r["decode_tps"] for r in rs]
        acc = [100 * r["n_accept"] / r["n_drafted"] if r["n_drafted"] else 0 for r in rs]
        print(w, dm, "tps %s mean %.2f x%.2f" % (tps, st.mean(tps), st.mean(tps) / st.mean(base)), "tokens", rs[0]["decoded_tokens"], "drafted", rs[0]["n_drafted"], "acc", rs[0]["n_accept"], "%.1f%%" % acc[0],
              "same_as_d0", [r["identical_to_draft0"] for r in rs], "prefix_eq", [r["prefix_equal"] for r in rs], "firstdiff", [r["first_diff_char"] for r in rs], "chars", rs[0]["generated_chars"])
