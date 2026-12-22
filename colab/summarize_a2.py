#!/usr/bin/env python3
"""Print a table of the Batch A2 results (measured values only, read from results/exp-a2-*.json). Stdlib only.

  python3 colab/summarize_a2.py [results-dir]
"""
import glob
import json
import re
import sys
from pathlib import Path

d = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results")
ORDER = ["a2-kvq8_0", "a2-kvq4_0", "a2-kvf16"]  # run order; f16 is last on purpose


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def files(job, task):
    return sorted(glob.glob(str(d / f"exp-{job}-{task}-r*.json")), key=lambda p: int(re.search(r"-r(\d+)\.json$", p).group(1)))


def tps(job, task):
    out = []
    for p in files(job, task):
        j = load(p)
        out.append(round(j["summary"]["decode_tps"]["mean"], 2) if j and "summary" in j else None)
    return out


for job in ORDER:
    if not files(job, "bench_line") and not load(d / f"exp-{job}-server_info.json"):
        continue
    print(f"\n== {job}")
    print("  decode tok/s, bench_line repeats :", tps(job, "bench_line"))
    print("  decode tok/s, bench_free repeats :", tps(job, "bench_free"))
    print("  eval exact match per repeat      :", [round(load(p)["exact_rate"], 4) if load(p) else None for p in files(job, "eval_line")])
    for p in files(job, "needle2"):
        n = load(p)
        if n and "pass_rate" in n:
            print(f"  needle2 {Path(p).stem[-2:]}: {sum(r['pass'] for r in n['runs'])}/{n['n']} pass, "
                  f"wrong-fact answers {n['distractor_answers']}, by mode "
                  f"{ {m: v['pass_rate'] for m, v in n['by_mode'].items()} }, by length "
                  f"{ {k: v['pass_rate'] for k, v in n['by_length'].items()} }")
    si = load(d / f"exp-{job}-server_info.json")
    if si:
        sl = si["server_log"]
        print("  build line:", sl["build_line"])
        print("  KV buffers (MiB, from server log):", sl["kv_buffers_mib"])
        print("  compute buffers (MiB):", sl["compute_buffers_mib"], " model buffers (MiB):", sl["model_buffers_mib"])
        g = si["after_load"]
        print(f"  nvidia-smi after load  [{g['query']}]: {g['values']}")
        if "after_tasks" in si:
            print(f"  nvidia-smi after tasks: {si['after_tasks']['values']}")
        print("  throttle reasons after load:", g["throttle_reasons_active"], "| seconds since session start:", si["session_seconds_since_start"])
st = load(d / "exp-a2-status.json")
if st:
    print("\nllama-server version:", st.get("llama_server_version"))
    print("repo commit:", st["versions"].get("git_commit"), "| nvcc:", st["versions"].get("nvcc"))
    for j in st["jobs"]:
        print("job", j["job"], j.get("state"))
