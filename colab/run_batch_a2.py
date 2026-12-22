#!/usr/bin/env python3
"""GPU Batch A2 runner (second T4 batch, llama.cpp only). Stdlib only. Reuses colab/run_batch_a.py.

Fixes the measurement gaps of Batch A (docs/GPU_BATCH_A.md, "Batch A2"):
  - the f16 KV job runs LAST, so decode speed drift over the session can be told from a KV effect
  - every task is repeated and written to its own file (no result is copied under another name)
  - per job: llama.cpp build line and version, nvidia-smi memory used and free after the model loads and after the
    tasks, GPU clocks and temperature, and the KV, compute and model buffer sizes from the server log
  - harder needle test (scripts/needle2.py: distractors, two-needle questions, repeated cells)

  python3 colab/run_batch_a2.py --plan-only
  python3 colab/run_batch_a2.py --dry-run          # all commands against `lfqlm-bench mock`, scratch results dir
  python3 colab/run_batch_a2.py --skip-existing    # real run; safe to rerun after a Colab disconnect
  python3 colab/run_batch_a2.py --mirror-dir /content/drive/MyDrive/lfqlm-a2   # also copy each result to Drive

Result files: results/exp-a2-<job>-<task>-r<k>.json, results/exp-a2-<job>-server_info.json, results/exp-a2-status.json.
"""
import argparse
import json
import re
import shutil
import signal
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_batch_a as R

ROOT = R.ROOT
# (task, repeats). Order inside a job: cheap benches first, long needle last.
REPEATS = {"bench_line": 3, "bench_free": 2, "eval_line": 2, "needle2": 2}
SERVER_ARGS = ["-ngl", "99", "-c", str(R.LLAMA_CTX), "-fa", "-np", "1"]


def build_plan():
    """f16 last on purpose."""
    jobs = []
    for name, kv in (("kvq8_0", ["-ctk", "q8_0", "-ctv", "q8_0"]), ("kvq4_0", ["-ctk", "q4_0", "-ctv", "q4_0"]),
                     ("kvf16", [])):
        jobs.append({"name": f"a2-{name}", "engine": "llama", "model": R.Q4, "args": SERVER_ARGS + kv,
                     "tasks": [("bench_line", REPEATS["bench_line"]), ("bench_free", REPEATS["bench_free"]),
                               ("eval_line", REPEATS["eval_line"]), ("needle2", REPEATS["needle2"])]})
    return jobs


def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def gpu_state():
    q = "memory.used,memory.free,memory.total,clocks.sm,clocks.max.sm,temperature.gpu,power.draw"
    return {"query": q, "values": run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"]),
            "throttle_reasons_active": run(["nvidia-smi", "--query-gpu=clocks_throttle_reasons.active",
                                            "--format=csv,noheader"])}


def parse_server_log(text):
    """Real buffer sizes and the build line, as printed by llama-server."""
    info = {"build_line": None, "kv_buffers_mib": [], "kv_summary_lines": [], "compute_buffers_mib": [],
            "model_buffers_mib": [], "offload_lines": []}
    for line in text.splitlines():
        if line.startswith("build:") and info["build_line"] is None:
            info["build_line"] = line.strip()
        m = re.search(r"(\S+)\s+KV buffer size\s*=\s*([\d.]+) MiB", line)
        if m:
            info["kv_buffers_mib"].append({"device": m.group(1), "mib": float(m.group(2))})
        if "llama_kv_cache" in line and "size =" in line and "cells" in line:
            info["kv_summary_lines"].append(line.strip())
        m = re.search(r"(\S+)\s+compute buffer size\s*=\s*([\d.]+) MiB", line)
        if m:
            info["compute_buffers_mib"].append({"device": m.group(1), "mib": float(m.group(2))})
        m = re.search(r"(\S+)\s+model buffer size\s*=\s*([\d.]+) MiB", line)
        if m:
            info["model_buffers_mib"].append({"device": m.group(1), "mib": float(m.group(2))})
        if "offloaded" in line and "layers" in line:
            info["offload_lines"].append(line.strip())
    return info


def task_command(task, url, out, dry, rep=1):
    if task == "needle2" and dry:  # the mock server cannot answer non-streaming chat; test the scorer on a stub
        return ["python3", str(ROOT / "scripts" / "needle2.py"), "--selftest", "--out", str(out)]
    if task == "needle2":
        lengths = R.NEEDLE_LENGTHS
        return ["python3", str(ROOT / "scripts" / "needle2.py"), "--url", url, "--lengths", lengths,
                "--depths", "0.1,0.5,0.9", "--repeats", "1", "--seed", str(100 + rep),  # new seed per repeat file
                "--max-tokens", "40", "--timeout", "1800", "--out", str(out)]
    return R.task_cmd(task, url, None)


def llama_version():
    exe = ROOT / ".work" / f"llama.cpp-{R.LLAMA_TAG}" / "build" / "bin" / "llama-server"
    return run([str(exe), "--version"]) if exe.exists() else None


def mirror(src, mdir):
    if mdir:
        mdir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, mdir / src.name)


def run_job(job, results, logdir, dry, mdir, status):
    jr = {"job": job["name"], "args": job["args"], "model": job["model"], "tasks": {}}
    status["jobs"].append(jr)
    todo = []
    for t, reps in job["tasks"]:
        for k in range(1, reps + 1):
            if not (results / f"exp-{job['name']}-{t}-r{k}.json").exists():
                todo.append((t, k))
    if not todo:
        jr["state"] = "skipped (results exist)"
        return
    if not dry and not (ROOT / "models" / job["model"]).exists():
        jr["state"] = "failed: model file missing"
        return
    log = logdir / f"{job['name']}.server.log"
    cmd = R.server_cmd(job, dry)
    print(f"\n=== job {job['name']}: {' '.join(cmd)}", flush=True)
    with open(log, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.time() + (30 if dry else 1200)
            while not R.ready("llama", R.PORT, dry):
                if proc.poll() is not None or time.time() > deadline:
                    jr["state"] = "failed: server did not start"
                    jr["server_log_tail"] = R.tail(log)
                    return
                time.sleep(2)
            time.sleep(2)
            info = {"job": job["name"], "llama_server_version": llama_version(), "after_load": gpu_state(),
                    "server_log": parse_server_log(log.read_text(errors="replace")),
                    "session_seconds_since_start": round(time.time() - status["started_unix"])}
            jr["state"] = "ok"
            url = f"http://127.0.0.1:{R.PORT}"
            for t, k in todo:
                out = results / f"exp-{job['name']}-{t}-r{k}.json"
                cmd_t = task_command(t, url, out, dry, k)
                print(f"--- {t} r{k}: {' '.join(cmd_t)}", flush=True)
                t0 = time.time()
                p = subprocess.run(cmd_t, capture_output=True, text=True)
                if t != "needle2":
                    out.write_text(p.stdout)
                ok = p.returncode == 0 and out.exists() and out.stat().st_size > 0
                tinfo = {"ok": ok, "seconds": round(time.time() - t0, 1), "file": out.name,
                         "gpu_after": gpu_state()["values"]}
                if ok:
                    mirror(out, mdir)
                else:
                    if out.exists():
                        out.replace(out.with_suffix(".json.failed"))
                    tinfo["stderr_tail"] = p.stderr.splitlines()[-15:]
                    jr["state"] = "partial"
                jr["tasks"][f"{t}-r{k}"] = tinfo
                print(f"    {'ok' if ok else 'FAILED'} in {tinfo['seconds']} s", flush=True)
            info["after_tasks"] = gpu_state()
            info["server_log_final"] = parse_server_log(log.read_text(errors="replace"))
            si = results / f"exp-{job['name']}-server_info.json"
            si.write_text(json.dumps(info, indent=1))
            mirror(si, mdir)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
            jr["server_log_tail"] = R.tail(log, 20)
            time.sleep(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-existing", action="store_true", help="accepted for symmetry; existing files are always skipped")
    ap.add_argument("--only", help="comma list of job names")
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--needle-repeats", type=int, default=2, help="needle2 files per job, new seed each")
    ap.add_argument("--mirror-dir", help="copy every result here (Google Drive) and restore from it first")
    a = ap.parse_args()

    gpu = R.detect_gpu()
    if gpu is None:
        if not (a.plan_only or a.dry_run):
            sys.exit("nvidia-smi found no GPU. In Colab: Runtime > Change runtime type > T4 GPU.")
        gpu = R.simulated_gpu("T4")
    if gpu["vram_mib"] / 1024 < 12 and not (a.plan_only or a.dry_run):
        sys.exit(f"{gpu['name']} has too little memory for a 34816-token context with this plan")
    REPEATS["needle2"] = a.needle_repeats
    jobs = build_plan()
    if a.only:
        jobs = [j for j in jobs if j["name"] in set(a.only.split(","))]
    print(f"GPU: {gpu['name']} {gpu['vram_mib']} MiB cc {gpu['cc']}")
    for j in jobs:
        print(f"- {j['name']}: server {' '.join(j['args'])}")
        print("    tasks: " + ", ".join(f"{t} x{n}" for t, n in j["tasks"]))
    if a.plan_only:
        return

    results = Path(a.results_dir)
    if a.dry_run:
        results = ROOT / ".work" / "dry-run-results-a2"
        shutil.rmtree(results, ignore_errors=True)
    results.mkdir(parents=True, exist_ok=True)
    mdir = Path(a.mirror_dir) if a.mirror_dir else None
    if mdir and mdir.exists():
        for f in mdir.glob("exp-a2-*"):
            if not (results / f.name).exists():
                shutil.copyfile(f, results / f.name)
                print("restored from mirror:", f.name)
    logdir = ROOT / ".work" / "gpu-logs"
    logdir.mkdir(parents=True, exist_ok=True)
    if not Path(R.bench_bin()).exists():
        sys.exit(f"{R.bench_bin()} missing: run `cargo build --release` first")

    status = {"gpu": gpu, "versions": R.versions(), "llama_server_version": llama_version(), "dry_run": a.dry_run,
              "started_unix": int(time.time()), "jobs": []}
    sname = "exp-a2-dry-run-status.json" if a.dry_run else "exp-a2-status.json"
    for j in jobs:
        run_job(j, results, logdir, a.dry_run, mdir, status)
        (results / (sname + ".partial")).write_text(json.dumps(status, indent=1))  # survives a disconnect
    status["finished_unix"] = int(time.time())
    if (results / sname).exists():
        (results / sname).replace(results / (sname + "." + time.strftime("%Y%m%d-%H%M%S") + ".prev"))
    (results / sname).write_text(json.dumps(status, indent=1))
    mirror(results / sname, mdir)
    (results / (sname + ".partial")).unlink(missing_ok=True)
    print(f"\nwrote {results / sname}")
    bad = [j["job"] for j in status["jobs"] if not str(j.get("state", "")).startswith(("ok", "skipped"))]
    print("jobs with problems:", bad if bad else "none")


if __name__ == "__main__":
    main()
