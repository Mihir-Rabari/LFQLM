#!/usr/bin/env python3
"""GPU Batch A runner for Google Colab (or any single NVIDIA GPU box).

Picks a run plan from the GPU (name, VRAM, compute capability), starts one
server per job (llama.cpp or vLLM), waits until it is ready, runs the same
lfqlm-bench / needle.py commands as docs/GPU_BATCH_A.md, writes small JSON
files into results/, and stops the server. Stdlib only.

  python3 colab/run_batch_a.py --plan-only --gpu T4     # print the plan, no GPU needed
  python3 colab/run_batch_a.py --dry-run                # all commands against `lfqlm-bench mock`
  python3 colab/run_batch_a.py                          # real run (needs a GPU, see the notebook)

Nothing here was run on a real GPU when it was written. See docs/GPU_BATCH_A.md.
"""
import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLAMA_TAG = "b6000"
QWEN_GGUF_REPO = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
Q4 = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
Q8 = "Qwen3-4B-Instruct-2507-Q8_0.gguf"
HF_BASE = "Qwen/Qwen3-4B-Instruct-2507"
HF_AWQ = "Eslzzyl/Qwen3-4B-Instruct-2507-AWQ"
PORT = 8181
NEEDLE_LENGTHS = "12000,24000,42000"  # about 9K, 18K, 32K true tokens
LLAMA_CTX = 34816  # 32K needle prompt (~31.5K true tokens) plus answer
VLLM_CTX = 32768

# Known GPUs for --gpu simulation: (compute capability, VRAM in MiB).
KNOWN = {
    "T4": (7.5, 15360),
    "L4": (8.9, 23034),
    "A100": (8.0, 40960),
    "H100": (9.0, 81559),
}


def detect_gpu():
    """Return dict(name, vram_mib, cc) from nvidia-smi, or None."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    name, mem, cc, drv = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
    return {"name": name, "vram_mib": int(float(mem)), "cc": float(cc), "driver": drv}


def simulated_gpu(label):
    key = next((k for k in KNOWN if k.lower() in label.lower()), None)
    if key is None:
        sys.exit(f"--gpu must contain one of {', '.join(KNOWN)}")
    cc, mem = KNOWN[key]
    return {"name": f"{key} (simulated)", "vram_mib": mem, "cc": cc, "driver": "n/a"}


def capabilities(gpu, include_vllm=False):
    """Decide what this GPU can run. Rules are from docs/GPU_BATCH_A.md, not measured."""
    cc, gib = gpu["cc"], gpu["vram_mib"] / 1024
    caps = {
        "llama": gib >= 12,
        "llama_q8_weights": gib >= 8,
        "bf16": cc >= 8.0,
        "fp8_weights_native": cc >= 8.9,
        "vllm": (cc >= 8.0 and gib >= 22) or (include_vllm and gib >= 14),
        "vllm_fp8_weights": cc >= 8.0 and gib >= 22,  # A100 (8.0): weight-only FP8, unverified
        "vllm_fp8_kv": cc >= 8.0 and gib >= 22,
    }
    caps["notes"] = []
    if cc < 8.0:
        caps["notes"].append("compute capability < 8.0: no bf16, no FP8, no FlashAttention-2")
    if cc < 8.0 and caps["vllm"]:
        caps["notes"].append("vLLM on this GPU is opt-in (--include-vllm) and untested; fp16 and AWQ only")
    if cc < 8.0 and not caps["vllm"]:
        caps["notes"].append("vLLM runs skipped by default on this GPU; E10 is covered by GGUF Q4_K_M vs Q8_0")
    if cc == 8.0:
        caps["notes"].append("FP8 weights on A100 would be weight-only (no native FP8); tried, may fail")
    return caps


# A task is (task_name, [result prefixes]). The first prefix is the file written;
# the others get a copy (one measurement counted for two experiments).
def bench_tasks(prefix_list):
    return [("bench_free", prefix_list), ("bench_line", prefix_list),
            ("bench_verbose", prefix_list), ("eval_line", prefix_list)]


def build_plan(caps):
    jobs = []
    if caps["llama"]:
        jobs.append({
            "name": "llama-q4-kvf16", "engine": "llama", "model": Q4,
            "args": ["-ngl", "99", "-c", str(LLAMA_CTX), "-fa", "-np", "1"],
            "tasks": [
                ("bench_free", ["exp-e10-1-llama-Q4_K_M"]),
                ("bench_line", ["exp-e10-1-llama-Q4_K_M"]),
                ("bench_verbose", ["exp-e10-1-llama-Q4_K_M"]),
                ("eval_line", ["exp-e7-1-llama-kvf16", "exp-e10-1-llama-Q4_K_M", "exp-e6-3-gpu-llama-nogrammar"]),
                ("needle", ["exp-e7-1-llama-kvf16"]),
                ("trace", ["exp-e5-3-gpu-llama"]),
                ("bench_line_grammar", ["exp-e6-3-gpu-llama"]),
                ("eval_line_grammar", ["exp-e6-3-gpu-llama"]),
            ]})
        for kv in ("q8_0", "q4_0"):
            jobs.append({
                "name": f"llama-q4-kv{kv}", "engine": "llama", "model": Q4,
                "args": ["-ngl", "99", "-c", str(LLAMA_CTX), "-fa", "-np", "1", "-ctk", kv, "-ctv", kv],
                "tasks": [("bench_line", [f"exp-e7-1-llama-kv{kv}"]),
                          ("eval_line", [f"exp-e7-1-llama-kv{kv}"]),
                          ("needle", [f"exp-e7-1-llama-kv{kv}"])]})
    if caps["llama_q8_weights"]:
        jobs.append({
            "name": "llama-q8_0-kvf16", "engine": "llama", "model": Q8,
            "args": ["-ngl", "99", "-c", "8192", "-fa", "-np", "1"],
            "tasks": bench_tasks(["exp-e10-1-llama-Q8_0"])})
    if caps["vllm"]:
        half = [] if caps["bf16"] else ["--dtype", "half"]
        base = ["--max-model-len", str(VLLM_CTX), "--gpu-memory-utilization", "0.85",
                "--served-model-name", "default"] + half
        jobs.append({
            "name": "vllm-base-prefixcache", "engine": "vllm", "model": HF_BASE, "args": base,
            "tasks": bench_tasks(["exp-e10-1-vllm-base"]) + [
                ("trace", ["exp-e5-3-gpu-vllm-prefix-on"]),
                ("needle", ["exp-e7-1-vllm-kvauto"])]})
        jobs.append({
            "name": "vllm-base-noprefixcache", "engine": "vllm", "model": HF_BASE,
            "args": base + ["--disable-prefix-caching"],
            "tasks": [("trace", ["exp-e5-3-gpu-vllm-prefix-off"])]})
        if caps["vllm_fp8_weights"]:
            jobs.append({
                "name": "vllm-fp8-weights", "engine": "vllm", "model": HF_BASE,
                "args": base + ["--quantization", "fp8"],
                "tasks": bench_tasks(["exp-e10-1-vllm-fp8"])})
        if caps["vllm_fp8_kv"]:
            jobs.append({
                "name": "vllm-fp8-kv", "engine": "vllm", "model": HF_BASE,
                "args": base + ["--kv-cache-dtype", "fp8"],
                "tasks": [("bench_line", ["exp-e7-1-vllm-kvfp8"]), ("eval_line", ["exp-e7-1-vllm-kvfp8"]),
                          ("needle", ["exp-e7-1-vllm-kvfp8"])]})
        jobs.append({
            "name": "vllm-awq", "engine": "vllm", "model": HF_AWQ,
            "args": ["--max-model-len", str(VLLM_CTX), "--gpu-memory-utilization", "0.85",
                     "--served-model-name", "default", "--dtype", "half"],
            "tasks": bench_tasks(["exp-e10-1-vllm-awq"])})
    return jobs


def print_plan(gpu, caps, jobs):
    print(f"GPU: {gpu['name']}  VRAM {gpu['vram_mib']} MiB  compute capability {gpu['cc']}")
    for n in caps["notes"]:
        print(f"note: {n}")
    print("capabilities:", ", ".join(f"{k}={v}" for k, v in caps.items() if k != "notes"))
    if not jobs:
        print("no runs fit this GPU")
    for j in jobs:
        print(f"- job {j['name']} [{j['engine']}] model {j['model']}")
        print(f"    server args: {' '.join(j['args'])}")
        for t, pre in j["tasks"]:
            print(f"    task {t} -> results/{pre[0]}-{t}.json" + (f" (+{len(pre) - 1} copies)" if len(pre) > 1 else ""))


# ---- execution ----

def bench_bin():
    return str(ROOT / "target" / "release" / "lfqlm-bench")


def task_cmd(task, url, results):
    b = bench_bin()
    g = str(ROOT / "grammars" / "line.gbnf")
    ev = str(ROOT / "eval" / "actions-large.jsonl")
    tr = str(ROOT / "traces" / "browser-20turn.json")
    needle = ["python3", str(ROOT / "scripts" / "needle.py"), "--url", url, "--lengths", NEEDLE_LENGTHS,
              "--depths", "0.1,0.5,0.9", "--max-tokens", "24", "--timeout", "1800"]
    run = [b, "run", "--url", url, "-n", "20", "--warmup", "3", "--output", "json", "--timeout-s", "300"]
    table = {
        "bench_free": run + ["--max-tokens", "128"],
        "bench_line": run + ["--max-tokens", "32", "--action-format", "line"],
        "bench_verbose": run + ["--max-tokens", "64", "--action-format", "verbose-json"],
        "bench_line_grammar": run + ["--max-tokens", "32", "--action-format", "line", "--grammar-file", g],
        "eval_line": [b, "eval", "--url", url, "--eval-file", ev, "--action-format", "line", "--output", "json"],
        "eval_line_grammar": [b, "eval", "--url", url, "--eval-file", ev, "--action-format", "line",
                              "--grammar-file", g, "--output", "json"],
        "trace": [b, "trace", "--url", url, "--trace", tr, "--output", "json"],
        "needle": needle,
    }
    return table[task]


def ready(engine, port, dry):
    if dry:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return True
        except OSError:
            return False
    path = "/health" if engine == "llama" else "/v1/models"
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def server_cmd(job, dry):
    if dry:
        return [bench_bin(), "mock", "--listen", f"127.0.0.1:{PORT}", "--first-token-ms", "2", "--token-ms", "1"]
    if job["engine"] == "llama":
        exe = ROOT / ".work" / f"llama.cpp-{LLAMA_TAG}" / "build" / "bin" / "llama-server"
        return [str(exe), "-m", str(ROOT / "models" / job["model"]), "--host", "127.0.0.1",
                "--port", str(PORT)] + job["args"]
    vllm = ROOT / ".work" / "venv-vllm" / "bin" / "vllm"
    return [str(vllm), "serve", job["model"], "--host", "127.0.0.1", "--port", str(PORT)] + job["args"]


def tail(path, n=40):
    try:
        return Path(path).read_text(errors="replace").splitlines()[-n:]
    except OSError:
        return []


def run_job(job, results, logdir, dry, skip_existing, status):
    jr = {"job": job["name"], "engine": job["engine"], "model": job["model"], "args": job["args"], "tasks": {}}
    status["jobs"].append(jr)
    todo = [(t, p) for t, p in job["tasks"]
            if not (skip_existing and (results / f"{p[0]}-{t}.json").exists())]
    if not todo:
        jr["state"] = "skipped (results exist)"
        return
    model_file = ROOT / "models" / job["model"]
    if job["engine"] == "llama" and not dry and not model_file.exists():
        jr["state"] = f"failed: missing {model_file}"
        return
    log = logdir / f"{job['name']}.server.log"
    cmd = server_cmd(job, dry)
    print(f"\n=== job {job['name']}: starting server: {' '.join(cmd)}", flush=True)
    with open(log, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.time() + (30 if dry else 1200)
            while not ready(job["engine"], PORT, dry):
                if proc.poll() is not None:
                    jr["state"] = f"failed: server exited with {proc.returncode}"
                    jr["server_log_tail"] = tail(log)
                    return
                if time.time() > deadline:
                    jr["state"] = "failed: server not ready in time"
                    jr["server_log_tail"] = tail(log)
                    return
                time.sleep(2)
            jr["state"] = "ok"
            url = f"http://127.0.0.1:{PORT}"
            for t, prefixes in todo:
                out = results / f"{prefixes[0]}-{t}.json"
                cmd_t = task_cmd(t, url, results)
                if t == "needle":
                    cmd_t += ["--out", str(out)]
                print(f"--- task {t}: {' '.join(cmd_t)}", flush=True)
                t0 = time.time()
                p = subprocess.run(cmd_t, capture_output=True, text=True)
                if t != "needle":
                    out.write_text(p.stdout)
                ok = p.returncode == 0 and out.exists() and out.stat().st_size > 0
                for extra in prefixes[1:]:
                    if ok:
                        shutil.copyfile(out, results / f"{extra}-{t}.json")
                info = {"ok": ok, "seconds": round(time.time() - t0, 1), "file": out.name}
                if not ok:
                    if out.exists():
                        # keep failed output out of the way so --skip-existing reruns the task
                        out.replace(out.with_suffix(".json.failed"))
                        info["file"] = out.name + ".failed"
                    info["stderr_tail"] = p.stderr.splitlines()[-15:]
                    jr["state"] = "partial"
                jr["tasks"][t] = info
                print(f"    {'ok' if ok else 'FAILED'} in {info['seconds']} s", flush=True)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            jr["server_log_tail"] = tail(log)
            time.sleep(3)  # let the GPU memory free before the next job


def versions():
    v = {}
    for k, cmd in {"git_commit": ["git", "rev-parse", "HEAD"],
                   "nvcc": ["nvcc", "--version"],
                   "python": [sys.executable, "--version"]}.items():
        try:
            v[k] = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=30).stdout.strip().splitlines()[-1]
        except Exception:
            v[k] = None
    vp = ROOT / ".work" / "venv-vllm" / "bin" / "python"
    if vp.exists():
        try:
            v["vllm"] = subprocess.run([str(vp), "-c", "import vllm;print(vllm.__version__)"],
                                       capture_output=True, text=True, timeout=120).stdout.strip()
        except Exception:
            v["vllm"] = None
    v["llama_cpp_tag"] = LLAMA_TAG
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan-only", action="store_true", help="print the plan and exit (no GPU needed)")
    ap.add_argument("--dry-run", action="store_true",
                    help="run every command against `lfqlm-bench mock`, write to a scratch results dir")
    ap.add_argument("--gpu", help="simulate a GPU: T4, L4, A100 or H100 (plan-only and dry-run)")
    ap.add_argument("--include-vllm", action="store_true", help="try vLLM on GPUs where it is off by default (T4)")
    ap.add_argument("--only", help="comma list of job names to run (see --plan-only)")
    ap.add_argument("--skip-existing", action="store_true", help="skip tasks whose result file exists")
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    a = ap.parse_args()

    gpu = simulated_gpu(a.gpu) if a.gpu else detect_gpu()
    if gpu is None:
        if a.plan_only or a.dry_run:
            gpu = simulated_gpu("T4")
            print("no GPU found, using simulated T4 for the plan")
        else:
            sys.exit("nvidia-smi found no GPU. In Colab: Runtime > Change runtime type > GPU. "
                     "Use --plan-only or --dry-run to test without one.")
    caps = capabilities(gpu, a.include_vllm)
    jobs = build_plan(caps)
    if a.only:
        want = set(a.only.split(","))
        jobs = [j for j in jobs if j["name"] in want]
    print_plan(gpu, caps, jobs)
    if a.plan_only:
        return

    results = Path(a.results_dir)
    if a.dry_run:
        results = ROOT / ".work" / "dry-run-results"
        shutil.rmtree(results, ignore_errors=True)
    results.mkdir(parents=True, exist_ok=True)
    logdir = ROOT / ".work" / "gpu-logs"
    logdir.mkdir(parents=True, exist_ok=True)
    if not Path(bench_bin()).exists():
        sys.exit(f"{bench_bin()} missing: run `cargo build --release` first")

    status = {"gpu": gpu, "capabilities": caps, "versions": versions(), "dry_run": a.dry_run,
              "started_unix": int(time.time()), "jobs": []}
    for j in jobs:
        run_job(j, results, logdir, a.dry_run, a.skip_existing, status)
    status["finished_unix"] = int(time.time())
    name = "exp-batch-a-dry-run-status.json" if a.dry_run else "exp-batch-a-gpu-status.json"
    if (results / name).exists():  # keep the status of an earlier (interrupted) run
        (results / name).replace(results / (name + "." + time.strftime("%Y%m%d-%H%M%S") + ".prev"))
    (results / name).write_text(json.dumps(status, indent=1))
    print(f"\nwrote {results / name}")
    failed = [j["job"] for j in status["jobs"] if not str(j.get("state", "")).startswith(("ok", "skipped"))]
    print("jobs with problems:", failed if failed else "none")


if __name__ == "__main__":
    main()
