#!/usr/bin/env python3
"""Generate colab/lfqlm_gpu_batch_a.ipynb, lfqlm_gpu_batch_a2.ipynb and lfqlm_e9_qlora.ipynb
(nbformat 4, no outputs). Stdlib only.

  python3 colab/make_notebook.py

Edit the cells below, not the .ipynb, so that cells stay reviewable.
"""
import json
from pathlib import Path

REPO_URL = "https://github.com/Mihir-Rabari/LFQLM.git"
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""
# LFQLM GPU Batch A on Colab

Runs the GPU parts of experiments E5 (prefix cache), E6 (grammar), E7 (KV cache quantisation) and E10 (weight quantisation) on the Qwen3-4B-Instruct-2507 model and writes small JSON files to `results/`.

1. **Runtime > Change runtime type > pick a GPU** (T4 is the free one; L4 and A100 need a paid plan). Then **Runtime > Run all**.
2. The notebook picks the runs that fit your GPU. Nothing needs a secret except the optional push at the end.
3. At the end it offers a zip download. Pushing to GitHub is optional and asks for a token that is kept only in memory.

Ran end to end on a free Colab T4 on 2026-12-19 (llama.cpp only). If a cell fails, read the error, fix or skip that step, and see `docs/GPU_BATCH_A.md` (Troubleshooting).
""")

code(f"""
# 1. Get the code
import os, subprocess
REPO_URL = "{REPO_URL}"
if not os.path.exists("/content/LFQLM"):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "/content/LFQLM"], check=True)
os.chdir("/content/LFQLM")
print(subprocess.run(["git", "log", "--oneline", "-3"], capture_output=True, text=True).stdout)
""")

code("""
# 2. Detect the GPU and show which runs fit it (no downloads yet)
import subprocess
r = subprocess.run(["python3", "colab/run_batch_a.py", "--plan-only"], capture_output=True, text=True)
print(r.stdout, r.stderr)
assert r.returncode == 0, "No GPU found. Use Runtime > Change runtime type > GPU, then rerun."
""")

code("""
# 3. Options. INCLUDE_VLLM: "auto" installs vLLM only on GPUs with compute capability 8.0 or higher
#    (L4, A100, H100). Set True to also try vLLM on a T4 (untested, big download), False to skip it.
INCLUDE_VLLM = "auto"
SKIP_Q8_GGUF = False   # True saves 4 GB of download and skips the Q8_0 weight run
""")

code("""
# 4. Install and build (Rust, lfqlm-bench, llama.cpp with CUDA, model files). Takes a while; the log streams below.
import subprocess
cc = float(subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.split()[0])
with_vllm = (cc >= 8.0) if INCLUDE_VLLM == "auto" else bool(INCLUDE_VLLM)
args = ["bash", "colab/setup_colab.sh"] + (["--with-vllm"] if with_vllm else []) + (["--skip-q8"] if SKIP_Q8_GGUF else [])
print("running:", " ".join(args))
p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="")
assert p.wait() == 0, "setup failed, read the last lines above"
""")

code("""
# 5. Run the experiments. Each job starts a server, runs the benchmarks, stops the server.
#    Failed jobs are recorded in results/exp-batch-a-gpu-status.json and the run continues.
import subprocess
args = ["python3", "-u", "colab/run_batch_a.py", "--skip-existing"] + (["--include-vllm"] if with_vllm and cc < 8.0 else [])
p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="")
print("exit code", p.wait())
""")

code("""
# 6. Quick look at what worked
import json, glob
st = json.load(open("results/exp-batch-a-gpu-status.json"))
for j in st["jobs"]:
    print(j["job"], "->", j.get("state"), {t: v["ok"] for t, v in j["tasks"].items()})
print(len(glob.glob("results/exp-*gpu*")) + len(glob.glob("results/exp-e7-1-*")) + len(glob.glob("results/exp-e10-1-*")), "result files")
""")

code("""
# 7. Zip the results for download (works on every plan)
import glob, os, shutil, time
os.makedirs("/content/out", exist_ok=True)
keep = ["results/exp-batch-a-gpu-status.json"] + glob.glob("results/exp-e5-3-gpu-*") + glob.glob("results/exp-e6-3-gpu-*") \\
     + glob.glob("results/exp-e7-1-*") + glob.glob("results/exp-e10-1-*")
stage = "/content/out/lfqlm-batch-a-results"
shutil.rmtree(stage, ignore_errors=True)
os.makedirs(stage + "/results")
for f in sorted(set(keep)):
    if os.path.exists(f):
        shutil.copy(f, stage + "/results/")
for f in glob.glob(".work/gpu-logs/*.log"):
    os.makedirs(stage + "/logs", exist_ok=True)
    shutil.copy(f, stage + "/logs/")
zip_path = shutil.make_archive("/content/lfqlm-batch-a-results-" + time.strftime("%Y%m%d-%H%M%S"), "zip", "/content/out")
print(zip_path, os.path.getsize(zip_path) // 1024, "KiB")
try:
    from google.colab import files
    files.download(zip_path)
except ImportError:
    print("not on Colab: copy the zip by hand")
""")

code("""
# 8. OPTIONAL: push the results to a new branch on GitHub. Skip this cell if you only want the zip.
#    Create a fine-grained token at github.com/settings/personal-access-tokens: only this repository,
#    permission Contents: Read and write. The token is typed into a hidden prompt, passed to git through
#    an environment variable for one command, and is never saved in the notebook, the repo or the git config.
#    Delete the token on GitHub afterwards.
import getpass, os, subprocess
try:
    os.environ["LFQLM_GITHUB_TOKEN"] = getpass.getpass("GitHub token (hidden, leave empty to skip): ")
    if os.environ["LFQLM_GITHUB_TOKEN"]:
        r = subprocess.run(["python3", "colab/push_results.py"], capture_output=True, text=True)
        print(r.stdout, r.stderr)
finally:
    os.environ.pop("LFQLM_GITHUB_TOKEN", None)
""")

def write_nb(fname):
    nb = {
        "cells": cells,
        "metadata": {
            "colab": {"name": fname, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for i, c in enumerate(cells):
        c["id"] = f"cell{i:02d}"
    out = Path(__file__).with_name(fname)
    out.write_text(json.dumps(nb, indent=1) + "\n")
    print("wrote", out)


write_nb("lfqlm_gpu_batch_a.ipynb")


# ---------------------------------------------------------------------------------------------
# Notebook 2: GPU Batch A2 (second free-T4 batch)
cells = []

md("""
# LFQLM GPU Batch A2 (free Colab T4)

Second T4 batch for experiments E7 (KV cache quantisation) and E10 (decode speed). It fixes the gaps of Batch A:

- the **f16 KV job runs last**, so a decode-speed drift over the session (about 46 against 51.4 tok/s seen in Batch A) can be told apart from a KV effect
- every benchmark is **repeated** and every result goes to its own file (nothing is copied under a second name)
- it records the **real KV buffer size from the llama-server log**, free VRAM (`nvidia-smi`), GPU clocks and temperature, and the llama.cpp build line
- a **harder needle test** (`scripts/needle2.py`): 5 distractor facts, single and two-needle questions, 3 depths, 3 lengths, 2 repeats

**How to run:** Runtime > Change runtime type > **T4 GPU**, then Runtime > Run all. Expected time, estimated from Batch A timings and not yet measured: about 10 to 15 min setup (Rust build, llama.cpp CUDA build, 2.5 GB model download), then about 50 min of runs. Set `NEEDLE_REPEATS = 1` in the options cell to cut roughly 20 min.

The run is safe to repeat after a disconnect: finished tasks are skipped. With `USE_DRIVE = True` each result is also copied to Google Drive and restored on the next session.
""")

code(f"""
# 1. Get the code
import os, subprocess
REPO_URL = "{REPO_URL}"
if not os.path.exists("/content/LFQLM"):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "/content/LFQLM"], check=True)
os.chdir("/content/LFQLM")
print(subprocess.run(["git", "log", "--oneline", "-3"], capture_output=True, text=True).stdout)
r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version", "--format=csv"],
                   capture_output=True, text=True)
print(r.stdout, r.stderr)
assert r.returncode == 0, "No GPU found. Use Runtime > Change runtime type > T4 GPU, then rerun."
""")

code("""
# 2. Options
USE_DRIVE = True        # copy results to Google Drive after every task and restore them after a disconnect
NEEDLE_REPEATS = 2      # needle2 files per job (new seed each); 1 saves about 20 minutes in total
""")

code("""
# 3. Optional: mount Google Drive (a prompt appears). Results go to MyDrive/lfqlm-a2
import os
MIRROR = None
if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        MIRROR = "/content/drive/MyDrive/lfqlm-a2"
        os.makedirs(MIRROR, exist_ok=True)
    except Exception as e:
        print("Drive not available, continuing without it:", e)
print("mirror dir:", MIRROR)
""")

code("""
# 4. Install and build: Rust, lfqlm-bench, llama.cpp b6000 with CUDA for this GPU, Qwen3-4B Q4_K_M. The build cache
#    in .work is not kept between Colab sessions, so this runs again after a new session. The log streams below.
import subprocess
p = subprocess.Popen(["bash", "colab/setup_colab.sh", "--skip-q8"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="")
assert p.wait() == 0, "setup failed, read the last lines above"
""")

code("""
# 5. Show the plan (no downloads)
import subprocess
print(subprocess.run(["python3", "colab/run_batch_a2.py", "--plan-only"], capture_output=True, text=True).stdout)
""")

code("""
# 6. Run the jobs: q8_0 KV, q4_0 KV, then f16 KV last. Each job starts a server, runs the tasks, stops the server.
#    If the session disconnects, reconnect, rerun cells 1 to 4 and this cell: finished tasks are skipped.
import subprocess
args = ["python3", "-u", "colab/run_batch_a2.py", "--needle-repeats", str(NEEDLE_REPEATS)] + (["--mirror-dir", MIRROR] if MIRROR else [])
p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="")
print("exit code", p.wait())
""")

code("""
# 7. Table of what was measured
import subprocess
print(subprocess.run(["python3", "colab/summarize_a2.py"], capture_output=True, text=True).stdout)
""")

code("""
# 8. Zip results and server logs for download (works on every plan)
import glob, os, shutil, time
stage = "/content/out/lfqlm-a2-results"
shutil.rmtree(stage, ignore_errors=True)
os.makedirs(stage + "/results")
for f in glob.glob("results/exp-a2-*"):
    shutil.copy(f, stage + "/results/")
os.makedirs(stage + "/logs", exist_ok=True)
for f in glob.glob(".work/gpu-logs/a2-*.log"):
    shutil.copy(f, stage + "/logs/")
zip_path = shutil.make_archive("/content/lfqlm-a2-results-" + time.strftime("%Y%m%d-%H%M%S"), "zip", "/content/out")
print(zip_path, os.path.getsize(zip_path) // 1024, "KiB")
try:
    from google.colab import files
    files.download(zip_path)
except ImportError:
    print("not on Colab: copy the zip by hand")
""")

code("""
# 9. OPTIONAL: push the results to a new branch on GitHub (never main). Skip this cell if you only want the zip.
#    Use a fine-grained token limited to this repository with Contents: Read and write. It is typed into a hidden
#    prompt, handed to git for one command through an environment variable, and never saved. Delete it afterwards.
import getpass, os, subprocess
try:
    os.environ["LFQLM_GITHUB_TOKEN"] = getpass.getpass("GitHub token (hidden, leave empty to skip): ")
    if os.environ["LFQLM_GITHUB_TOKEN"]:
        r = subprocess.run(["python3", "colab/push_results.py", "--message", "chore: GPU Batch A2 raw results from Colab T4"],
                           capture_output=True, text=True)
        print(r.stdout, r.stderr)
finally:
    os.environ.pop("LFQLM_GITHUB_TOKEN", None)
""")

write_nb("lfqlm_gpu_batch_a2.ipynb")

# ---------------------------------------------------------------------------------------------
# Notebook 3: E9 QLoRA fine-tune
cells = []

md("""
# LFQLM E9: teach Qwen3-4B-Instruct-2507 the line action format (QLoRA on a free T4)

Question: after a short LoRA fine-tune, does the model answer in the compact line format (`click 12 left`, `type 7 hello`, `navigate https://...`, `scroll down 5`, `key Enter`) with a **short prompt** as accurately as the base model does with the long few-shot prompt?

What it logs, on the 185 held-out tasks of `eval/actions-large.jsonl` with the same exact-match scoring as `lfqlm-bench eval`:

| condition | prompt |
|---|---|
| `base-fewshot` | system prompt + 6 examples (what `lfqlm-bench eval` sends) |
| `base-zeroshot` | system prompt only |
| `tuned` | base + LoRA adapter, **no system prompt**, just the page and the task |

For each: exact match, valid rate, mean prompt tokens. The prompt-token saving is `base-fewshot` minus `tuned`. Training data (2400 rows) comes from `scripts/gen_sft_data.py` and is checked by `scripts/e9_check.py` for zero overlap with the eval tasks, eval pages and the six few-shot examples.

**Run:** Runtime > Change runtime type > **T4 GPU**, then Runtime > Run all. QLoRA: 4-bit NF4 base, fp16 compute (no bf16 on a T4), SDPA attention (no FlashAttention-2). Checkpoints and the adapter go to Google Drive, and training resumes after a disconnect. Expected time (an estimate, not measured on a GPU): 8 GB model download, 10 to 15 min for the baseline eval, 20 to 40 min training, 5 min tuned eval. Weights are never committed; the adapter is saved to Drive and offered as a zip.

**Not tested when this was written (no GPU was available):** the 4-bit load, fp16 training and memory use on the T4, the speed numbers above, bitsandbytes with the Colab torch build. Tested on CPU: data generation, overlap checks, prompt building, label masking, scorer, and the training and eval scripts on a random 2-layer model.
""")

code(f"""
# 1. GPU check and code
import os, subprocess
REPO_URL = "{REPO_URL}"
r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version", "--format=csv"], capture_output=True, text=True)
print(r.stdout, r.stderr)
assert r.returncode == 0, "No GPU found. Use Runtime > Change runtime type > T4 GPU, then rerun."
if not os.path.exists("/content/LFQLM"):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "/content/LFQLM"], check=True)
os.chdir("/content/LFQLM")
print(subprocess.run(["git", "log", "--oneline", "-3"], capture_output=True, text=True).stdout)
""")

code("""
# 2. Options and Google Drive (a permission prompt appears). Everything that must survive a disconnect goes to WORK.
EPOCHS = 2.0
import os
WORK = "/content/lfqlm-e9"
try:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = "/content/drive/MyDrive/lfqlm-e9"
except Exception as e:
    print("Drive not available: results and the adapter stay on this VM and are lost on disconnect.", e)
os.makedirs(WORK, exist_ok=True)
print("work dir:", WORK)
""")

code("""
# 3. Install pinned libraries. Colab's own torch is kept. Versions are the PyPI releases current when this was written
#    (transformers 5.27.1, peft 0.22.0, accelerate 1.16.0, bitsandbytes 0.51.0); not yet run on a Colab T4.
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "peft==0.22.0",
                    "accelerate==1.16.0", "bitsandbytes==0.51.0"], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
assert r.returncode == 0, "pip install failed, read the message above"
import torch, transformers, peft, accelerate, bitsandbytes
print("torch", torch.__version__, "cuda", torch.version.cuda, "| transformers", transformers.__version__, "| peft", peft.__version__,
      "| accelerate", accelerate.__version__, "| bitsandbytes", bitsandbytes.__version__)
print("bf16 supported:", torch.cuda.is_bf16_supported(), "(expected False on a T4)")
""")

code("""
# 4. Build the training data and run the CPU checks (overlap with the eval set, scorer, prompts). Fast.
import subprocess
for cmd in (["python3", "scripts/gen_sft_data.py", "--out-dir", WORK + "/data"],
            ["python3", "scripts/e9_check.py", "--data-dir", WORK + "/data"]):
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-2500:], r.stderr[-1500:])
    assert r.returncode == 0, "check failed: do not train on a set that fails these checks"
""")

code("""
# 5. Baseline eval before training (base-fewshot and base-zeroshot). Saved to WORK/results, skipped if already there.
import subprocess
p = subprocess.Popen(["python3", "-u", "scripts/e9_eval.py", "--out-dir", WORK + "/results", "--only", "base-fewshot,base-zeroshot"],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="")
assert p.wait() == 0, "baseline eval failed"
""")

code("""
# 6. Train. Checkpoints every 50 steps in WORK/adapter/ckpt; rerun this cell after a disconnect to resume.
import subprocess
p = subprocess.Popen(["python3", "-u", "scripts/e9_train.py", "--data-dir", WORK + "/data", "--out-dir", WORK + "/adapter",
                      "--epochs", str(EPOCHS)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="")
assert p.wait() == 0, "training failed, read the last lines above"
""")

code("""
# 7. Eval the fine-tuned model with the short prompt on the same held-out tasks
import subprocess
p = subprocess.Popen(["python3", "-u", "scripts/e9_eval.py", "--out-dir", WORK + "/results", "--only", "tuned",
                      "--adapter", WORK + "/adapter/final"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="")
assert p.wait() == 0, "tuned eval failed"
""")

code("""
# 8. Before and after
import json, os
rows = []
for name in ("base-fewshot", "base-zeroshot", "tuned"):
    f = f"{WORK}/results/exp-e9-1-{name}.json"
    if os.path.exists(f):
        d = json.load(open(f))
        rows.append((name, d["exact_rate"], d["valid_rate"], d["mean_prompt_tokens"], d["by_verb"], d.get("peak_gpu_mem_mib")))
print(f"{'condition':14} {'exact':>7} {'valid':>7} {'prompt tok':>11}  peak MiB")
for n, e, v, t, bv, m in rows:
    print(f"{n:14} {e:7.3f} {v:7.3f} {t:11.1f}  {m}")
by = {r[0]: r for r in rows}
if "base-fewshot" in by and "tuned" in by:
    a, b = by["base-fewshot"][3], by["tuned"][3]
    print(f"\\nprompt tokens per request: {a:.1f} -> {b:.1f}  (saves {a - b:.1f}, {100 * (a - b) / a:.1f}%)")
    print("exact-match change (tuned - few-shot): %+.3f" % (by["tuned"][1] - by["base-fewshot"][1]))
    for v in sorted(by["tuned"][4]):
        print(f"  {v:9} few-shot {by['base-fewshot'][4][v]}  tuned {by['tuned'][4][v]}")
""")

code("""
# 9. Package the small files for download: the adapter (LoRA only, no base weights), results and the training log.
import glob, os, shutil, time
stage = "/content/out/lfqlm-e9"
shutil.rmtree(stage, ignore_errors=True)
os.makedirs(stage + "/results")
for f in glob.glob(WORK + "/results/*.json") + [WORK + "/adapter/train_info.json"]:
    if os.path.exists(f):
        shutil.copy(f, stage + "/results/")
if os.path.exists(WORK + "/adapter/final"):
    shutil.copytree(WORK + "/adapter/final", stage + "/adapter")
zip_path = shutil.make_archive("/content/lfqlm-e9-" + time.strftime("%Y%m%d-%H%M%S"), "zip", "/content/out")
print(zip_path, round(os.path.getsize(zip_path) / 2**20, 1), "MiB (adapter size is whatever this prints; the results JSON are small)")
try:
    from google.colab import files
    files.download(zip_path)
except ImportError:
    print("not on Colab: copy the zip by hand")
""")

write_nb("lfqlm_e9_qlora.ipynb")
