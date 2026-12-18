#!/usr/bin/env python3
"""Generate colab/lfqlm_gpu_batch_a.ipynb (nbformat 4, no outputs). Stdlib only.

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

Not yet run on a real GPU by the author. If a cell fails, read the error, fix or skip that step, and see `docs/GPU_BATCH_A.md` (Troubleshooting).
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

nb = {
    "cells": cells,
    "metadata": {
        "colab": {"name": "lfqlm_gpu_batch_a.ipynb", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, c in enumerate(cells):
    c["id"] = f"cell{i:02d}"

out = Path(__file__).with_name("lfqlm_gpu_batch_a.ipynb")
out.write_text(json.dumps(nb, indent=1) + "\n")
print("wrote", out)
