#!/usr/bin/env python3
"""Commit results/ and push them to a new branch, using a GitHub token from the
environment variable LFQLM_GITHUB_TOKEN (the notebook sets it from getpass).

The token is never written into the repo, the remote URL or .git/config. It is
handed to git through a temporary GIT_ASKPASS script that only echoes the
environment variable; the script holds no secret and is deleted afterwards.

  LFQLM_GITHUB_TOKEN=... python3 colab/push_results.py [--branch NAME] [--remote-url URL]

The token needs write access to the repository (fine-grained token, Contents:
read and write, limited to this repo). Pushes a new branch, never main.
"""
import argparse
import os
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URL = "https://github.com/Mihir-Rabari/LFQLM.git"


def git(*args, env=None, check=True):
    return subprocess.run(["git", *args], cwd=ROOT, env=env, check=check, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default=time.strftime("colab-results-%Y%m%d-%H%M%S"))
    ap.add_argument("--remote-url", default=DEFAULT_URL)
    ap.add_argument("--message", default="chore: GPU Batch A raw results from Colab")
    a = ap.parse_args()
    if not os.environ.get("LFQLM_GITHUB_TOKEN"):
        sys.exit("set LFQLM_GITHUB_TOKEN in the environment first")
    if not a.remote_url.startswith("https://") or "@" in a.remote_url:
        sys.exit("remote URL must be plain https:// with no credentials in it")

    # only small JSON/text files from results/
    git("add", "--", "results")
    staged = git("diff", "--cached", "--name-only", "--", "results").stdout.split()
    big = [f for f in staged if (ROOT / f).exists() and (ROOT / f).stat().st_size > 5_000_000]
    if big:
        git("reset", "-q", "--", "results")
        sys.exit(f"refusing to commit files over 5 MB: {big}")
    if not staged:
        sys.exit("nothing new in results/ to commit")
    git("-c", "user.name=lfqlm-colab", "-c", "user.email=lfqlm-colab@users.noreply.github.com",
        "commit", "-q", "-m", a.message)

    with tempfile.TemporaryDirectory() as td:
        ask = Path(td) / "askpass.sh"
        ask.write_text('#!/bin/sh\ncase "$1" in\n*sername*) echo x-access-token ;;\n*) echo "$LFQLM_GITHUB_TOKEN" ;;\nesac\n')
        ask.chmod(ask.stat().st_mode | stat.S_IXUSR)
        env = dict(os.environ, GIT_ASKPASS=str(ask), GIT_TERMINAL_PROMPT="0")
        r = git("push", a.remote_url, f"HEAD:refs/heads/{a.branch}", env=env, check=False)
    msg = (r.stdout + r.stderr).replace(os.environ["LFQLM_GITHUB_TOKEN"], "***")
    print(msg)
    if r.returncode != 0:
        sys.exit("push failed (commit is still local; the zip download still works)")
    print(f"pushed to branch {a.branch}")


if __name__ == "__main__":
    main()
