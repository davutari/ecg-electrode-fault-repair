"""Runs the commands of a job file side by side in code/certificate. A line: name | arguments of python. A line "wait" waits for all jobs before it; a failed job stops the blocks after it.
All steps that take hours keep what they have finished, so a list can be started again after a stop.
Usage: python code/jobs/run_jobs.py code/jobs/1_development.txt <folder for the logs> [--jobs 7] [--threads 1]
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("file", type=Path)
ap.add_argument("logs", type=Path)
ap.add_argument("--jobs", type=int, default=7)
ap.add_argument("--threads", type=int, default=1)
a = ap.parse_args()
env = dict(os.environ, PYTHONUTF8="1", **{f"{q}_NUM_THREADS": str(a.threads) for q in ("OMP", "MKL", "OPENBLAS")})
here = Path(__file__).resolve().parents[1] / "certificate"
a.logs.mkdir(parents=True, exist_ok=True)


def run(line):
    name, args = (q.strip() for q in line.split("|", 1))
    t = time.time()
    with open(a.logs / f"{name}.txt", "w", encoding="utf-8") as f:
        code = subprocess.run([sys.executable, *args.split()], cwd=here, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"{'FAILED ' if code else ''}{name} {time.time() - t:.0f} s", flush=True)
    return code


blocks = [[]]
for q in a.file.read_text(encoding="utf-8").splitlines():
    q = q.strip()
    if q == "wait":
        blocks.append([])
    elif q and not q.startswith("#"):
        blocks[-1].append(q)
for b in blocks:
    with ThreadPoolExecutor(a.jobs) as pool:
        bad = [q.split("|")[0].strip() for q, c in zip(b, pool.map(run, b)) if c]
    if bad:
        sys.exit(f"stopped, failed: {bad}")
print("finished")
