"""Parallel experiment scheduler.

Runs a list of (algorithm, seed) jobs, each in its own process and its own TraCI
port, and writes one log per job.  Results land in results/raw/<algo><tag>/seed<k>/.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

DEFAULT_JOBS = [
    ("bh_mtcrl", 0), ("bh_mtcrl", 1), ("bh_mtcrl", 2),
    ("mt_no_behavior", 0), ("mt_no_behavior", 1),
    ("shared_reward", 0), ("shared_reward", 1),
    ("independent", 0), ("independent", 1),
    ("no_counterfactual", 0), ("no_counterfactual", 1),
    ("no_feedback", 0), ("no_carbon", 0), ("no_multiscale", 0),
]


def run_one(algo: str, seed: int, port: int, episodes: int, end: int, tag: str,
            eval_end: int, extra: str = "") -> dict:
    name = f"{algo}{tag}_s{seed}"
    log = ROOT / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [PY, str(ROOT / "scripts" / "run_experiment.py"), "--algo", algo, "--seed", str(seed),
           "--episodes", str(episodes), "--end", str(end), "--mode", "edge",
           "--tag", tag, "--port", str(port), "--save-every", "10"]
    if extra:
        cmd += extra.split()
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env)
    # evaluate the trained checkpoint on the evaluation horizon
    return {"job": name, "rc": rc, "wall": round(time.time() - t0, 1), "log": str(log)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--end", type=int, default=1800)
    ap.add_argument("--tag", default="_m30")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--base-port", type=int, default=8813)
    ap.add_argument("--jobs", default="")
    ap.add_argument("--extra", default="", help="extra args forwarded to run_experiment.py")
    ap.add_argument("--beta-cf", default=None)
    ap.add_argument("--cf-warmup", default=None)
    args = ap.parse_args()
    extra = args.extra
    if args.beta_cf is not None:
        extra += f" --beta-cf {args.beta_cf}"
    if args.cf_warmup is not None:
        extra += f" --cf-warmup {args.cf_warmup}"
    if args.jobs:
        jobs = [(a, int(s)) for a, s in (j.split(":") for j in args.jobs.split(","))]
    else:
        jobs = DEFAULT_JOBS
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, a, s, args.base_port + i, args.episodes, args.end,
                          args.tag, args.end, extra): (a, s) for i, (a, s) in enumerate(jobs)}
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    print("ALL DONE", len(results))


if __name__ == "__main__":
    main()


