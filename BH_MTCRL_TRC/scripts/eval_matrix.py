"""Batch evaluation driver: schedules one process per (method, test seed).

All methods are evaluated on the same test seeds, so the vehicle fleet realisation is
identical across methods and comparisons are paired.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run_one(spec_path, out_dir, label, seed, port):
    out = Path(out_dir) / f"{label}_s{seed}.json"
    if out.exists():
        return {"label": label, "seed": seed, "skipped": True}
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [PY, str(ROOT / "scripts" / "eval_one.py"), "--spec", spec_path,
           "--label", label, "--test-seed", str(seed), "--port", str(port),
           "--out", str(out)]
    r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    if r.returncode != 0:
        return {"label": label, "seed": seed, "error": r.stderr[-600:]}
    return {"label": label, "seed": seed, "ok": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--base-port", type=int, default=8813)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    spec = json.load(open(args.spec, encoding="utf-8"))
    methods = [m for m in spec["methods"]
               if not args.only or m["label"] in {s.strip() for s in args.only.split(",")}]
    out_dir = ROOT / spec["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(m["label"], s) for m in methods for s in spec["test_seeds"]]
    print(f"{len(jobs)} jobs", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, str(ROOT / args.spec), str(out_dir), lab, s,
                          args.base_port + i % args.workers): (lab, s)
                for i, (lab, s) in enumerate(jobs)}
        for f in as_completed(futs):
            r = f.result()
            if r.get("error"):
                print("FAIL", r["label"], r["seed"], r["error"][-300:], flush=True)
            else:
                print("done", r["label"], r["seed"], flush=True)
    rows = [json.load(open(p, encoding="utf-8")) for p in sorted(Path(out_dir).glob("*.json"))
            if p.name != "eval_rows.json" and not p.name.endswith(".edges.json")
            and "method" in json.load(open(p, encoding="utf-8"))]
    json.dump(rows, open(Path(out_dir) / "eval_rows.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("total rows", len(rows))


if __name__ == "__main__":
    main()
