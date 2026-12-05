"""Unified experiment entry point.

Examples
--------
python scripts/run_experiment.py --algo fixed_time --episodes 0 --tag pilot
python scripts/run_experiment.py --algo bh_mtcrl --episodes 40 --seed 0 --end 1200
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bhmtcrl.config import dump_json, load_config, project_path  # noqa: E402
from bhmtcrl.trainer import Trainer  # noqa: E402


def build_cfg(args):
    cfg = load_config(args.config)
    if args.end:
        cfg["sim"]["end"] = args.end
        cfg["sim"]["clearance"] = max(300, int(args.end * 0.25))
    if args.mode:
        cfg["emission"]["mode"] = args.mode
    if args.p_av is not None:
        cfg["composition"]["p_av"] = args.p_av
    if args.agg is not None:
        cfg["composition"]["agg_share_hdv"] = args.agg
    if args.demand:
        cfg["demand"]["depart_scale"] = args.demand
    if args.lr:
        cfg["learning"]["lr"] = args.lr
    if args.beta_cf is not None:
        cfg["learning"]["beta_cf"] = args.beta_cf
    if args.cf_warmup is not None:
        cfg["learning"]["cf_warmup"] = args.cf_warmup
    if args.episodes is not None:
        cfg["_episodes"] = args.episodes
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="bh_mtcrl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=0)
    ap.add_argument("--eval-episodes", type=int, default=1)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--mode", default="")
    ap.add_argument("--p-av", dest="p_av", type=float, default=None)
    ap.add_argument("--agg", type=float, default=None)
    ap.add_argument("--demand", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--resume", default="")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--beta-cf", dest="beta_cf", type=float, default=None)
    ap.add_argument("--cf-warmup", dest="cf_warmup", type=int, default=None)
    args = ap.parse_args()

    cfg = build_cfg(args)
    if args.port:
        cfg["sim"]["port"] = args.port
    name = f"{args.algo}{args.tag}"
    out = project_path("results", "raw", name, f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    tr = Trainer(cfg, algo=args.algo, seed=args.seed, out_dir=out)
    if args.resume:
        tr.load(args.resume)
        print("resumed from", args.resume, "episode", tr.episode)
    t0 = time.time()
    if args.episodes > 0:
        tr.train(args.episodes, save_every=args.save_every)
        tr.save("final")
        dump_json(tr.history, os.path.join(out, "history.json"))
    ev = tr.evaluate(max(args.eval_episodes, 1))
    rows = ev.pop("_rows", [])
    ev["wall_s"] = time.time() - t0
    ev["config"] = {"end": cfg["sim"]["end"], "p_av": cfg["composition"]["p_av"],
                    "agg": cfg["composition"]["agg_share_hdv"],
                    "demand": cfg["demand"]["depart_scale"],
                    "emission_mode": cfg["emission"]["mode"]}
    dump_json(ev, os.path.join(out, "eval.json"))
    if rows:
        dump_json(rows, os.path.join(out, "eval_rows.json"))
    print(json.dumps({k: v for k, v in ev.items() if isinstance(v, float)}, indent=1))
    tr.env.close()


if __name__ == "__main__":
    main()

