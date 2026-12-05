"""Tune the two free parameters of the max-pressure baseline.

Max pressure has a downstream weighting ``beta`` and a switching margin.  Both
are properties of the *baseline*, not of the proposed method, so they are tuned
here on a single seed and the resulting configuration is used unchanged in every
reported comparison.  Tuning on one seed prevents the baseline from being
advantaged by averaging over the test seeds.

    python scripts/tune_max_pressure.py --seed 0 --end 3600
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bhmtcrl.config import dump_json, load_config  # noqa: E402
from bhmtcrl.trainer import Trainer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--end", type=int, default=3600)
    ap.add_argument("--betas", default="0.5,1.0")
    ap.add_argument("--margins", default="0.0,0.5,1.0")
    ap.add_argument("--out", default="results/statistics/mp_tuning.json")
    args = ap.parse_args()

    rows = []
    for beta in [float(x) for x in args.betas.split(",")]:
        for margin in [float(x) for x in args.margins.split(",")]:
            cfg = load_config("configs/default.yaml")
            cfg["sim"]["end"] = args.end
            cfg["sim"]["clearance"] = 1200
            cfg["emission"]["mode"] = "edge"
            cfg["signal"]["mp_beta"] = beta
            cfg["signal"]["mp_margin"] = margin
            tr = Trainer(cfg, algo="max_pressure", seed=args.seed, tag="_mptune")
            ev = tr.evaluate(1, deterministic=True)
            tr.env.close()
            rows.append({"beta": beta, "margin": margin, "co2_kg": ev["co2_kg"],
                         "ttt_veh_h": ev["ttt_veh_h"], "completed": ev["completed"],
                         "mean_queue": ev["mean_queue"]})
            print(json.dumps(rows[-1]), flush=True)
    best = min(rows, key=lambda r: r["co2_kg"])
    dump_json({"seed": args.seed, "end": args.end, "grid": rows, "best": best},
              str(ROOT / args.out))
    print("best", json.dumps(best))


if __name__ == "__main__":
    main()
