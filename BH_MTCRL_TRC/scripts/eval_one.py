"""Evaluate one (method, test seed) pair and dump the metrics as JSON."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bhmtcrl.config import dump_json, load_config  # noqa: E402
from bhmtcrl.trainer import Trainer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--test-seed", type=int, required=True)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = json.load(open(args.spec, encoding="utf-8"))
    method = next(m for m in spec["methods"] if m["label"] == args.label)
    cfg = load_config(spec.get("config", "configs/default.yaml"))
    cfg["sim"]["end"] = spec.get("end", 1800)
    cfg["sim"]["clearance"] = spec.get("clearance", 600)
    cfg["emission"]["mode"] = spec.get("mode", "edge")
    if args.port:
        cfg["sim"]["port"] = args.port
    ov = dict(spec.get("overrides", {}))
    ov.update(method.get("overrides") or {})
    for key, path in (("p_av", ("composition", "p_av")), ("agg", ("composition", "agg_share_hdv")),
                      ("demand", ("demand", "depart_scale")),
                      ("controllable_share", ("composition", "controllable_share")),
                      ("connected_share", ("composition", "connected_share")),
                      ("route_interval", ("routing", "decision_interval"))):
        if key in ov:
            cfg[path[0]][path[1]] = ov[key]
    for key in ("attribute_classes", "mode", "interval"):
        if key in ov:
            cfg["emission"][key] = ov[key]
    tr = Trainer(cfg, algo=method["algo"], seed=args.test_seed, tag=spec.get("tag", ""))
    if method.get("ckpt"):
        tr.load(method["ckpt"])
    for k, v in (method.get("flags") or {}).items():
        if hasattr(tr.flags, k):
            setattr(tr.flags, k, v)
    t0 = time.time()
    ev = tr.evaluate(1, deterministic=True)
    ev.pop("_rows", None)
    tr.env.close()
    ev.update({"method": method["label"], "algo": method["algo"],
               "train_seed": method.get("train_seed"), "test_seed": args.test_seed,
               "wall_s": round(time.time() - t0, 1), "overrides": ov,
               "spec": os.path.basename(args.spec)})
    if spec.get("dump_edges"):
        dump_json({k: round(v, 4) for k, v in tr.env.edge_emission_kg.items()},
                  str(Path(args.out).with_suffix(".edges.json")))
    dump_json(ev, args.out)


if __name__ == "__main__":
    main()

