"""Stream the full Changsha grid x time style distribution (820 MB) and aggregate.

Produces data/processed/behavior_composition_full.json with trip-weighted style shares,
cell-level dispersion and per-intersection composition.
"""
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "behavior")
OUT = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT, exist_ok=True)

WIDE = os.path.join(RAW, "grid_time_style_distribution_wide_formal.csv")
MAP = os.path.join(RAW, "intersection_grid_mapping.csv")

USECOLS = ["grid_x", "grid_y", "time_bin", "total_trip_count",
           "calm_count", "neutral_count", "aggressive_count",
           "calm_share_formal", "neutral_share_formal", "aggressive_share_formal"]


def main():
    tot = np.zeros(3, dtype=np.int64)
    n_rows = 0
    cell_sum = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    share_samples = []
    for chunk in pd.read_csv(WIDE, usecols=USECOLS, chunksize=2_000_000):
        c = chunk[["calm_count", "neutral_count", "aggressive_count"]].to_numpy(dtype=np.int64)
        tot += c.sum(axis=0)
        n_rows += len(chunk)
        g = chunk.groupby(["grid_x", "grid_y"])[["calm_count", "neutral_count", "aggressive_count"]].sum()
        for (gx, gy), row in g.iterrows():
            cell_sum[(int(gx), int(gy))] += row.to_numpy(dtype=np.int64)
        sub = chunk[chunk["total_trip_count"] >= 3]
        if len(sub):
            share_samples.append(sub[["calm_share_formal", "neutral_share_formal",
                                      "aggressive_share_formal"]].to_numpy(dtype=float))
        print("rows", n_rows, "trips", int(tot.sum()))

    sh = tot / tot.sum()
    shares = share_samples[0] if share_samples else np.zeros((0, 3))
    for s in share_samples[1:]:
        shares = np.vstack([shares, s])
    shares = shares[~np.isnan(shares).any(axis=1)]

    mp = pd.read_csv(MAP)
    inter = {}
    for _, r in mp.iterrows():
        v = cell_sum.get((int(r.grid_x), int(r.grid_y)))
        if v is None or v.sum() == 0:
            continue
        inter[str(r.intersection_id)] = {
            "calm_share": float(v[0] / v.sum()), "neutral_share": float(v[1] / v.sum()),
            "aggressive_share": float(v[2] / v.sum()), "trips": int(v.sum())}

    out = {
        "source_file": os.path.relpath(WIDE, ROOT),
        "n_grid_time_cells": int(n_rows),
        "n_trips_classified": int(tot.sum()),
        "trip_weighted_shares": {"calm_share": float(sh[0]), "neutral_share": float(sh[1]),
                                 "aggressive_share": float(sh[2])},
        "n_multitrip_cells": int(len(shares)),
        "cell_level_shares_multitrip": {
            name: {"mean": float(shares[:, i].mean()), "std": float(shares[:, i].std()),
                   "p10": float(np.quantile(shares[:, i], 0.10)),
                   "p50": float(np.quantile(shares[:, i], 0.50)),
                   "p90": float(np.quantile(shares[:, i], 0.90))}
            for i, name in enumerate(["calm_share", "neutral_share", "aggressive_share"])},
        "per_intersection": inter,
    }
    with open(os.path.join(OUT, "behavior_composition_full.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ["n_trips_classified", "trip_weighted_shares"]}, indent=2))
    print(json.dumps(out["cell_level_shares_multitrip"], indent=2))


if __name__ == "__main__":
    main()
