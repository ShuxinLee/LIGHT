"""Build the empirical behaviour-composition and demand-profile metadata used by BH-MTCRL.

Outputs (data/processed):
  behavior_composition.json : trip-weighted style shares, per-cell distribution, per-intersection shares
  demand_profile.json       : 5-min departure histogram of the Changsha 4x4 demand
"""
import json
import os
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT, exist_ok=True)

STYLE_CSV = os.path.join(RAW, "behavior", "grid_time_style_distribution_changsha4x4_formal_main_subset.csv")
FILTERED_CSV = os.path.join(RAW, "behavior", "grid_time_style_distribution_changsha4x4_formal_filtered.csv")
MAP_CSV = os.path.join(RAW, "behavior", "intersection_grid_mapping.csv")
ROU = os.path.join(RAW, "changsha4x4", "changsha4x4.rou.xml")


def behaviour_composition():
    df = pd.read_csv(STYLE_CSV)
    print("rows", len(df), "cols", list(df.columns))
    tot = df[["calm_count", "neutral_count", "aggressive_count"]].sum()
    shares = (tot / tot.sum()).to_dict()
    # cell-level shares (excluding single-trip cells whose shares are degenerate)
    multi = df[df["total_trip_count"] >= 3].copy()
    cell = {}
    for c in ["calm_share", "neutral_share", "aggressive_share"]:
        s = multi[c].dropna()
        cell[c] = {
            "mean": float(s.mean()), "median": float(s.median()),
            "p10": float(s.quantile(0.10)), "p90": float(s.quantile(0.90)),
            "std": float(s.std()),
        }
    # per-intersection composition through the grid mapping
    mp = pd.read_csv(MAP_CSV)
    cell_mean = df.groupby(["grid_x", "grid_y"])[
        ["calm_count", "neutral_count", "aggressive_count", "total_trip_count"]].sum().reset_index()
    inter = {}
    for _, r in mp.iterrows():
        sub = cell_mean[(cell_mean.grid_x == r.grid_x) & (cell_mean.grid_y == r.grid_y)]
        if len(sub) == 0 or sub.total_trip_count.sum() == 0:
            continue
        c = sub[["calm_count", "neutral_count", "aggressive_count"]].sum()
        inter[str(r.intersection_id)] = {
            "calm_share": float(c.calm_count / c.sum()),
            "neutral_share": float(c.neutral_count / c.sum()),
            "aggressive_share": float(c.aggressive_count / c.sum()),
            "trips": int(c.sum()),
        }
    out = {
        "source_file": os.path.relpath(STYLE_CSV, ROOT),
        "n_grid_time_cells": int(len(df)),
        "n_trips_classified": int(tot.sum()),
        "trip_weighted_shares": {k: float(v) for k, v in shares.items()},
        "cell_level_shares_multitrip_cells": cell,
        "n_multitrip_cells": int(len(multi)),
        "per_intersection": inter,
    }
    if os.path.exists(FILTERED_CSV):
        f = pd.read_csv(FILTERED_CSV)
        ft = f[["calm_count", "neutral_count", "aggressive_count"]].sum()
        out["filtered_file_trip_weighted_shares"] = (ft / ft.sum()).to_dict()
        out["filtered_n_trips"] = int(ft.sum())
    with open(os.path.join(OUT, "behavior_composition.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps(out["trip_weighted_shares"], indent=2))


def demand_profile(bin_s=300.0):
    dep = []
    for _, el in ET.iterparse(ROU, events=("end",)):
        if el.tag == "vehicle":
            dep.append(float(el.get("depart")))
            el.clear()
    dep = np.asarray(dep)
    tmax = float(dep.max())
    nb = int(np.ceil((tmax + 1e-6) / bin_s))
    hist, edges = np.histogram(dep, bins=nb, range=(0, nb * bin_s))
    out = {
        "source_file": os.path.relpath(ROU, ROOT),
        "n_vehicles": int(len(dep)),
        "depart_min_s": float(dep.min()),
        "depart_max_s": tmax,
        "bin_s": bin_s,
        "departures_per_bin": hist.tolist(),
        "bin_edges_s": edges.tolist(),
        "mean_depart_rate_veh_per_h": float(len(dep) / (tmax / 3600.0)),
    }
    with open(os.path.join(OUT, "demand_profile.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("vehicles", len(dep), "rate/h", out["mean_depart_rate_veh_per_h"])
    print("first bins", hist[:10].tolist())


if __name__ == "__main__":
    behaviour_composition()
    demand_profile()
