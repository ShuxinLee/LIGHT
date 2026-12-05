"""Summarise the parameter sweeps and the counterfactual validation.

    python scripts/summarize_sweeps.py
Writes results/statistics/sweeps.json and prints a compact table.
"""
from __future__ import annotations

import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results" / "eval"


def load(setname: str) -> pd.DataFrame | None:
    p = EVAL / setname / "eval_rows.json"
    if not p.exists():
        return None
    rows = [r for r in json.load(open(p, encoding="utf-8")) if "co2_kg" in r]
    return pd.DataFrame(rows) if rows else None


def sweep(df: pd.DataFrame, pat: str, key: str) -> pd.DataFrame:
    out = []
    for m, g in df.groupby("method", sort=False):
        mm = re.match(pat, str(m))
        if not mm:
            continue
        out.append({key: float(mm.group(1)) / 100.0, "family": mm.group("fam"),
                    "co2_kg": g["co2_kg"].mean(), "co2_sd": g["co2_kg"].std(ddof=1),
                    "ttt_veh_h": g["ttt_veh_h"].mean(), "ttt_sd": g["ttt_veh_h"].std(ddof=1),
                    "completed": g["completed"].mean(), "n": len(g)})
    return pd.DataFrame(out).sort_values([key, "family"])


def main():
    result = {}

    pen = load("penetration")
    if pen is not None:
        t = sweep(pen, r"^(?P<fam>[A-Za-z]+)_p(\d{3})$", "p_av")
        result["penetration"] = t.to_dict("records")
        print("\n== AV penetration ==")
        print(t.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))

    agg = load("aggressive")
    if agg is not None:
        t = sweep(agg, r"^(?P<fam>[A-Za-z]+)_a(\d{2})$", "agg")
        result["aggressive"] = t.to_dict("records")
        print("\n== aggressive share ==")
        print(t.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))

    dem = load("demand")
    if dem is not None:
        t = sweep(dem, r"^(?P<fam>[A-Za-z]+)_d(\d{3})$", "demand_scale")
        result["demand"] = t.to_dict("records")
        print("\n== demand scale ==")
        print(t.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))

    surf = load("surface")
    if surf is not None:
        rows = []
        for _, r in surf.iterrows():
            mm = re.match(r"^(?P<fam>BH|MPEco)_p(\d{3})_a(\d{2})$", str(r["method"]))
            if mm:
                rows.append({"family": mm.group("fam"), "p_av": int(mm.group(2)) / 100.0,
                             "agg": int(mm.group(3)) / 100.0, "co2_kg": r["co2_kg"]})
        result["surface"] = rows
        s = pd.DataFrame(rows)
        if len(s):
            piv = s.pivot_table(index=["p_av", "agg"], columns="family", values="co2_kg")
            if {"BH", "MPEco"}.issubset(piv.columns):
                piv["gain_pct"] = (piv["MPEco"] - piv["BH"]) / piv["MPEco"] * 100
                print("\n== crossed surface (reduction vs MP+eco, %) ==")
                print(piv["gain_pct"].unstack().round(2).to_string())

    cf = ROOT / "results" / "statistics" / "counterfactual_validation_summary.json"
    if cf.exists():
        d = json.load(open(cf, encoding="utf-8"))
        result["counterfactual"] = d
        print("\n== counterfactual validation ==")
        print(json.dumps({k: v for k, v in d.items() if not isinstance(v, list)},
                         ensure_ascii=False, indent=1))

    out = ROOT / "results" / "statistics" / "sweeps.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nwritten", out)


if __name__ == "__main__":
    main()
