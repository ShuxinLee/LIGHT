"""Build manuscript tables (markdown) straight from evaluation output.

Every number is an aggregate of ``results/eval/<set>/eval_rows.json``; nothing is
hard-coded.  Tables are written to ``results/statistics/tables/`` so that the
manuscript can quote them verbatim and a reader can re-derive each cell.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "statistics" / "tables"


def load(set_name: str) -> pd.DataFrame:
    p = ROOT / "results" / "eval" / set_name / "eval_rows.json"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    return pd.DataFrame(json.load(open(p, encoding="utf-8")))


def agg(df: pd.DataFrame, by: str) -> pd.DataFrame:
    keys = ["co2_kg", "co2_per_km", "ttt_veh_h", "mean_travel_time", "mean_waiting_time",
            "completed", "unfinished", "mean_queue", "vkt_km"]
    keys = [k for k in keys if k in df.columns]
    g = df.groupby(by, sort=False)[keys].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g["n"] = df.groupby(by, sort=False).size()
    return g.reset_index()


def md(df: pd.DataFrame, floatfmt: str = "{:,.1f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main_table(df: pd.DataFrame, ref: str = "FixedTime") -> str:
    a = agg(df, "method")
    base = a.loc[a.method == ref, "co2_kg_mean"]
    base = float(base.iloc[0]) if len(base) else float("nan")
    out = pd.DataFrame({
        "Method": a.method,
        "CO2 (kg)": a.co2_kg_mean,
        "sd": a.co2_kg_std,
        "d%": (a.co2_kg_mean - base) / base * 100.0,
        "g/km": a.co2_per_km_mean,
        "TTT (veh h)": a.ttt_veh_h_mean,
        "MTT (s)": a.mean_travel_time_mean,
        "MWT (s)": a.mean_waiting_time_mean,
        "Completed": a.completed_mean,
        "Unfinished": a.unfinished_mean,
        "Queue (veh)": a.mean_queue_mean,
        "VKT (km)": a.vkt_km_mean,
    })
    return md(out)


def scenario_table(df: pd.DataFrame, col: str, metric: str = "co2_kg") -> str:
    a = agg(df, col)
    out = pd.DataFrame({col: a[col], f"{metric}": a[f"{metric}_mean"],
                        "sd": a[f"{metric}_std"],
                        "TTT": a.ttt_veh_h_mean, "Completed": a.completed_mean})
    return md(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="main,main1800,penetration,aggressive,demand,surface,decomp")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}

    for s in args.sets.split(","):
        try:
            df = load(s)
        except SystemExit as e:
            print(e)
            continue
        if s in ("main", "main1800"):
            txt = main_table(df)
        elif "p_av" in df.columns or s == "penetration":
            df["cell"] = df.apply(lambda r: f"{r.get('overrides', {}).get('p_av')}", axis=1) \
                if "overrides" in df else "n/a"
            txt = main_table(df)
        else:
            txt = main_table(df)
        (OUT / f"{s}.md").write_text(txt + "\n", encoding="utf-8")
        summary[s] = txt
        print(f"[ok] {s}: {len(df)} rows -> {OUT / (s + '.md')}")
    if summary:
        (OUT / "all_tables.md").write_text(
            "\n\n".join(f"### {k}\n\n{v}" for k, v in summary.items()) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
