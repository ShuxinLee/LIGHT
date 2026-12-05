"""Analysis of evaluation output: paired statistics and the main result tables.

Reads ``results/eval/<set>/eval_rows.json`` (one row per method x test seed) and
writes tidy tables plus paired significance tests.

Nothing here fabricates numbers: every value is a direct aggregate of simulation
output; missing data stays missing.
"""
from __future__ import annotations

import argparse
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["co2_kg", "co2_per_km", "ttt_veh_h", "mean_travel_time", "mean_waiting_time",
           "completed", "unfinished", "mean_queue", "vkt_km"]


def load_rows(path: Path) -> pd.DataFrame:
    rows = json.load(open(path, encoding="utf-8"))
    df = pd.DataFrame(rows)
    return df


def bootstrap_ci(x: np.ndarray, n: int = 10000, alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_permutation(a: np.ndarray, b: np.ndarray, n: int = 20000, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation test on the mean difference."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan")
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((null >= obs).mean())


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    out = np.ones(m)
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        val = max(val, prev)
        out[i] = val
        prev = val
    return list(out)


def summarise(df: pd.DataFrame, ref: str = "FixedTime") -> pd.DataFrame:
    out = []
    for m, g in df.groupby("method", sort=False):
        row = {"method": m, "n": len(g)}
        for k in METRICS:
            if k not in g:
                continue
            v = g[k].astype(float).values
            row[f"{k}_mean"] = float(np.nanmean(v))
            row[f"{k}_sd"] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else float("nan")
            lo, hi = bootstrap_ci(v)
            row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = lo, hi
        out.append(row)
    tab = pd.DataFrame(out)
    r = tab[tab.method == ref]
    if len(r):
        for k in ["co2_kg", "co2_per_km", "ttt_veh_h", "mean_travel_time", "mean_waiting_time",
                  "completed", "mean_queue", "vkt_km"]:
            if f"{k}_mean" in tab:
                base = float(r[f"{k}_mean"].iloc[0])
                tab[f"{k}_pct_vs_ref"] = (tab[f"{k}_mean"] - base) / base * 100.0
    return tab


def collapse_train_seeds(df: pd.DataFrame) -> pd.DataFrame:
    """Average replicates that differ only in the training seed.

    Labels of the form ``BH_s0``, ``BH_s1`` ... are collapsed to ``BH`` by
    averaging over training seeds *within* each test seed.  The test seed stays
    the unit of replication, so a paired test across methods is still a test on
    independent traffic realisations rather than on correlated training runs.
    """
    import re
    pat = re.compile(r"^(?P<base>.+)_s(?P<ts>\d)$")
    df = df.copy()
    df["base"] = [pat.match(m).group("base") if pat.match(str(m)) else str(m)
                  for m in df["method"]]
    num = df.select_dtypes(include=[np.number]).columns.tolist()
    num = [c for c in num if c not in ("test_seed", "train_seed", "wall_s")]
    agg = {c: "mean" for c in num}
    out = df.groupby(["base", "test_seed"], as_index=False).agg(agg)
    out["n_train_seeds"] = df.groupby(["base", "test_seed"]).size().values
    return out.rename(columns={"base": "method"})


def effect_size(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d_z for paired samples."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if len(d) < 2 or d.std(ddof=1) == 0:
        return float("nan")
    return float(d.mean() / d.std(ddof=1))


def pairwise_tests(df: pd.DataFrame, ref: str) -> pd.DataFrame:
    rows = []
    r = df[df.method == ref].sort_values("test_seed")
    for m, g in df.groupby("method", sort=False):
        if m == ref:
            continue
        g = g.sort_values("test_seed")
        common = sorted(set(r.test_seed) & set(g.test_seed))
        if len(common) < 3:
            continue
        a = g[g.test_seed.isin(common)].set_index("test_seed")["co2_kg"].values
        b = r[r.test_seed.isin(common)].set_index("test_seed")["co2_kg"].values
        at = g[g.test_seed.isin(common)].set_index("test_seed")["ttt_veh_h"].values
        bt = r[r.test_seed.isin(common)].set_index("test_seed")["ttt_veh_h"].values
        rows.append({"method": m, "n_pairs": len(common),
                     "co2_pct": float((a.mean() - b.mean()) / b.mean() * 100),
                     "ttt_pct": float((at.mean() - bt.mean()) / bt.mean() * 100),
                     "p_co2": paired_permutation(a, b),
                     "p_ttt": paired_permutation(at, bt),
                     "dz_co2": effect_size(a, b),
                     "dz_ttt": effect_size(at, bt),
                     "paired_co2_diff_mean": float((a - b).mean()),
                     "paired_ttt_diff_mean": float((at - bt).mean())})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_co2_holm"] = holm(list(t["p_co2"]))
        t["p_ttt_holm"] = holm(list(t["p_ttt"]))
    return t


def decomposition(path: Path) -> pd.DataFrame:
    """2x2 route/signal decomposition of the emission and time savings.

    E00 reference route + reference signal, E10 optimised route, E01 optimised
    signal, E11 both.  Savings are positive when the component reduces emissions.
    """
    df = pd.DataFrame(json.load(open(path, encoding="utf-8")))
    need = {"E00_ref_ref", "E10_route_ref", "E01_ref_signal", "E11_route_signal"}
    if not need.issubset(set(df.method)):
        return pd.DataFrame()
    rec = {}
    for metric in ("co2_kg", "ttt_veh_h"):
        p = df.pivot_table(index="test_seed", columns="method", values=metric, aggfunc="mean")
        e00, e10 = p["E00_ref_ref"], p["E10_route_ref"]
        e01, e11 = p["E01_ref_signal"], p["E11_route_signal"]
        r_route = e00 - e10
        r_signal = e00 - e01
        inter = e10 + e01 - e00 - e11
        total = e00 - e11
        for k, v in (("route", r_route), ("signal", r_signal), ("interaction", inter),
                     ("total", total)):
            rec[f"{metric}_{k}_mean"] = float(v.mean())
            lo, hi = bootstrap_ci(v.values)
            rec[f"{metric}_{k}_ci_lo"], rec[f"{metric}_{k}_ci_hi"] = lo, hi
            rec[f"{metric}_{k}_pct"] = float(v.mean() / e00.mean() * 100)
        # identity check: components must sum to the total
        rec[f"{metric}_identity_resid"] = float((r_route + r_signal + inter - total).abs().max())
        rec[f"{metric}_e00"] = float(e00.mean())
        rec[f"{metric}_e11"] = float(e11.mean())
    return pd.DataFrame([rec])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="results/eval/main")
    ap.add_argument("--ref", default="FixedTime")
    ap.add_argument("--out", default="results/statistics")
    ap.add_argument("--collapse", action="store_true",
                    help="average training-seed replicates before testing")
    ap.add_argument("--decomp", default="",
                    help="path to a 2x2 decomposition eval_rows.json")
    args = ap.parse_args()
    df = load_rows(ROOT / args.set / "eval_rows.json")
    os.makedirs(ROOT / args.out, exist_ok=True)
    tag = Path(args.set).name
    if args.collapse:
        df = collapse_train_seeds(df)
        tag += "_collapsed"
    tab = summarise(df, args.ref)
    tab.to_csv(ROOT / args.out / f"{tag}_summary.csv", index=False)
    t = pairwise_tests(df, args.ref)
    if len(t):
        t.to_csv(ROOT / args.out / f"{tag}_tests.csv", index=False)
    cols = ["method", "n", "co2_kg_mean", "co2_kg_sd", "co2_kg_pct_vs_ref", "ttt_veh_h_mean",
            "ttt_pct_vs_ref" if "ttt_pct_vs_ref" in tab else "ttt_veh_h_sd",
            "mean_travel_time_mean", "mean_waiting_time_mean", "completed_mean", "mean_queue_mean"]
    cols = [c for c in cols if c in tab]
    print(tab[cols].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    if len(t):
        print()
        print(t[["method", "n_pairs", "co2_pct", "p_co2_holm", "ttt_pct", "p_ttt_holm"]]
              .to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    if args.decomp:
        d = decomposition(ROOT / args.decomp)
        if len(d):
            d.to_csv(ROOT / args.out / "decomposition.csv", index=False)
            cols = [c for c in d.columns if c.endswith(("_mean", "_pct", "identity_resid"))]
            print()
            print(d[cols].T.to_string(float_format=lambda x: f"{x:,.3f}"))


if __name__ == "__main__":
    main()
