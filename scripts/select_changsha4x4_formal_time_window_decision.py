"""Decide the main formal behavior time window for Changsha4x4.

The decision compares coverage-best, peak-best, demand-best, and a weighted
formal score. It only reads candidate metadata and writes decision reports; it
does not modify algorithms or start training.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATES = ROOT / "outputs/behavior_signal_summary/changsha4x4_behavior_time_window_candidates.csv"
DEFAULT_ALL = ROOT / "outputs/behavior_signal_summary/changsha4x4_time_window_decision_all.csv"
DEFAULT_TOP_COVERAGE = ROOT / "outputs/behavior_signal_summary/changsha4x4_time_window_decision_top20_coverage.csv"
DEFAULT_TOP_PEAK = ROOT / "outputs/behavior_signal_summary/changsha4x4_time_window_decision_top20_peak.csv"
DEFAULT_TOP_DEMAND = ROOT / "outputs/behavior_signal_summary/changsha4x4_time_window_decision_top20_demand.csv"
DEFAULT_REPORT = ROOT / "outputs/behavior_signal_summary/changsha4x4_time_window_decision_report.md"
DEFAULT_RECOMMENDED = ROOT / "outputs/behavior_signal_summary/changsha4x4_formal_main_simulation_start_time.txt"


def max_norm(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").fillna(0.0)
    max_value = float(numeric.max())
    if max_value <= 0:
        return numeric * 0.0
    return (numeric / max_value).clip(0.0, 1.0)


def add_time_labels(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    start = pd.to_datetime(result["start_time"], errors="coerce")
    result["date"] = start.dt.strftime("%Y-%m-%d")
    result["weekday"] = start.dt.day_name()
    result["is_weekend"] = start.dt.dayofweek >= 5
    result["hour"] = start.dt.hour + start.dt.minute / 60.0
    result["is_morning_peak"] = result["hour"].between(7.0, 9.0, inclusive="both")
    result["is_evening_peak"] = result["hour"].between(17.0, 19.0, inclusive="both")
    result["is_peak"] = result["is_morning_peak"] | result["is_evening_peak"]
    return result


def add_formal_score(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["coverage_ratio"] = pd.to_numeric(result["coverage_ratio"], errors="coerce").fillna(0.0)
    result["total_trip_count"] = pd.to_numeric(result["total_trip_count"], errors="coerce").fillna(0.0)
    result["coverage_ratio_norm"] = result["coverage_ratio"].clip(0.0, 1.0)
    result["total_trip_count_norm"] = max_norm(result["total_trip_count"])
    result["is_peak_score"] = result["is_peak"].astype(float)

    weights = {
        "coverage_ratio_norm": 0.40,
        "total_trip_count_norm": 0.30,
        "is_peak_score": 0.20,
    }
    if "mean_behavior_entropy" in result.columns:
        result["behavior_entropy_norm"] = (
            pd.to_numeric(result["mean_behavior_entropy"], errors="coerce").fillna(0.0) / math.log(3.0)
        ).clip(0.0, 1.0)
        weights["behavior_entropy_norm"] = 0.10
    else:
        result["behavior_entropy_norm"] = 0.0

    total_weight = sum(weights.values())
    score = 0.0
    for column, weight in weights.items():
        score = score + weight * result[column]
    result["formal_score"] = score / total_weight if total_weight else 0.0
    return result


def top_coverage(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(
        by=["coverage_ratio", "covered_grid_count", "covered_grid_time_pairs", "total_trip_count"],
        ascending=[False, False, False, False],
    ).head(20)


def top_peak(df: pd.DataFrame) -> pd.DataFrame:
    peak = df.loc[df["is_peak"]].copy()
    return peak.sort_values(
        by=["coverage_ratio", "covered_grid_count", "total_trip_count"],
        ascending=[False, False, False],
    ).head(20)


def top_demand(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(
        by=["total_trip_count", "coverage_ratio", "covered_grid_count"],
        ascending=[False, False, False],
    ).head(20)


def top_score(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(
        by=["formal_score", "is_peak", "coverage_ratio", "total_trip_count"],
        ascending=[False, False, False, False],
    )


def row_summary(row: pd.Series) -> str:
    if row is None or row.empty:
        return "NOT_FOUND"
    return (
        f"{row['start_time']} | coverage={float(row['coverage_ratio']):.4f} | "
        f"covered_grid={int(row['covered_grid_count'])}/{int(row['mapped_grid_count'])} | "
        f"grid_time={int(row['covered_grid_time_pairs'])}/{int(row['total_possible_grid_time_pairs'])} | "
        f"trip={float(row['total_trip_count']):.1f} | peak={bool(row['is_peak'])} | "
        f"weekend={bool(row['is_weekend'])} | score={float(row['formal_score']):.4f}"
    )


def choose_recommended(df: pd.DataFrame) -> pd.Series:
    """Prefer the highest-scoring peak window for paper-facing main runs."""
    peak_ranked = top_score(df.loc[df["is_peak"]].copy())
    if not peak_ranked.empty:
        return peak_ranked.iloc[0]
    return top_score(df).iloc[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default=str(DEFAULT_CANDIDATES))
    parser.add_argument("--all_output", default=str(DEFAULT_ALL))
    parser.add_argument("--top_coverage_output", default=str(DEFAULT_TOP_COVERAGE))
    parser.add_argument("--top_peak_output", default=str(DEFAULT_TOP_PEAK))
    parser.add_argument("--top_demand_output", default=str(DEFAULT_TOP_DEMAND))
    parser.add_argument("--report_output", default=str(DEFAULT_REPORT))
    parser.add_argument("--recommended_output", default=str(DEFAULT_RECOMMENDED))
    args = parser.parse_args()

    candidates = Path(args.candidates)
    all_output = Path(args.all_output)
    top_coverage_output = Path(args.top_coverage_output)
    top_peak_output = Path(args.top_peak_output)
    top_demand_output = Path(args.top_demand_output)
    report_output = Path(args.report_output)
    recommended_output = Path(args.recommended_output)
    all_output.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(candidates)
    df = add_formal_score(add_time_labels(df))
    df = top_score(df).reset_index(drop=True)
    coverage = top_coverage(df)
    peak = top_peak(df)
    demand = top_demand(df)
    score_best = top_score(df).iloc[0]
    coverage_best = coverage.iloc[0]
    peak_best = peak.iloc[0] if not peak.empty else pd.Series(dtype=object)
    demand_best = demand.iloc[0]
    recommended = choose_recommended(df)

    df.to_csv(all_output, index=False, encoding="utf-8")
    coverage.to_csv(top_coverage_output, index=False, encoding="utf-8")
    peak.to_csv(top_peak_output, index=False, encoding="utf-8")
    demand.to_csv(top_demand_output, index=False, encoding="utf-8")
    recommended_output.write_text(str(recommended["start_time"]) + "\n", encoding="utf-8")

    report = [
        "# Changsha4x4 Formal Time Window Decision",
        "",
        "This report compares all candidate one-hour behavior windows for the mapped Changsha4x4 grids. It does not fabricate missing behavior rows and does not start training.",
        "",
        "## Outputs",
        "",
        f"- All candidates: `{all_output}`",
        f"- Top coverage windows: `{top_coverage_output}`",
        f"- Top peak windows: `{top_peak_output}`",
        f"- Top demand windows: `{top_demand_output}`",
        f"- Recommended start time file: `{recommended_output}`",
        "",
        "## Key Answers",
        "",
        f"1. Coverage-best window: {row_summary(coverage_best)}",
        f"2. Coverage-best is peak: {bool(coverage_best['is_peak'])}",
        f"3. Peak-best window: {row_summary(peak_best)}",
        f"4. Peak-best coverage_ratio: {float(peak_best['coverage_ratio']) if not peak_best.empty else 'NOT_FOUND'}",
        f"5. Peak-best total_trip_count: {float(peak_best['total_trip_count']) if not peak_best.empty else 'NOT_FOUND'}",
        f"6. Demand-best window: {row_summary(demand_best)}",
        f"7. Demand-best is peak: {bool(demand_best['is_peak'])}",
        f"8. Formal-score-best window: {row_summary(score_best)}",
        f"9. Recommended main formal window: {row_summary(recommended)}",
        "10. Recommendation rationale: use the highest-scoring peak-period window for the paper-facing main experiment, because the coverage-best window is not a representative urban peak period.",
        "11. Coverage-best should be retained as a supplementary robustness window, not the main formal window.",
        "",
        "## Scoring",
        "",
        "`formal_score = 0.40 * coverage_ratio_norm + 0.30 * total_trip_count_norm + 0.20 * is_peak + 0.10 * behavior_entropy_norm`.",
    ]
    report_output.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
