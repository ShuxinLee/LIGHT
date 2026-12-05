"""Select a Changsha simulation_start_time from formal behavior mix bins."""

from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BEHAVIOR_FILE = ROOT / "data" / "behavior" / "changsha" / "grid_time_style_distribution_wide_formal.csv"
CANDIDATES_CSV = ROOT / "outputs" / "behavior_signal_summary" / "changsha_simulation_start_time_candidates.csv"
REPORT_PATH = ROOT / "outputs" / "behavior_signal_summary" / "changsha_simulation_start_time_report.txt"


def load_time_counts(path: Path) -> pd.DataFrame:
    pieces: List[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=["time_bin", "total_trip_count"], chunksize=500_000):
        chunk["time_bin"] = pd.to_datetime(chunk["time_bin"], errors="coerce")
        chunk["total_trip_count"] = pd.to_numeric(chunk["total_trip_count"], errors="coerce").fillna(0)
        pieces.append(chunk.dropna(subset=["time_bin"]).groupby("time_bin", as_index=False)["total_trip_count"].sum())
    if not pieces:
        return pd.DataFrame(columns=["time_bin", "total_trip_count"])
    return pd.concat(pieces, ignore_index=True).groupby("time_bin", as_index=False)["total_trip_count"].sum()


def main() -> int:
    if not BEHAVIOR_FILE.exists():
        raise FileNotFoundError(f"Formal behavior file not found: {BEHAVIOR_FILE}")

    time_counts = load_time_counts(BEHAVIOR_FILE)
    if time_counts.empty:
        raise ValueError("No parseable time_bin values in formal behavior file")

    time_counts["weekday"] = time_counts["time_bin"].dt.dayofweek
    time_counts["hour"] = time_counts["time_bin"].dt.hour
    time_counts["minute"] = time_counts["time_bin"].dt.minute
    time_counts["is_workday"] = time_counts["weekday"] < 5
    morning = time_counts[(time_counts["hour"] >= 7) & (time_counts["hour"] < 9)].copy()
    evening = time_counts[(time_counts["hour"] >= 17) & (time_counts["hour"] < 19)].copy()

    preferred = morning[morning["is_workday"] & morning["minute"].isin([15, 30])]
    if preferred.empty:
        preferred = morning[morning["minute"].isin([15, 30])]
    if preferred.empty:
        preferred = morning
    if preferred.empty:
        preferred = time_counts

    recommended_row = preferred.sort_values("total_trip_count", ascending=False).iloc[0]
    recommended = recommended_row["time_bin"]

    candidates = pd.concat(
        [
            morning.sort_values("total_trip_count", ascending=False).head(20).assign(candidate_type="morning_peak"),
            evening.sort_values("total_trip_count", ascending=False).head(20).assign(candidate_type="evening_peak"),
        ],
        ignore_index=True,
    )
    CANDIDATES_CSV.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(CANDIDATES_CSV, index=False, encoding="utf-8-sig")

    lines = [
        "Changsha simulation_start_time selection",
        f"formal_behavior_file: {BEHAVIOR_FILE}",
        f"time_bin_min: {time_counts['time_bin'].min()}",
        f"time_bin_max: {time_counts['time_bin'].max()}",
        f"time_bin_count: {len(time_counts)}",
        f"morning_candidate_count: {len(morning)}",
        f"evening_candidate_count: {len(evening)}",
        f"recommended_simulation_start_time: {recommended.strftime('%Y-%m-%d %H:%M:%S')}",
        f"recommended_total_trip_count: {int(recommended_row['total_trip_count'])}",
        f"candidates_csv: {CANDIDATES_CSV}",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
