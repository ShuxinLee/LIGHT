from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.dbh_ppo_v2 import reliability_aware_behavior_context
from utils.behavior.behavior_provider import BehaviorProvider


CONTEXT_COLUMNS = ["calm", "neutral", "aggressive", "entropy"]


def audit_context(
    style_file: Path,
    mapping_file: Path,
    simulation_start_time: str,
    steps: int,
    time_bin_minutes: int,
    max_trip_count: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    provider = BehaviorProvider(
        str(style_file),
        str(mapping_file),
        simulation_start_time,
        time_bin_minutes,
        "uniform",
    )
    intersection_ids = sorted(provider.mapping.mapping)
    bin_seconds = int(time_bin_minutes) * 60
    query_times = list(range(0, int(steps), bin_seconds))
    rows: list[dict[str, Any]] = []
    for sim_time in query_times:
        for intersection_id in intersection_ids:
            behavior = provider.get_behavior(intersection_id, sim_time)
            context = reliability_aware_behavior_context(behavior, max_trip_count)
            rows.append(
                {
                    "intersection_id": intersection_id,
                    "sim_time": sim_time,
                    "time_bin": behavior.get("time_bin", ""),
                    "calm": float(context[0]),
                    "neutral": float(context[1]),
                    "aggressive": float(context[2]),
                    "entropy": float(context[3]),
                    "reliability": float(context[4]),
                    "observed": float(context[5]),
                    "trip_count": int(behavior.get("trip_count", 0)),
                    "is_default": bool(behavior.get("is_default", True)),
                }
            )

    frame = pd.DataFrame(rows)
    observed = frame[frame["observed"] > 0.5]
    effective = frame[frame["reliability"] > 0.0]
    temporal_changes = 0
    intersections_observed = 0
    intersections_effective = 0
    for _, group in frame.groupby("intersection_id"):
        temporal_changes += int(len(group[CONTEXT_COLUMNS].drop_duplicates()) > 1)
        intersections_observed += int((group["observed"] > 0.5).any())
        intersections_effective += int((group["reliability"] > 0.0).any())

    spatial_changes = sum(
        len(group[CONTEXT_COLUMNS].drop_duplicates()) > 1
        for _, group in frame.groupby("sim_time")
    )
    observed_ratio = len(observed) / len(frame) if len(frame) else 0.0
    effective_ratio = len(effective) / len(frame) if len(frame) else 0.0
    unique_observed = len(observed[CONTEXT_COLUMNS].drop_duplicates()) if len(observed) else 0
    audit_pass = bool(
        len(effective) > 0
        and unique_observed > 1
        and (temporal_changes > 0 or spatial_changes > 0)
    )
    summary: dict[str, Any] = {
        "style_file": str(style_file),
        "mapping_file": str(mapping_file),
        "simulation_start_time": simulation_start_time,
        "steps": int(steps),
        "time_bin_minutes": int(time_bin_minutes),
        "intersections": len(intersection_ids),
        "time_bins_queried": len(query_times),
        "total_queries": len(frame),
        "observed_queries": len(observed),
        "observed_ratio": observed_ratio,
        "effective_queries": len(effective),
        "effective_ratio": effective_ratio,
        "unique_observed_contexts": unique_observed,
        "intersections_with_temporal_change": temporal_changes,
        "time_bins_with_spatial_change": int(spatial_changes),
        "intersections_with_observed_context": intersections_observed,
        "intersections_with_effective_context": intersections_effective,
        "effective_reliability_mean": float(effective["reliability"].mean())
        if len(effective)
        else 0.0,
        "effective_reliability_min": float(effective["reliability"].min())
        if len(effective)
        else 0.0,
        "effective_reliability_max": float(effective["reliability"].max())
        if len(effective)
        else 0.0,
        "max_effective_trip_count": int(effective["trip_count"].max())
        if len(effective)
        else 0,
        "entry_audit_pass": audit_pass,
        "low_effective_coverage_warning": effective_ratio < 0.25,
        "sparse_count_warning": bool(
            len(effective) and int(effective["trip_count"].max()) <= 2
        ),
    }
    return frame, summary


def render_report(summary: dict[str, Any]) -> str:
    verdict = "PASS_WITH_CAVEATS" if summary["entry_audit_pass"] else "FAIL"
    lines = [
        "# H6 Behavior-Context Entry Audit",
        "",
        f"- Verdict: `{verdict}`",
        f"- Behavior file: `{summary['style_file']}`",
        f"- Mapping file: `{summary['mapping_file']}`",
        f"- Simulation window: `{summary['simulation_start_time']}` for {summary['steps']} seconds.",
        f"- Intersection-time queries: {summary['total_queries']} ({summary['intersections']} intersections x {summary['time_bins_queried']} bins).",
        f"- Observed context queries: {summary['observed_queries']} ({summary['observed_ratio']:.3%}).",
        f"- Effective nonzero-reliability queries: {summary['effective_queries']} ({summary['effective_ratio']:.3%}).",
        f"- Unique observed behavior contexts: {summary['unique_observed_contexts']}.",
        f"- Intersections with temporal context change: {summary['intersections_with_temporal_change']}.",
        f"- Time bins with spatial context change: {summary['time_bins_with_spatial_change']}.",
        f"- Intersections with any effective context: {summary['intersections_with_effective_context']}/{summary['intersections']}.",
        f"- Effective reliability range: {summary['effective_reliability_min']:.3f} to {summary['effective_reliability_max']:.3f}; mean {summary['effective_reliability_mean']:.3f}.",
        f"- Maximum effective trip count: {summary['max_effective_trip_count']}.",
        "",
        "## Interpretation",
        "",
    ]
    if summary["entry_audit_pass"]:
        lines.append(
            "The context is not default-only or constant, so H6 is testable under its frozen protocol."
        )
    else:
        lines.append(
            "The context does not satisfy the preregistered variability entry condition; H6 must not launch."
        )
    if summary["low_effective_coverage_warning"]:
        lines.append(
            "Effective behavior conditioning covers less than 25% of intersection-time queries. Any effect is expected to be bounded and claims must retain this coverage limitation."
        )
    if summary["sparse_count_warning"]:
        lines.append(
            "All effective records contain at most two trips, so reliability remains low and the observed behavior mix is statistically sparse."
        )
    lines.extend(
        [
            "The audit changes no OD, route path, action, reward, or evaluation metric.",
            "Observed/fallback and reliability fields remain distinct; zero-count rows do not receive FiLM modulation.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit H6 behavior-context coverage and variation.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--style-file",
        default="data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_main_subset.csv",
    )
    parser.add_argument(
        "--mapping-file",
        default="data/behavior/changsha/intersection_grid_mapping.csv",
    )
    parser.add_argument("--simulation-start-time", default="2023-09-08 18:30:00")
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--time-bin-minutes", type=int, default=15)
    parser.add_argument("--max-trip-count", type=float, default=20.0)
    parser.add_argument(
        "--output-dir",
        default="outputs/behavior_signal_summary/dbh_redesign_h6_pre_run",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, summary = audit_context(
        root / args.style_file,
        root / args.mapping_file,
        args.simulation_start_time,
        args.steps,
        args.time_bin_minutes,
        args.max_trip_count,
    )
    frame.to_csv(output_dir / "behavior_context_queries.csv", index=False)
    with (output_dir / "behavior_context_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    (output_dir / "behavior_context_entry_audit.md").write_text(
        render_report(summary), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
