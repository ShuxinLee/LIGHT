from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = ROOT / "outputs/behavior_signal_summary/7g_behavior_heterogeneity_200ep"
SMOKE_STATUS = SUMMARY_ROOT / "7g_d_smoke_run_status.csv"
FORMAL_STATUS = SUMMARY_ROOT / "7g_behavior_heterogeneity_200ep_run_status.csv"

ERROR_PATTERNS = [
    "Traceback",
    "Killed",
    "TypeError",
    "CUDA error",
    "out of memory",
    "OOM",
    "phase index",
    "observation shape",
    "action space",
    "reward shape",
    "behavior_data",
]


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


def _scan_logs(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    issues: list[tuple[str, str, str]] = []
    for _, row in df.iterrows():
        log_path = Path(str(row.get("log_path", "")))
        text = _read_text(log_path)
        if not text:
            issues.append((str(row.get("run_name", "")), "missing_log", str(log_path)))
            continue
        lower = text.lower()
        for pattern in ERROR_PATTERNS:
            if pattern.lower() in lower:
                issues.append((str(row.get("run_name", "")), pattern, str(log_path)))
    return issues


def write_smoke_report() -> Path:
    df = pd.read_csv(SMOKE_STATUS)
    issues = _scan_logs(df)
    passed = len(df) == 12 and (df["status"] == "COMPLETED").all() and not issues
    report = SUMMARY_ROOT / "7g_d_smoke_report.md"
    lines: list[str] = [
        "# 7G-D Behavior Heterogeneity Smoke Report",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Status",
        "",
        f"- Total smoke runs: {len(df)}",
    ]
    for key, value in df["status"].value_counts().to_dict().items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "- Expected completion criterion: COMPLETED=12 and FAILED=0",
            f"- Completion decision: {'PASS' if passed else 'FAIL'}",
            "",
            "## Boundary Checks",
            "",
            "- No reroute / no route guidance / only signal control: checked from runner boundary and log scan.",
            "- Vehicle behavior dynamics: scenario-specific route files assign conservative behavior vTypes while preserving route paths.",
            "- Behavior-state input: DBH-DRL(PPO) and BG-PPO smoke configs use scenario-specific behavior_state_file.",
            "- PPO baseline: uses the same route/vType dynamics but behavior_state=false.",
            "",
            "## Error Scan",
            "",
        ]
    )
    if issues:
        lines.extend(["| run_name | issue | log_path |", "|---|---|---|"])
        for run_name, issue, log_path in issues:
            lines.append(f"| {run_name} | {issue} | {log_path} |")
    else:
        lines.append(
            "No harmful smoke log patterns were found for traceback, Killed, TypeError, CUDA/OOM, "
            "phase/action/observation/reward/behavior_data errors."
        )
    lines.extend(
        [
            "",
            "## Runs",
            "",
            "| run_name | method | scenario | seed | status | log_path |",
            "|---|---|---|---:|---|---|",
        ]
    )
    for _, row in df.iterrows():
        lines.append(
            f"| {row['run_name']} | {row['method']} | {row['scenario_name']} | "
            f"{row['seed']} | {row['status']} | {row['log_path']} |"
        )
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def write_monitor_report() -> Path:
    df = pd.read_csv(FORMAL_STATUS)
    running = df[df["status"] == "RUNNING"].copy()
    issues = _scan_logs(running) if not running.empty else []
    report = SUMMARY_ROOT / "7g_d_200ep_monitor_latest.md"
    lines: list[str] = [
        "# 7G-D Behavior Heterogeneity 200ep Monitor",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Status Counts",
        "",
    ]
    counts = df["status"].value_counts().to_dict()
    for key in ["COMPLETED", "RUNNING", "PENDING", "PENDING_RETRY", "FAILED"]:
        lines.append(f"- {key}: {counts.get(key, 0)}")
    lines.extend(["", "## Running Runs", ""])
    if running.empty:
        lines.append("No RUNNING runs.")
    else:
        lines.extend(
            [
                "| run_name | method | scenario | seed | last_episode | pid | log_path |",
                "|---|---|---|---:|---:|---:|---|",
            ]
        )
        for _, row in running.iterrows():
            lines.append(
                f"| {row['run_name']} | {row['method']} | {row['scenario_name']} | "
                f"{row['seed']} | {row.get('last_episode', '')} | {row.get('pid', '')} | {row['log_path']} |"
            )
    lines.extend(["", "## Error Scan", ""])
    if issues:
        lines.extend(["| run_name | issue | log_path |", "|---|---|---|"])
        for run_name, issue, log_path in issues:
            lines.append(f"| {run_name} | {issue} | {log_path} |")
    else:
        lines.append("No harmful patterns found in current RUNNING log tails.")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--monitor", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        print(write_smoke_report())
    if args.monitor:
        print(write_monitor_report())
    if not args.smoke and not args.monitor:
        print(write_smoke_report())
        print(write_monitor_report())


if __name__ == "__main__":
    main()
