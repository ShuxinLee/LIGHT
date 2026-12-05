"""Generate Stage 5G smoke and 50ep screening reports."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "behavior_signal_summary" / "algorithm_screening"
STATUS_PATH = ROOT / "outputs" / "behavior_signal_summary" / "algorithm_screening_smoke_run_status.csv"
COMPAT_PATH = OUT_DIR / "algorithm_behavior_compatibility_check.csv"


def md_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(empty)"
    rows = ["| " + " | ".join(str(c) for c in frame.columns) + " |"]
    rows.append("| " + " | ".join(["---"] * len(frame.columns)) + " |")
    for _, row in frame.iterrows():
        values = []
        for value in row.tolist():
            if pd.isna(value):
                values.append("")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def classify_failure(error: str) -> str:
    text = str(error).lower()
    if "observation" in text or "shape" in text or "dimension" in text:
        return "observation_shape"
    if "action" in text or "phase" in text or "index" in text:
        return "action_or_phase"
    if "reward" in text:
        return "reward_shape"
    if "graph" in text or "adj" in text or "torch_scatter" in text:
        return "graph_or_global_state"
    if "cuda" in text or "out of memory" in text or "oom" in text:
        return "cuda_or_memory"
    if "traceback" in text or "error" in text or "exception" in text:
        return "runtime_error"
    return "none"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default=str(OUT_DIR))
    parser.add_argument("--status_path", default=str(STATUS_PATH))
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = Path(args.status_path)

    compat = pd.read_csv(COMPAT_PATH) if COMPAT_PATH.exists() else pd.DataFrame()
    status = pd.read_csv(status_path) if status_path.exists() else pd.DataFrame()
    if not status.empty:
        status["failure_class"] = status["error_summary"].fillna("").map(classify_failure)
        # Retries append a new row instead of deleting the failed attempt. Use
        # the latest state per prefix as the smoke-test decision.
        status = status.groupby("prefix", sort=False).tail(1).reset_index(drop=True)

    passed = status[status["status"] == "COMPLETED"].copy() if not status.empty else pd.DataFrame()
    failed = status[status["status"] == "FAILED"].copy() if not status.empty else pd.DataFrame()
    pending = status[status["status"].isin(["SKIPPED_PENDING", "PENDING"])].copy() if not status.empty else pd.DataFrame()

    can_50 = passed[["algorithm_name", "config", "prefix", "runtime_seconds", "log_path"]].copy() if not passed.empty else pd.DataFrame()
    lines = [
        "# Algorithm Screening Smoke Test Report",
        "",
        "## Compatibility Check",
        "",
        md_table(compat),
        "",
        "## Smoke Passed",
        "",
        md_table(can_50),
        "",
        "## Smoke Failed",
        "",
        md_table(failed[["algorithm_name", "config", "status", "failure_class", "error_summary", "log_path"]] if not failed.empty else failed),
        "",
        "## Pending / Not Ready",
        "",
        md_table(pending[["algorithm_name", "config", "status", "error_summary", "log_path"]] if not pending.empty else pending),
        "",
        "## 50ep Eligibility",
        "",
        "Only algorithms with smoke status COMPLETED should enter the 50ep screening script. Failed or pending algorithms require targeted compatibility fixes first.",
    ]
    (output_dir / "smoke_test_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    plan_lines = [
        "# Algorithm Screening 50ep Plan",
        "",
        "This plan includes only smoke-passed algorithms. It does not launch training.",
        "",
        "- network: changsha4x4",
        "- interface: libsumo",
        "- device: cuda",
        "- seeds: 42, 43, 44",
        "- episodes: 50",
        "- steps: 3600",
        "- test_steps: 3600",
        "- behavior_reward: disabled",
        "- comparison focus: base algorithm vs base algorithm + Behavior State",
        "- default max_parallel: 3; increase by 1-2 only after resource/status checks remain stable.",
        "",
        "## Eligible Algorithms",
        "",
        md_table(can_50),
        "",
        "## Run Command",
        "",
        "```bash",
        "bash scripts/run_changsha_algorithm_screening_50ep.sh --max_parallel 3",
        "```",
    ]
    (output_dir / "algorithm_screening_50ep_plan.md").write_text("\n".join(plan_lines) + "\n", encoding="utf-8")
    print(f"[OK] wrote {output_dir / 'smoke_test_report.md'}")
    print(f"[OK] wrote {output_dir / 'algorithm_screening_50ep_plan.md'}")


if __name__ == "__main__":
    main()
