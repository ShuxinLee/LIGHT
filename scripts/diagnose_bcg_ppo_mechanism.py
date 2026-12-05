"""Diagnose BCG-PPO mechanism logs for the Stage 7B gate.

This script reads gate, graph-attention, action, and perturbation diagnostics.
It does not modify training results and does not evaluate algorithm quality.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd


DEFAULT_DIAG_DIR = Path("outputs/behavior_signal_bcg_ppo_50ep/changsha/diagnostics")
DEFAULT_OUT_DIR = Path("outputs/behavior_signal_summary/bcg_ppo_7b")


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _status(condition: bool) -> str:
    return "PASS" if condition else "WARN"


def _nonempty_numeric(df: pd.DataFrame, column: str) -> bool:
    if df.empty or column not in df.columns:
        return False
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    return not values.empty


def diagnose(diag_dir: Path, out_dir: Path) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = _load_csv(diag_dir / "gate_diagnostics.csv")
    attention = _load_csv(diag_dir / "graph_attention_diagnostics.csv")
    perturb = _load_csv(diag_dir / "perturbation_diagnostics.csv")
    action = _load_csv(diag_dir / "action_diagnostics.csv")

    checks: List[Dict[str, str]] = []
    checks.append(
        {
            "check": "gate_rows_present",
            "status": _status(not gate.empty),
            "detail": f"rows={len(gate)}",
        }
    )
    checks.append(
        {
            "check": "gate_mean_numeric",
            "status": _status(_nonempty_numeric(gate, "gate_mean")),
            "detail": "gate_mean must be logged as numeric values",
        }
    )
    checks.append(
        {
            "check": "confidence_numeric",
            "status": _status(_nonempty_numeric(gate, "confidence")),
            "detail": "confidence must be logged as numeric values",
        }
    )
    if _nonempty_numeric(gate, "confidence"):
        confidence = pd.to_numeric(gate["confidence"], errors="coerce").dropna()
        checks.append(
            {
                "check": "fallback_confidence_can_be_low",
                "status": _status(float(confidence.min()) <= 0.05),
                "detail": f"min_confidence={float(confidence.min()):.6f}",
            }
        )
    checks.append(
        {
            "check": "graph_attention_rows_present",
            "status": _status(not attention.empty),
            "detail": f"rows={len(attention)}",
        }
    )
    checks.append(
        {
            "check": "graph_attention_numeric",
            "status": _status(_nonempty_numeric(attention, "attention_weight")),
            "detail": "graph attention must be non-empty for graph-enabled BCG configs",
        }
    )
    checks.append(
        {
            "check": "perturbation_rows_present",
            "status": _status(not perturb.empty),
            "detail": f"rows={len(perturb)}",
        }
    )
    if not perturb.empty and "perturbation_mode" in perturb.columns:
        modes = sorted(str(mode) for mode in perturb["perturbation_mode"].dropna().unique())
        expected = {"random_behavior", "time_shift_behavior", "space_shuffle_behavior"}
        checks.append(
            {
                "check": "explicit_placebo_modes_seen",
                "status": _status(bool(expected.intersection(modes))),
                "detail": f"modes={modes}",
            }
        )
    checks.append(
        {
            "check": "action_rows_present",
            "status": _status(not action.empty),
            "detail": f"rows={len(action)}",
        }
    )

    check_df = pd.DataFrame(checks)
    check_csv = out_dir / "mechanism_diagnostic_checks.csv"
    check_df.to_csv(check_csv, index=False)

    all_pass = bool((check_df["status"] == "PASS").all())
    report = out_dir / "mechanism_diagnostic_template.md"
    report.write_text(
        "\n".join(
            [
                "# BCG-PPO 7B Mechanism Diagnostic",
                "",
                f"- diagnostics_dir: `{diag_dir}`",
                f"- check_csv: `{check_csv}`",
                f"- all_checks_pass: `{all_pass}`",
                "",
                "## Checks",
                "",
                "| check | status | detail |",
                "|---|---|---|",
                *[
                    f"| {row['check']} | {row['status']} | {str(row['detail']).replace('|', '/')} |"
                    for _, row in check_df.iterrows()
                ],
                "",
                "## Scope",
                "",
                "This diagnostic checks whether BCG-PPO logs gate, confidence, graph attention, "
                "action, and placebo perturbation evidence. It does not change reward, action "
                "space, route files, rerouting, or dynamic assignment.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return {"report": str(report), "check_csv": str(check_csv), "all_checks_pass": str(all_pass)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics_dir", default=str(DEFAULT_DIAG_DIR))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()
    result = diagnose(Path(args.diagnostics_dir), Path(args.output_dir))
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
