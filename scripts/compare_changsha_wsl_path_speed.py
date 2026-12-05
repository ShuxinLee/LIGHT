"""Compare Changsha runtime profile results across WSL mount locations.

This script only reads existing profiling CSV files and writes a compact
comparison table. It does not run training or change signal-control behavior.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _load_totals(path: Path, path_type: str) -> list[dict[str, object]]:
    df = pd.read_csv(path)
    rows: list[dict[str, object]] = []
    for _, row in df[df["stage"] == "TOTAL"].iterrows():
        steps = int(row["steps"])
        runtime = float(row["runtime_seconds"])
        rows.append(
            {
                "path_type": path_type,
                "experiment": row["experiment"],
                "steps": steps,
                "runtime_seconds": runtime,
                "seconds_per_step": runtime / steps if steps else float("nan"),
                "status": "COMPLETED",
            }
        )
    return rows


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    mounted_profile = repo / "outputs/behavior_signal_summary/changsha_wsl_runtime_profile.csv"
    ext4_profile = Path(
        "/home/lee/LibSignal-master-wsl-speedtest/outputs/behavior_signal_summary/"
        "changsha_wsl_runtime_profile.csv"
    )
    output = repo / "outputs/behavior_signal_summary/changsha_wsl_path_speed_comparison.csv"

    rows = _load_totals(mounted_profile, "mnt_e")
    if ext4_profile.exists():
        rows.extend(_load_totals(ext4_profile, "wsl_ext4"))
    else:
        rows.append(
            {
                "path_type": "wsl_ext4",
                "experiment": "missing_profile",
                "steps": 0,
                "runtime_seconds": float("nan"),
                "seconds_per_step": float("nan"),
                "status": "MISSING_PROFILE",
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False)
    print(output)
    print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
