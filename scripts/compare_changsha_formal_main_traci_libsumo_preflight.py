"""Compare Changsha formal-main traci and libsumo preflight runtimes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


TRACI_RUNTIME = {
    "FixedTime": 9.0,
    "MaxPressure": 7.0,
    "DQN": 144.0,
    "DQN + Behavior State": 105.0,
    "DQN + Behavior State + Reward": 129.0,
    "BHA-DDQN": 248.0,
}


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    status_path = repo / "outputs/behavior_signal_summary/formal_main_preflight_wsl_gpu_libsumo_status.csv"
    output_path = repo / "outputs/behavior_signal_summary/changsha_formal_main_traci_libsumo_preflight_comparison.csv"

    status = pd.read_csv(status_path)
    rows = []
    for _, row in status.iterrows():
        experiment = row["experiment_name"]
        traci_runtime = TRACI_RUNTIME.get(experiment)
        libsumo_runtime = float(row["runtime_seconds"]) if pd.notna(row["runtime_seconds"]) else float("nan")
        rows.append(
            {
                "experiment": experiment,
                "traci_runtime_seconds": traci_runtime,
                "libsumo_runtime_seconds": libsumo_runtime,
                "speedup_ratio": traci_runtime / libsumo_runtime
                if traci_runtime and libsumo_runtime > 0
                else float("nan"),
                "libsumo_status": row["status"],
                "error_summary": row.get("error_summary", ""),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(output_path, index=False)
    print(output_path)
    print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
