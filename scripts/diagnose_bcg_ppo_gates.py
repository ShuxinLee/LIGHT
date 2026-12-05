"""Collect BCG-PPO gate diagnostics from logs or agent diagnostics dumps."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


DIAG_KEYS = [
    "gate_mean",
    "gate_std",
    "confidence_mean",
    "confidence_min",
    "confidence_max",
    "attention_entropy",
    "behavior_embedding_norm",
    "traffic_embedding_norm",
    "fusion_delta_norm",
]


def parse_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""
    result = {"log_path": str(path), "has_traceback": "Traceback" in text}
    for key in DIAG_KEYS:
        match = re.findall(rf"{key}[=:]\s*([-+]?\d+(?:\.\d+)?)", text)
        result[key] = float(match[-1]) if match else None
    result["device_cuda_seen"] = "device=cuda" in text or "cuda" in text.lower()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log_dir",
        default="outputs/behavior_signal_bcg_ppo_smoke/changsha/logs",
    )
    parser.add_argument(
        "--output",
        default="outputs/behavior_signal_bcg_ppo_50ep/changsha/diagnostics/bcg_gate_diagnostics.json",
    )
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    rows = [parse_log(path) for path in sorted(log_dir.glob("*.log"))]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

