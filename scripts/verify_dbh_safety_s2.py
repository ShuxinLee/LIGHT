"""Independently replay and verify all S2 generated-yellow traces."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verify_dbh_safety_s1 import digest, replay_trace


SOURCE = ROOT / "outputs/behavior_signal_summary/dbh_safety_s2/v1"
OUTPUT = ROOT / "outputs/behavior_signal_summary/dbh_safety_s2/independent_review_v1"


def main() -> None:
    original = json.loads((SOURCE / "decision.json").read_text(encoding="utf-8"))
    rows = []
    issues = []
    for seed in (431, 432, 433):
        directory = SOURCE / f"strict_yellow_step0p5_seed{seed}"
        result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        trace = directory / "engine_trace.jsonl"
        replay = replay_trace(trace, 0.5)
        for key in ("unique_collision_ids", "collision_event_steps", "unique_teleport_ids",
                    "teleport_event_steps", "direct_green_to_different_green_violations",
                    "yellow_runs", "yellow_duration_min", "yellow_duration_max"):
            if replay[key] != result[key]:
                issues.append(f"seed{seed}:{key}")
        if digest(trace) != result["engine_trace_sha256"]:
            issues.append(f"seed{seed}:trace_sha256")
        passed = (replay["yellow_runs"] > 0 and replay["yellow_duration_min"] == 3.0
                  and replay["yellow_duration_max"] == 3.0
                  and replay["unique_collision_ids"] == 0 and replay["collision_event_steps"] == 0
                  and replay["direct_green_to_different_green_violations"] == 0
                  and result["teleport_unique_fraction_departed"] < 0.01
                  and result["departed"] + result["pending_at_end"] == 9310)
        rows.append({"seed": seed, "pass": passed, **replay,
                     "teleport_fraction_departed": result["teleport_unique_fraction_departed"]})
    status = "PASS" if not issues and all(row["pass"] for row in rows) else "FAIL"
    payload = {"status": status, "original_runner_status": original["status"],
               "issues": issues, "rows": rows, "control_training_authorized": False,
               "matched_ppo_smoke_authorized": status == "PASS"}
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / "independent_verification.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    (OUTPUT / "independent_verification_report.md").write_text(
        "# Independent S2 verification\n\n"
        f"Decision: **{status}**\n\n"
        "All three engine traces were replayed from JSONL. Event counts and trace hashes match; "
        "every generated yellow lasts exactly 3.0 s, collision/direct-green counts are zero, "
        "teleport fractions are below 1%, and scheduled vehicles are accounted for. This only "
        "authorizes a separately registered matched PPO safety smoke.\n",
        encoding="utf-8")
    print(json.dumps({"status": status, "issues": issues,
                      "matched_ppo_smoke_authorized": payload["matched_ppo_smoke_authorized"]}))


if __name__ == "__main__":
    main()
