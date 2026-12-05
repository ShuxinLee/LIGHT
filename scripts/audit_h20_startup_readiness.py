"""Audit existing logs for prospective startup inputs; never reconstruct missing data."""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/behavior_signal_summary/dbh_h20_predictive/rich_v2"
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h20_startup/readiness_v1"


def main() -> None:
    if OUT.exists():
        raise FileExistsError("Preserve previous readiness audit")
    rows = []
    for seed in (621, 622, 623, 631, 632, 633):
        counts = Counter()
        path = SOURCE / str(seed) / "service_risk_sets.jsonl"
        with path.open() as stream:
            for record in map(json.loads, stream):
                counts["records"] += 1
                counts["grid_aligned_landmarks"] += abs(record["start"] % 10) < 1e-8
                counts["zero_exposure"] += record["at_risk_steps"] == 0
                counts["explicit_green_onset"] += "green_onset_interval" in record
                counts["pre_onset_feature_timestamp"] += "pre_onset_feature_time" in record
                counts["executed_action_id"] += "executed_action_id" in record
                counts["initially_queued_flag"] += "initially_queued" in record
        safety = json.loads((SOURCE / str(seed) / "safety.json").read_text())
        with (ROOT / safety["step_log"]).open() as stream:
            sample = next(json.loads(line) for line in stream if json.loads(line).get("mode") == "FINAL_TEST")
        counts["step_has_explicit_intersection_order"] = int("intersection_ids" in sample["signal_safety"])
        rows.append({"seed": seed, **dict(counts)})
    report = {"status": "NEW_PROSPECTIVE_COLLECTION_REQUIRED", "audits": rows,
              "startup_training_from_existing_landmarks_authorized": False,
              "counterfactual_action_labels_available": False,
              "reason": "Sustained-green clock-grid landmarks do not include pre-onset features and explicit green onset.",
              "next_action": "Implement read-only onset-triggered collector with explicit intersection/lane/action identities; test before registering new simulation splits.",
              "quota_snapshot": {"short_window_remaining_percent": 42, "weekly_remaining_percent": 75,
                                  "scope": "account_shared_not_task_cost"}}
    OUT.mkdir(parents=True)
    (OUT / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
