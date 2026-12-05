"""Independent label/decision consistency audit; does not train or mutate inputs."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h20_predictive/v1"


def main() -> None:
    decision = json.loads((OUT / "decision.json").read_text())
    registration = json.loads((OUT / "registration.json").read_text())
    results = []
    for seed in (601, 602, 603, 611, 612, 613):
        directory = OUT / str(seed)
        crossings = set()
        with (directory / "crossings.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                crossings.add((row["vehicle"], row["incoming_lane"], row["interval_end"]))
        keys = set()
        counts = Counter()
        with (directory / "service_risk_sets.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                key = (row["vehicle"], row["incoming_lane"], row["start"])
                assert key not in keys, (seed, "duplicate risk set", key)
                keys.add(key)
                assert row["rank"] == 0
                assert 0 <= row["at_risk_steps"] <= 20
                counts[row["termination"]] += 1
                if row["event"]:
                    end = row["start"] + .5 * row["at_risk_steps"]
                    assert (row["vehicle"], row["incoming_lane"], end) in crossings
                    assert row["termination"] == "crossing"
                if row["at_risk_steps"] == 0:
                    assert not row["event"]
                    counts["zero_exposure"] += 1
        results.append({"seed": seed, "records": len(keys), "counts": dict(counts), "event_linkage_pass": True})
    for comparison in decision["comparisons"]:
        gains = []
        for seed in (611, 612, 613):
            values = {}
            for variant in (comparison["baseline"], "oracle"):
                rows = [r for r in decision["scores"] if r["simulation_seed"] == seed and r["variant"] == variant]
                assert {r["model_seed"] for r in rows} == {701, 702, 703}
                values[variant] = statistics.mean(r["nll"] for r in rows)
            gains.append(100 * (values[comparison["baseline"]] - values["oracle"]) / values[comparison["baseline"]])
        assert all(abs(a-b) < 1e-9 for a, b in zip(gains, comparison["seed_gains_percent"]))
        passed = statistics.mean(gains) >= 1 and sum(g > 0 for g in gains) >= 2 and min(gains) >= -5
        assert passed == comparison["pass"]
    unchanged = all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in registration["hashes"].items())
    assert unchanged
    report = {"status": "PASS", "label_audits": results, "frozen_hashes_match": unchanged,
              "prediction_decision": decision["status"], "control_improvement": "NOT_MEASURED"}
    destination = OUT / "independent_audit.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
