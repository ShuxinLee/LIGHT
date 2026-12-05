"""Check rich gate label provenance and arithmetic without refitting predictors."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h20_predictive/rich_v2"


def main() -> None:
    registration = json.loads((OUT / "registration.json").read_text())
    decision = json.loads((OUT / "decision.json").read_text())
    audits = []
    for seed in registration["train_seeds"] + registration["heldout_seeds"]:
        directory = OUT / str(seed)
        with (directory / "crossings.jsonl").open() as stream:
            crossings = {(r["vehicle"], r["incoming_lane"], r["interval_end"])
                         for r in map(json.loads, stream)}
        keys = set()
        events = exposed = 0
        with (directory / "service_risk_sets.jsonl").open() as stream:
            for row in map(json.loads, stream):
                key = (row["vehicle"], row["incoming_lane"], row["start"])
                assert key not in keys
                keys.add(key)
                assert len(row["rich_features"]) == 10 and len(row["history_features"]) == 3
                assert 0 <= row["history_span"] <= 30
                assert row["rank"] == 0 and 0 <= row["at_risk_steps"] <= 20
                exposed += row["at_risk_steps"] > 0
                if row["event"]:
                    events += 1
                    assert (row["vehicle"], row["incoming_lane"], row["start"] + .5 * row["at_risk_steps"]) in crossings
        assert events >= 100
        audits.append({"seed": seed, "records": len(keys), "exposed": exposed, "events": events})
    for comparison in decision["comparisons"]:
        gains = []
        for seed in registration["heldout_seeds"]:
            averages = {}
            for variant in (comparison["method"], comparison["baseline"]):
                rows = [r for r in decision["scores"] if r["simulation_seed"] == seed and r["variant"] == variant]
                assert {r["model_seed"] for r in rows} == {721, 722, 723}
                averages[variant] = statistics.mean(r["nll"] for r in rows)
            b = averages[comparison["baseline"]]
            gains.append(100 * (b - averages[comparison["method"]]) / b)
        assert all(abs(a - b) < 1e-9 for a, b in zip(gains, comparison["seed_gains_percent"]))
        assert abs(statistics.mean(gains) - comparison["mean_gain_percent"]) < 1e-9
        assert comparison["pass"] == (statistics.mean(gains) >= 1 and sum(g > 0 for g in gains) >= 2 and min(gains) >= -5)
    assert all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in registration["hashes"].items())
    report = {"status": "PASS", "label_and_history_audits": audits, "input_hashes_match": True,
              "oracle_gate_pass": decision["oracle_gate_pass"], "history_gate_pass": decision["history_gate_pass"],
              "efficacy_claim_authorized": False}
    with (OUT / "independent_audit.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
