"""Independent arithmetic and frozen-input check for completed startup batch."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h20_startup/predictive_v1"


def main() -> None:
    result = json.loads((OUT / "decision.json").read_text())
    registration = json.loads((OUT / "registration.json").read_text())
    assert len(result["scores"]) == 36
    assert all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in registration["hashes"].items())
    for c in result["comparisons"]:
        gains = []
        for seed in registration["test_seeds"]:
            means = {}
            for v in (c["method"], c["baseline"]):
                rows = [r for r in result["scores"] if r["variant"] == v and r["simulation_seed"] == seed]
                assert {r["model_seed"] for r in rows} == {761, 762, 763}
                means[v] = statistics.mean(r["nll"] for r in rows)
            assert means[c["baseline"]] > 0
            gains.append(100 * (means[c["baseline"]] - means[c["method"]]) / means[c["baseline"]])
        assert all(abs(a-b) < 1e-9 for a, b in zip(gains, c["seed_gains_percent"]))
        assert abs(statistics.mean(gains) - c["mean_gain_percent"]) < 1e-9
        assert c["pass"] == (statistics.mean(gains) >= 1 and sum(g > 0 for g in gains) >= 2 and min(gains) >= -5)
    report = {"status": "PASS", "hashes_match": True, "decision_arithmetic_pass": True,
              "oracle_gate_pass": result["oracle_gate_pass"], "history_gate_pass": result["history_gate_pass"],
              "note": "Arithmetic audit does not establish control efficacy or eliminate model misspecification."}
    with (OUT / "independent_audit.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
