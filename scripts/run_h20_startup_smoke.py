"""Isolated startup measurement smoke with explicit label linkage audit."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h20_measurement_pilot as pilot

OUT = ROOT / "outputs/behavior_signal_summary/dbh_h20_startup/smoke_v1"
PREFIX = "startup_smoke_v1_seed321"
TARGET = ROOT / "data/output_data/tsc/sumo_safety_s4_shared_ppo_lc/changsha4x4_safety_s4_seed321" / PREFIX


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    pilot.OUT, pilot.PREFIX, pilot.TARGET = OUT, PREFIX, TARGET
    if args.child:
        from utils.behavior.startup_collector import StartupCollector
        import utils.behavior.service_events as module
        module.ServiceEventCollector = StartupCollector
        pilot.child()
        return
    import scripts.run_dbh_safety_s4 as safety
    if OUT.exists() or TARGET.exists():
        raise FileExistsError("Preserve previous startup smoke")
    manifest = safety.checkpoint_manifest(321)
    paths = [Path(__file__), ROOT / "scripts/run_h20_measurement_pilot.py",
             ROOT / "utils/behavior/startup_collector.py", ROOT / "utils/behavior/startup_events.py",
             ROOT / "utils/behavior/service_events.py", ROOT / "world/world_sumo.py",
             ROOT / "experiments/h20-service-dynamics/protocol_startup_smoke_v1.md",
             ROOT / "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml"]
    hashes = {str(p.relative_to(ROOT)): pilot.digest(p) for p in paths}
    OUT.mkdir(parents=True)
    (TARGET / "model").mkdir(parents=True)
    for name in manifest:
        shutil.copy2(safety.source_model_dir(321) / name, TARGET / "model" / name)
    pilot.save("registration.json", {"hashes": hashes, "checkpoints": manifest, "training": False})
    pilot.save("status.json", {"status": "RUNNING", "pid": os.getpid()})
    try:
        env = os.environ.copy()
        env["SUMO_HOME"] = "/usr/share/sumo"
        with (OUT / "evaluation.log").open("x") as log:
            result = subprocess.run([sys.executable, "-u", str(Path(__file__)), "--child"],
                                    env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        if result.returncode:
            raise RuntimeError(f"startup smoke returncode {result.returncode}")
        safety.target_output = lambda seed: TARGET
        report = safety.analyze(321, (OUT / "evaluation.log").read_text())
        with (OUT / "crossings.jsonl").open() as stream:
            crossings = {(r["vehicle"], r["incoming_lane"], r["interval_end"]): r for r in map(json.loads, stream)}
        counts = Counter()
        with (OUT / "startup_events.jsonl").open() as stream:
            for row in map(json.loads, stream):
                counts["records"] += 1
                counts[row["termination"]] += 1
                assert row["pre_onset_feature_time"] <= row["green_onset_interval"][0]
                assert row["executed_action_id"] in (0, 1, 2, 3)
                assert row["intersection_id"]
                if row["empty_at_onset"]:
                    assert row["latency_interval"] is None and not row["event"]
                else:
                    counts["queued" if row["initially_queued"] else "unqueued"] += 1
                    assert row["pre_onset_features"] is not None
                if row["event"]:
                    event = crossings[(row["vehicle"], row["incoming_lane"], row["observation_end"])]
                    lo, hi = row["latency_interval"]
                    assert lo == max(0, event["interval_start"] - row["green_onset_interval"][1])
                    assert hi == event["interval_end"] - row["green_onset_interval"][0]
                else:
                    assert row["latency_interval"] is None
        old = json.loads((safety.OUTPUT / "seed321_safety_result.json").read_text())
        report.update(startup_counts=dict(counts), label_audit="PASS",
            frozen_hashes_match=all(pilot.digest(ROOT / p) == h for p, h in hashes.items()),
            noninterference=report["final_metric_line"] == old["final_metric_line"], control_effect="UNTESTED")
        report["startup_smoke_pass"] = bool(report["gate_pass"] and report["frozen_hashes_match"]
            and report["noninterference"] and counts["records"] > 100 and counts["EMPTY_NOT_ZERO_LATENCY"] > 0
            and counts["ORIGINAL_FRONT_CROSSING"] > 0)
        pilot.save("decision.json", report)
        pilot.save("status.json", {"status": "COMPLETED", "pass": report["startup_smoke_pass"]})
        print(json.dumps({k:report[k] for k in ("startup_smoke_pass", "startup_counts", "label_audit", "noninterference")}, indent=2))
    except Exception as error:
        pilot.save("status.json", {"status": "FAILED", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
