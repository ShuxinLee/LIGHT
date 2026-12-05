"""Untouched seed-1403 replication authorized by the frozen H22 gate."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_h22_high_res_service as audit
from scripts import run_h22_high_res_service_trace as base


SEED = 1403
OUT = ROOT / "outputs/behavior_signal_summary/dbh_h22/high_res_service_replication_1403_v1"
PREFIX = "h22_highres_replication_1403_v1"


def configure() -> None:
    base.OUT = OUT
    base.SEEDS = (SEED,)
    base.PREFIX = PREFIX
    base.network_name = lambda seed: "changsha4x4_h22_highres_seed{}".format(seed)
    base.sim_config = lambda seed: ROOT / "configs/sim/{}.cfg".format(base.network_name(seed))
    base.seed_output = lambda seed: OUT / str(seed)
    base.target_output = lambda seed: (
        ROOT / "data/output_data/tsc/sumo_safety_s4_shared_ppo_lc"
        / base.network_name(seed) / PREFIX
    )
    audit.SOURCE = OUT


def write_audit() -> Dict[str, Any]:
    directory = OUT / "audit"
    directory.mkdir()
    events, engineering = audit.classify_seed(SEED)
    summary = audit.summarize(SEED, events, engineering)
    fields = ["seed", "metric", "value_seconds", "type", "intersection",
              "link_index", "incoming", "outgoing", "green_onset", "vehicle"]
    with (directory / "events.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in events)
    decision = (
        "PASS_H22_UNTOUCHED_REPLICATION"
        if summary["passed"] else "FAIL_H22_UNTOUCHED_REPLICATION"
    )
    result = {
        "decision": decision,
        "passed": summary["passed"],
        "seed": summary,
        "simulations": 1,
        "model_fits": 0,
        "policy_updates": 0,
        "controller_authorized": False,
        "training_authorized": False,
    }
    base.write_json(directory / "decision.json", result)
    (directory / "report.md").write_text(
        "\n".join([
            "# H22 untouched seed-1403 replication", "",
            "Decision: `{}`.".format(decision), "",
            "- Engineering gate: `{}`".format(summary["engineering"]["passed"]),
            "- Availability gate: `{}`".format(summary["availability_pass"]),
            "- Mechanism gate: `{}`".format(summary["mechanism_pass"]),
            "- Startup counts: `{}`".format(summary["counts"]["startup"]),
            "- Headway counts: `{}`".format(summary["counts"]["headway"]),
            "- Startup medians: `{}`".format(summary["medians"]["startup"]),
            "- Headway medians: `{}`".format(summary["medians"]["headway"]),
            "- Eligible strata: `{}`".format(summary["eligible_strata"]),
            "- Aggressive-lower shares: `{}`".format(summary["aggressive_lower_share"]),
            "",
            "This is controlled synthetic mechanism evidence, not a traffic-control benefit claim.",
        ]), encoding="utf-8"
    )
    return result


def main() -> None:
    configure()
    os.chdir(ROOT)
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        base.child(int(sys.argv[2]))
        return
    authorization = json.loads(
        (ROOT / "outputs/behavior_signal_summary/dbh_h22/high_res_service_v1_recovery1/audit/independent_audit.json")
        .read_text(encoding="utf-8")
    )
    if authorization["status"] != "PASS_INDEPENDENT_AUDIT":
        raise RuntimeError("seed 1403 replication is not authorized")
    if OUT.exists() or base.sim_config(SEED).exists() or base.target_output(SEED).exists():
        raise FileExistsError("seed 1403 replication artifacts already exist")
    OUT.mkdir(parents=True)
    staged = base.stage_seed(SEED)
    registered = [
        base.PROTOCOL, base.RECOVERY, base.RECOVERY_V2, base.NETWORK, base.ROUTE,
        base.ROUTE_AUDIT, ROOT / "scripts/run_h22_high_res_service_trace.py",
        ROOT / "scripts/audit_h22_high_res_service.py", Path(__file__),
        ROOT / "world/world_sumo.py", ROOT / "trainer/tsc_trainer.py",
        ROOT / "configs/tsc/safety_s4_shared_ppo_lc.yml",
    ]
    hashes = {str(path.relative_to(ROOT)): base.digest(path) for path in registered}
    base.write_json(OUT / "registration.json", {
        "authorized_by": "PASS_INDEPENDENT_AUDIT",
        "seed": SEED, "step_length": 0.1, "ticks": 18000,
        "physical_seconds": 1800.0, "action_interval_ticks": 200,
        "training": False, "policy_updates": 0, "hashes": hashes,
        "staged_files": [str(path.relative_to(ROOT)) for path in staged],
    })
    base.write_json(OUT / "status.json", {
        "status": "RUNNING", "seed": SEED, "started_at": base.now(),
    })
    log_path = OUT / "run.log"
    started = time.monotonic()
    environment = dict(os.environ, SUMO_HOME="/usr/share/sumo")
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.run(
            [sys.executable, "-u", str(Path(__file__)), "--child", str(SEED)],
            cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
            timeout=3600,
        )
    if process.returncode:
        base.write_json(OUT / "status.json", {
            "status": "FAILED", "seed": SEED, "returncode": process.returncode,
            "seconds": time.monotonic() - started,
        })
        raise RuntimeError("H22 replication failed; preserved run.log")
    trace = json.loads((OUT / str(SEED) / "trace_audit.json").read_text(encoding="utf-8"))
    copied = all(
        base.digest(base.target_output(SEED) / "model" / name) == value
        for name, value in base.checkpoint_manifest().items()
    )
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    status = {
        "status": "COMPLETED", "seed": SEED, "ended_at": base.now(),
        "seconds": time.monotonic() - started, "ticks": trace["ticks"],
        "physical_seconds": trace["end_time"] - trace["start_time"],
        "copied_checkpoints_match": copied,
        "registered_hashes_unchanged": all(
            base.digest(ROOT / path) == value for path, value in hashes.items()
        ),
        "harmful_error_count": sum(log_text.lower().count(term.lower()) for term in base.HARMFUL),
    }
    base.write_json(OUT / str(SEED) / "status.json", status)
    base.write_json(OUT / "status.json", status)
    result = write_audit()
    print(json.dumps({"decision": result["decision"], "seconds": status["seconds"]}, sort_keys=True))


if __name__ == "__main__":
    main()
