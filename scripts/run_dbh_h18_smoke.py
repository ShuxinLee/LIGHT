"""H18 isolated smoke launcher. There is deliberately no long-training mode."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("base", "count", "behavior", "shuffled")
NETWORK = "changsha4x4_behavior_spatially_heterogeneous"
ROUTE = "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.rou.xml"
ROUTE_HASH = "EC3BC9015AC769E71612870B9C28E7C3BB86C1AA3655D5557ECC842DA76126C3"
INPUT_HASHES = {
    ROUTE: ROUTE_HASH,
    "data/raw_data/changsha4x4/changsha4x4.net.xml": "77846F0413F05A3DFC78F0BEC381082FD9F193578854DDEBA4D1EA53527BF5C7",
    "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.vtype.xml": "B33731F3E6595391CF238C8EBABCEAB38ADD75AE5DBC6BCF15576E4B34B107F0",
    "data/behavior/changsha/behavior_vehicle_profiles.json": "A22485E52E0DD2273290AF6BC11E7D1429E2BD099E1377B33B5D6066DB8F3BB4",
    "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous_route_equivalence_audit.md": "CC39386CEC6947EEF9056EBD863C33EB24E849E691564F34EF73F560DB92ED1A",
}


def audit(method: str) -> dict:
    from common.utils import load_config
    if method not in METHODS:
        raise ValueError("unknown H18 method")
    config_name = f"smoke_redesign_h18_{method}"
    config, _, errors = load_config(str(ROOT / "configs/tsc" / f"{config_name}.yml"))
    if errors:
        raise ValueError(f"config include errors: {errors}")
    if any(config["trainer"][k] != v for k, v in {"episodes": 1, "steps": 300, "test_steps": 300}.items()):
        raise ValueError("H18 launcher permits only 1ep/300-step smoke")
    if config["model"]["name"] != config_name or config["model"]["update_interval"] != 16:
        raise ValueError("invalid smoke model mapping")
    if method != "base" and config["model"].get("h18_behavior_mode") != method:
        raise ValueError("H18 observation control does not match the method")
    reference, _, reference_errors = load_config(str(ROOT / "configs/tsc/smoke_redesign_h18_base.yml"))
    if reference_errors:
        raise ValueError("invalid base configuration")
    for section in ("trainer", "world", "redesign_h18"):
        if config[section] != reference[section]:
            raise ValueError(f"non-model intervention in {section}")
    normalized = {k: v for k, v in config["model"].items() if k not in ("name", "h18_behavior_mode")}
    base_model = {k: v for k, v in reference["model"].items() if k != "name"}
    if normalized != base_model:
        raise ValueError("non-H18 model parameters differ from the matched control")
    stage = config["redesign_h18"]
    if stage["seed"] != 351 or stage["network"] != NETWORK or stage["screening_authorized"] or stage["confirmation_authorized"]:
        raise ValueError("smoke stage metadata changed")
    for key in ("only_signal_control", "disable_route_guidance", "disable_reroute", "disable_dynamic_assignment"):
        if config["world"].get(key) is not True:
            raise ValueError(f"missing H18 boundary: {key}")
    for key in ("behavior_reward", "behavior_data", "behavior_state"):
        if config["world"][key]["enabled"]:
            raise ValueError(f"legacy behavior module is forbidden: {key}")
    for key in ("behavior_gate", "behavior_graph", "behavior_confidence"):
        if config["model"].get(key) is not False:
            raise ValueError(f"unexpected module: {key}")
    observed_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest().upper() for name in INPUT_HASHES}
    if observed_hashes != INPUT_HASHES:
        raise ValueError("frozen simulator input or route equivalence record changed")
    network = json.loads((ROOT / "configs/sim" / f"{NETWORK}.cfg").read_text(encoding="utf-8"))
    if (Path(network["dir"]) / network["flowFile"]).as_posix() != ROUTE:
        raise ValueError("network does not load the frozen route")
    if (Path(network["dir"]) / network["roadnetFile"]).as_posix() != "data/raw_data/changsha4x4/changsha4x4.net.xml":
        raise ValueError("network does not load the frozen roadnet")
    if network["vtype_file"] != "data/sumo/changsha4x4/heterogeneity_scenarios/spatially_heterogeneous.vtype.xml":
        raise ValueError("vehicle profile mapping changed")
    if network["scale"] != 1.0 or network["demand_scale"] != 1.0 or network["interval"] != 1.0 or network["yellow_length"] != 3:
        raise ValueError("demand, simulator interval, or yellow length changed")
    return {"config": config_name, "method": method, "route_sha256": observed_hashes[ROUTE],
            "input_hashes": observed_hashes, "status": "PASS", "long_training_enabled": False}


def resolve_output_dir(method: str, prefix: str) -> Path:
    from common.utils import load_config
    from utils.logger import get_output_file_path
    config, _, errors = load_config(str(ROOT / "configs/tsc" / f"smoke_redesign_h18_{method}.yml"))
    if errors or Path(prefix).name != prefix:
        raise ValueError("invalid smoke output mapping")
    config["command"] = {"task": "tsc", "world": "sumo", "agent": f"smoke_redesign_h18_{method}",
                         "network": NETWORK, "prefix": prefix}
    path = (ROOT / get_output_file_path(config)).resolve()
    path.relative_to(ROOT)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--execute-smoke", action="store_true")
    parser.add_argument("--child-prefix", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    result = audit(args.method)
    if not args.execute_smoke:
        print(json.dumps(result, sort_keys=True))
        return
    if sys.platform != "linux":
        raise RuntimeError("execute the SUMO smoke in the configured WSL environment")
    if args.child_prefix:
        import agent.behavior_queue_dynamics_ppo  # noqa: F401
        sys.argv = [
            "run.py", "--thread_num", "1", "--ngpu", "0", "--prefix", args.child_prefix,
            "--seed", "351", "--debug", "False", "--interface", "libsumo",
            "--delay_type", "apx", "--task", "tsc", "--agent", result["config"],
            "--world", "sumo", "--network", NETWORK, "--dataset", "onfly",
        ]
        runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
        return
    import fcntl
    summary = ROOT / "outputs/behavior_signal_summary/dbh_redesign_h18_smoke"
    summary.mkdir(parents=True, exist_ok=True)
    with (summary / "controller.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        prefix = f"h18_smoke_{args.method}_seed351_{stamp}"
        log_path = summary / f"{prefix}.log"
        status_path = summary / f"{prefix}.json"
        output_dir = resolve_output_dir(args.method, prefix)
        if output_dir.exists():
            raise FileExistsError("refusing to reuse an existing smoke output directory")
        status = {
            **result, "status": "RUNNING", "seed": 351, "episodes": 1,
            "steps": 300, "test_steps": 300, "prefix": prefix,
            "log_path": str(log_path.relative_to(ROOT)),
            "output_dir": output_dir.relative_to(ROOT).as_posix(),
        }
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        try:
            with log_path.open("x", encoding="utf-8") as log:
                child = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "--method", args.method,
                     "--execute-smoke", "--child-prefix", prefix],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=600,
                )
            body = log_path.read_text(encoding="utf-8", errors="replace")
            final_present = "Final Travel Time is" in body and "episode:1/1" in body
            diagnostic_present = args.method == "base" or "[H18QueueDynamicsDiagnostic]" in body
            status.update(exit_code=child.returncode, final_test_present=final_present,
                          diagnostic_present=diagnostic_present)
            if child.returncode != 0 or not final_present or not diagnostic_present or not output_dir.is_dir():
                raise RuntimeError("H18 smoke did not complete with final test and mechanism diagnostics")
            status["status"] = "COMPLETED"
        except Exception:
            status["status"] = "FAILED"
            status["error"] = traceback.format_exc()
            raise
        finally:
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            print(json.dumps(status, sort_keys=True))


if __name__ == "__main__":
    main()
