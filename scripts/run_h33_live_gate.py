"""Separately registered fresh full-horizon untrained governor gate, not training."""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SETTINGS = ROOT / "experiments/h33-service-deficit-ppo/settings_live_gate_v1.json"


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_new(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def atomic_status(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    save_new(temporary, value)
    os.replace(temporary, path)


def serial(value: Any) -> Any:
    if is_dataclass(value):
        return serial(asdict(value))
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def weights(model: Any) -> str:
    result = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        result.update(name.encode())
        result.update(value.detach().cpu().numpy().tobytes())
    return result.hexdigest()


def verify(reg: dict[str, Any]) -> None:
    for key in ("hashes", "protected_hashes", "library_hashes", "runtime_hashes"):
        for name, expected in reg[key].items():
            path = Path(name) if name.startswith("/") else ROOT / name
            if digest(path) != expected:
                raise RuntimeError("actual frozen input changed: " + name)


def actual_configuration(cfg: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    if (cfg["seed"] != 33101 or (cfg["seconds"], cfg["step_seconds"], cfg["action_ticks"], cfg["max_parallel"]) != (1800, .5, 20, 1)
            or cfg["device"] != "cpu" or not cfg["traffic_gate_authorized"]
            or any(cfg[k] for k in ("policy_training_authorized", "screen_authorized", "formal_authorized"))):
        raise ValueError("registered full-horizon untrained budget changed")
    native = reference["model"]
    if (native["update_interval"], native["ppo_epochs"], native["batch_size"]) != (1024, 4, 64):
        raise ValueError("native PPO budget changed")
    flags = dict(reference["world"])
    flags.update(seed=cfg["seed"], only_signal_control=True, disable_route_guidance=True,
                 disable_reroute=True, disable_dynamic_assignment=True, disable_emv_injection=True,
                 disable_emv_preemption=True, strict_signal_transition=True,
                 strict_yellow_duration_seconds=3., safety_diagnostics_enabled=True, no_warning=False,
                 behavior_data={"enabled": False}, behavior_state={"enabled": False},
                 behavior_reward={"enabled": False}, emv_preemption="none")
    return flags


def prepare() -> dict[str, Any]:
    import numpy as np
    import torch
    import yaml
    from utils.traffic.service_deficit_ppo import ServiceDeficitModel
    from scripts.check_h33_causal_source import verify as verify_source
    cfg = json.loads(SETTINGS.read_text())
    if json.loads((ROOT / cfg["source_result"]).read_text())["status"] != "SOURCE_PASS":
        raise RuntimeError("source gate did not pass")
    if json.loads((ROOT / cfg["source_review"]).read_text())["checks_failed"]:
        raise RuntimeError("independent source review failed")
    prior = json.loads((ROOT / cfg["source_registration"]).read_text())
    protected = {**prior["protected_hashes"], **prior["source_hashes"]}
    verify_source(protected)
    reference = yaml.safe_load((ROOT / cfg["reference_config"]).read_text())
    flags = actual_configuration(cfg, reference)
    output, runtime = ROOT / cfg["output_root"], Path(cfg["runtime_root"])
    output.mkdir(parents=True, exist_ok=False)
    runtime.mkdir(parents=True, exist_ok=False)
    inputs = runtime / "inputs"
    inputs.mkdir()
    for key, name in (("network_file", "network.net.xml"), ("route_file", "traffic.rou.xml")):
        shutil.copy2(ROOT / cfg[key], inputs / name)
        if digest(ROOT / cfg[key]) != digest(inputs / name):
            raise RuntimeError("input copy changed SHA")
    xml = ET.Element("configuration")
    data = ET.SubElement(xml, "input")
    ET.SubElement(data, "net-file", value=str(inputs / "network.net.xml"))
    ET.SubElement(data, "route-files", value=str(inputs / "traffic.rou.xml"))
    ET.SubElement(ET.SubElement(xml, "time"), "step-length", value="0.5")
    ET.SubElement(ET.SubElement(xml, "random_number"), "seed", value="33101")
    ET.SubElement(ET.SubElement(xml, "processing"), "scale", value="1.0")
    ET.ElementTree(xml).write(runtime / "runtime.sumocfg", encoding="utf-8", xml_declaration=True)
    sim = json.loads((ROOT / cfg["reference_sim"]).read_text())
    sim.update(seed=33101, name="h33b2_s33101", interval=.5, dir=str(ROOT / "data"),
               combined_file=str(runtime / "runtime.sumocfg"), scale=1., demand_scale=1., no_warning=False)
    for name, value in (("sim.json", sim), ("world_flags.json", flags), ("native_settings.json", {"model": reference["model"], "trainer": reference["trainer"]})):
        save_new(runtime / name, value)
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    initial = torch.nn.ModuleList([ServiceDeficitModel(16, 128, behavior_enabled=False) for _ in range(16)])
    torch.save(initial.state_dict(), runtime / "initial_model.pt")
    files = [SETTINGS, Path(__file__), ROOT / cfg["protocol"], ROOT / cfg["reference_config"],
             ROOT / cfg["reference_sim"], ROOT / cfg["network_file"], ROOT / cfg["route_file"],
             ROOT / "scripts/audit_h33_live_gate.py", ROOT / "tests/test_h33_live_configuration.py", ROOT / "environment.py"]
    for folder in ("utils/traffic", "agent", "world", "generator", "common", "trainer"):
        files.extend((ROOT / folder).rglob("*.py"))
    banned = {"setRoute", "setRouteID", "rerouteTraveltime", "rerouteEffort", "changeTarget", "setSpeed", "setAcceleration", "slowDown", "changeLane", "saveState", "loadState"}
    for source in (Path(__file__), ROOT / "utils/traffic/h33_causal_telemetry.py"):
        for call in ast.walk(ast.parse(source.read_text())):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in banned:
                raise RuntimeError("forbidden simulator mutation")
    modules = [importlib.import_module(n) for n in ("numpy", "torch", "yaml", "libsumo", "libsumo._libsumo", "traci")]
    reg = {"registered_utc": stamp(), "settings": cfg, "initial_model_sha": weights(initial),
           "hashes": {p.relative_to(ROOT).as_posix(): digest(p) for p in set(files)}, "protected_hashes": protected,
           "library_hashes": {m.__file__: digest(Path(m.__file__)) for m in modules},
           "runtime_hashes": {str(p): digest(p) for p in runtime.rglob("*") if p.is_file()},
           "traffic_budget_ticks": 3600, "traffic_optimizer_updates": 0}
    save_new(output / "registration.json", reg)
    verify(reg)
    p = subprocess.run([sys.executable, "-m", "unittest", "tests.test_h33_live_configuration", "-v"], cwd=ROOT,
                       capture_output=True, text=True, timeout=cfg["source_timeout_seconds"], env=dict(os.environ, PYTHONPATH=str(ROOT)))
    (output / "configuration_tests.log").write_text(p.stdout + p.stderr)
    save_new(output / "preparation.json", {"tests_code": p.returncode, "finished_utc": stamp(), "traffic_started": False})
    verify(reg)
    atomic_status(runtime / "status.json", {"status": "READY" if p.returncode == 0 else "FAIL_SOURCE"})
    if p.returncode:
        raise RuntimeError("actual configuration tests failed; no traffic")
    return reg


def child(reg: dict[str, Any]) -> None:
    import numpy as np
    import torch
    from agent.ppo import PPOAgent
    from common.registry import Registry
    from utils.traffic.h29_baseline_adapters import configure_registry
    from utils.traffic.h33_causal_telemetry import CausalTelemetry, collect_tick, incoming_metrics, runtime_layout
    from utils.traffic.service_deficit_ppo import (GovernorSettings, PolicyReceipt, ServiceDeficitModel,
        governor_mask, label_urgency, masked_distribution, permute_current_vehicles)
    from world.world_sumo import World
    cfg = reg["settings"]
    runtime = Path(cfg["runtime_root"])
    status = json.loads((runtime / "status.json").read_text())
    if status["status"] != "CLAIMED" or status["controller_pid"] != os.getppid():
        raise RuntimeError("child lacks actual controller claim")
    verify(reg)
    random.seed(33101)
    np.random.seed(33101)
    torch.manual_seed(33101)
    torch.set_num_threads(1)
    atomic_status(runtime / "status.json", {"status": "RUNNING", "pid": os.getpid(), "started_utc": stamp()})
    Registry.mapping["world_mapping"]["yaml_setting"] = SimpleNamespace(param=json.loads((runtime / "world_flags.json").read_text()))
    Registry.mapping["logger_mapping"]["path"] = SimpleNamespace(path=str(runtime))
    native = json.loads((runtime / "native_settings.json").read_text())
    configure_registry(native["model"], native["trainer"])
    result = {"status": "RUNNING", "actual_ticks": 0, "encoded_ticks": 0, "complete_intervals": 0, "traffic_updates": 0, "seed": 33101}
    started = time.monotonic()
    world = None
    try:
        world = World(str(runtime / "sim.json"), interface="libsumo")
        world.reset()
        world.subscribe(["lane_count", "lane_waiting_count", "pressure"])
        agents = [PPOAgent(world, i) for i in range(16)]
        world._update_infos()
        if not world.only_signal_control or not world.disable_route_guidance or world.is_behavior_reward_enabled():
            raise RuntimeError("only signal/unshaped reward boundary failed")
        if any(a.ob_length != 16 or a.reward_scale != 1 or a.stay_bonus != 0 for a in agents):
            raise RuntimeError("native dimensions/reward changed")
        layout = runtime_layout(world.eng, world.intersections)
        settings = GovernorSettings(cfg["minimum_green_seconds"], cfg["service_deadline_seconds"], cfg["receiver_block_threshold"])
        observer = CausalTelemetry(layout, settings)
        models = torch.nn.ModuleList([ServiceDeficitModel(16, 128, behavior_enabled=False) for _ in range(16)])
        models.load_state_dict(torch.load(runtime / "initial_model.pt", map_location="cpu", weights_only=True))
        bh = torch.nn.ModuleList([ServiceDeficitModel(16, 128, behavior_enabled=True) for _ in range(16)])
        perm = torch.nn.ModuleList([ServiceDeficitModel(16, 128, behavior_enabled=True) for _ in range(16)])
        bh.load_state_dict(models.state_dict())
        perm.load_state_dict(models.state_dict())
        if any(weights(m) != reg["initial_model_sha"] for m in (models, bh, perm)):
            raise RuntimeError("initial model SHA mismatch")
        roads = {i.id: [i.road_lane_mapping[r] for r in i.in_roads] for i in world.intersections}
        out_roads = {i.id: [i.road_lane_mapping[r] for r in i.out_roads] for i in world.intersections}
        save_new(runtime / "metadata.json", {"layout": serial(layout), "roads": roads, "out_roads": out_roads,
            "node_order": [i.id for i in world.intersections], "native_ob_order": [a.ob_generator.lanes for a in agents],
            "greens": {i.id: [p.state for p in i.green_phases] for i in world.intersections},
            "initial_model_sha": reg["initial_model_sha"], "behavior_labels_privileged": True})
        static = {v.attrib["id"]: (v.find("route").attrib["edges"].split(), v.attrib.get("type"))
                  for v in ET.parse(runtime / "inputs/traffic.rou.xml").getroot().findall("vehicle")}
        current = collect_tick(world.eng, layout, cfg["style_types"], world.intersections)
        current["detector_count"] = world.get_info("lane_count")
        save_new(runtime / "initial_tick.json", current)
        encoded = observer.observe(current)
        save_new(runtime / "initial_telemetry.json", serial(encoded))
        rng = np.random.default_rng(33101)
        with gzip.open(runtime / "raw_ticks.jsonl.gz", "xt", encoding="utf-8") as raw, \
             gzip.open(runtime / "telemetry.jsonl.gz", "xt", encoding="utf-8") as telemetry, \
             (runtime / "decisions.jsonl").open("x", encoding="utf-8") as decisions, \
             (runtime / "intervals.jsonl").open("x", encoding="utf-8") as intervals:
            for decision in range(180):
                actions, receipts, shadows = [], [], []
                for index, node in enumerate(world.intersections):
                    phase = current["phases"][node.id]
                    result["execution_context"] = {"decision": decision, "time": current["time"], "node": node.id, "stage": "governor"}
                    support = governor_mask(encoded["status"][node.id], phase["green"], phase["phase_age"], settings, yellow_target=phase["yellow_target"])
                    physical = agents[index]._build_feature(agents[index].get_ob(), agents[index].get_phase()).reshape(-1).tolist()
                    common = torch.tensor([physical + encoded["common"][node.id]], dtype=torch.float32)
                    behavior = torch.tensor([encoded["behavior"][node.id]], dtype=torch.float32)
                    other = permute_current_vehicles(encoded["queued_vehicles"][node.id], rng)
                    shuffled = torch.tensor(label_urgency(other, 120).reshape(1, 12))
                    with torch.no_grad():
                        logits, value = models[index](common, behavior)
                        shadow = [bh[index](common, behavior), perm[index](common, shuffled)]
                    if not all(torch.equal(logits, row[0]) and torch.equal(value, row[1]) for row in shadow):
                        raise RuntimeError("untrained shadow output parity failed")
                    mask = torch.tensor([support.allowed], dtype=torch.bool)
                    distribution = masked_distribution(logits, mask)
                    action = int(distribution.probs.argmax(-1)[0])
                    logp = float(distribution.log_prob(torch.tensor([action]))[0])
                    receipts.append(serial(PolicyReceipt.capture(common[0].tolist(), behavior[0].tolist(), support.allowed, action, logp)))
                    actions.append(action)
                    shadows.append({"mask_reason": support.reason, "urgent_movement": support.urgent_movement,
                                    "logits": logits[0].tolist(), "value": float(value[0]),
                                    "permutation": serial(other), "native_phase": agents[index].get_phase().tolist()})
                decisions.write(json.dumps({"decision": decision, "time": current["time"], "actions": actions,
                    "receipts": receipts, "shadow": shadows}, allow_nan=False) + "\n")
                decisions.flush()
                rewards = []
                for interval_tick in range(20):
                    result["execution_context"] = {"decision": decision, "interval_tick": interval_tick, "stage": "actual_tick"}
                    world.step(actions)
                    current = collect_tick(world.eng, layout, cfg["style_types"], world.intersections)
                    current.update(decision=decision, interval_tick=interval_tick, actions=actions,
                        metrics=incoming_metrics(current, roads), detector_count=world.get_info("lane_count"),
                        detector_queue=world.get_info("lane_waiting_count"),
                        rewards=[float(np.asarray(a.get_reward()).reshape(-1)[0]) for a in agents],
                        collisions=list(world.eng.simulation.getCollidingVehiclesIDList()),
                        teleports=list(world.eng.simulation.getStartingTeleportIDList()),
                        departed=list(world.eng.simulation.getDepartedIDList()), arrived=list(world.eng.simulation.getArrivedIDList()),
                        route_type={v: {"route": list(world.eng.vehicle.getRoute(v)), "type": world.eng.vehicle.getTypeID(v)} for v in current["vehicles"]})
                    raw.write(json.dumps(current, allow_nan=False) + "\n")
                    raw.flush()
                    result["actual_ticks"] += 1
                    rewards.append(current["rewards"])
                    if current["collisions"] or current["teleports"] or any(v not in static or (g["route"], g["type"]) != static[v] for v, g in current["route_type"].items()):
                        raise RuntimeError("NATIVE_SAFETY_ROUTE_TYPE_FAILURE")
                    encoded = observer.observe(current)
                    telemetry.write(json.dumps({"time": current["time"], "encoded": serial(encoded)}, allow_nan=False) + "\n")
                    telemetry.flush()
                    result["encoded_ticks"] += 1
                    if any(not e["intent_agreement"] for e in encoded["events"]):
                        raise RuntimeError("INTENT_ACTUAL_DISCHARGE_DISAGREEMENT")
                intervals.write(json.dumps({"decision": decision, "time": current["time"],
                    "native20tick_rewards": np.asarray(rewards, dtype=np.float32).mean(axis=0).tolist()}, allow_nan=False) + "\n")
                intervals.flush()
                result["complete_intervals"] += 1
                atomic_status(runtime / "status.json", {"status": "RUNNING", "pid": os.getpid(), "time": current["time"], "decision": decision + 1})
                if decision % 6 == 0:
                    print(f"[{stamp()}] h33b2 decision={decision+1}/180 time={current['time']} updates=0", flush=True)
        result["status"] = "RAW_COMPLETED_AUDIT_PENDING"
    except BaseException as exc:
        result.update(status="FAILED", exception_type=type(exc).__name__, exception=str(exc))
        print(f"[{stamp()}] H33B2 STOP {type(exc).__name__}: {exc}", flush=True)
    finally:
        result.update(finished_utc=stamp(), wall_seconds=time.monotonic() - started)
        if world is not None:
            result.update(unfinished_ids=list(world.eng.vehicle.getIDList()), completed_trips=len(world.vehicles),
                completed_only_travel_time=float(np.mean(list(world.vehicles.values()))) if world.vehicles else None)
            if "models" in locals():
                result.update(final_model_shas=[weights(m) for m in (models, bh, perm)],
                    native_optimizer_state_entries=[len(a.actor_opt.state) + len(a.critic_opt.state) for a in agents],
                    native_buffer_rows=[len(a.buffer) for a in agents])
            world.eng.close()
        save_new(runtime / "result.json", result)
    raise SystemExit(0 if result["status"] == "RAW_COMPLETED_AUDIT_PENDING" else 1)


def run(reg: dict[str, Any]) -> None:
    cfg = reg["settings"]
    output, runtime = ROOT / cfg["output_root"], Path(cfg["runtime_root"])
    with (runtime / "controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify(reg)
        if json.loads((runtime / "status.json").read_text())["status"] != "READY":
            raise RuntimeError("batch already claimed/completed/failed; no duplicate launch")
        atomic_status(runtime / "status.json", {"status": "CLAIMED", "controller_pid": os.getpid(), "started_utc": stamp()})
        with (runtime / "run.log").open("x", encoding="utf-8") as log:
            try:
                p = subprocess.run([sys.executable, "-u", str(Path(__file__)), "--child"], cwd=ROOT,
                    stdout=log, stderr=subprocess.STDOUT, timeout=cfg["wall_timeout_seconds"],
                    env=dict(os.environ, SUMO_HOME="/usr/share/sumo", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
                code = p.returncode
            except subprocess.TimeoutExpired:
                code = 124
                save_new(runtime / "controller_timeout.json", {"finished_utc": stamp()})
        atomic_status(runtime / "status.json", {"status": "AUDIT_PENDING", "child_code": code})
        manifest = {}
        for path in runtime.rglob("*"):
            if not path.is_file() or path.name == "controller.lock":
                continue
            destination = output / "runtime_receipts" / path.relative_to(runtime)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise RuntimeError("sync output already exists")
            shutil.copy2(path, destination)
            if digest(path) != digest(destination):
                raise RuntimeError("finished output copy mismatch")
            manifest[destination.relative_to(ROOT).as_posix()] = digest(destination)
        save_new(output / "sync_manifest.json", {"hashes": manifest, "child_code": code})
        verify(reg)
        p = subprocess.run([sys.executable, "scripts/audit_h33_live_gate.py", "--audit"], cwd=ROOT, capture_output=True, text=True, timeout=cfg["audit_timeout_seconds"])
        (output / "audit_stdout.log").write_text(p.stdout)
        (output / "audit_stderr.log").write_text(p.stderr)
        audit_path = output / "independent_audit.json"
        audit = json.loads(audit_path.read_text()) if audit_path.exists() else {"status": "AUDIT_ENGINEERING_ERROR"}
        final = {"status": audit["status"], "child_code": code, "audit_code": p.returncode, "finished_utc": stamp(), "training_authorized": False}
        save_new(output / "controller_result.json", final)
        atomic_status(runtime / "status.json", final)
        print(json.dumps(final))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.run == args.child:
        raise ValueError("choose run or claimed child")
    cfg = json.loads(SETTINGS.read_text())
    if args.child:
        child(json.loads((ROOT / cfg["output_root"] / "registration.json").read_text()))
    else:
        run(prepare())


if __name__ == "__main__":
    main()
