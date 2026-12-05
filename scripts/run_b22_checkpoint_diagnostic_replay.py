"""Checkpoint-only B22 replay with SUMO warnings enabled."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_b22_baseline_screen as screen

SOURCE = ROOT / "outputs/behavior_signal_summary/b22_baselines/screen_v1"
OUT = ROOT / "outputs/behavior_signal_summary/b22_baselines/checkpoint_diagnostic_replay_v1"
PROTOCOL = ROOT / "experiments/b22-baseline-selection/protocol_checkpoint_diagnostic_replay_v1.md"
METHODS = {
    "fixedtime": ("fixedtime", False),
    "maxpressure": ("maxpressure", False),
    "ppo": ("ppo", True),
    "shared_ppo_lc": ("exp_redesign_h4_shared_ppo_lc", True),
}
SEEDS = (1111, 1112, 1113)
PHASE_PATTERN = re.compile(r'"signal_phase_indices":\s*(\[[^\]]*\])')
WARNING_PATTERN = re.compile(
    r"Teleporting vehicle ['\"](?P<vehicle>[^'\"]+)['\"](?:;|:)\s*(?P<reason>.*)",
    re.IGNORECASE,
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def name(method: str, seed: int) -> str:
    return f"b22_diag_{method}_s{seed}"


def output_path(run_name: str, seed: int) -> Path:
    return ROOT / "data/output_data/tsc" / f"sumo_{run_name}" / run_name / f"seed{seed}"


def step_signature(path: Path) -> dict[str, object]:
    phase_hash = hashlib.sha256()
    records = 0
    teleports = 0
    collisions = 0
    with path.open(errors="replace") as stream:
        for line in stream:
            records += 1
            match = PHASE_PATTERN.search(line)
            if match is None:
                raise RuntimeError(f"Missing signal phase indices in {path}:{records}")
            phase_hash.update(match.group(1).encode())
            phase_hash.update(b"\n")
            if '"teleport_start_ids": []' not in line or '"collision_ids": []' not in line:
                record = json.loads(line)
                safety = record["signal_safety"]
                teleports += len(safety.get("teleport_start_ids", []))
                collisions += len(safety.get("collision_ids", []))
    return {
        "records": records,
        "phase_sequence_sha256": phase_hash.hexdigest(),
        "teleport_starts": teleports,
        "collisions": collisions,
    }


def parse_warnings(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in path.read_text(errors="replace").splitlines():
        match = WARNING_PATTERN.search(line)
        if match:
            rows.append({
                "vehicle_id": match.group("vehicle"),
                "reason_text": match.group("reason").strip(),
                "raw_warning": line.strip(),
            })
    return rows


def prepare() -> dict[str, object]:
    import yaml

    if OUT.exists():
        raise FileExistsError(f"Preserving existing diagnostic replay: {OUT}")
    OUT.mkdir(parents=True)
    source_registration = json.loads((SOURCE / "registration.json").read_text())
    source_runs = {item["run_name"]: item for item in source_registration["runs"]}
    hashes: dict[str, str] = {
        str(PROTOCOL.relative_to(ROOT)): digest(PROTOCOL),
        str(Path(__file__).relative_to(ROOT)): digest(Path(__file__)),
        str((SOURCE / "registration.json").relative_to(ROOT)): digest(SOURCE / "registration.json"),
        "common/read_only_metrics.py": digest(ROOT / "common/read_only_metrics.py"),
        "trainer/tsc_trainer.py": digest(ROOT / "trainer/tsc_trainer.py"),
        "world/world_sumo.py": digest(ROOT / "world/world_sumo.py"),
    }
    runs: list[dict[str, object]] = []
    for method, (_, learned) in METHODS.items():
        for seed in SEEDS:
            source_name = f"b22_{method}_screen_s{seed}"
            source_spec = source_runs[source_name]
            source_config = ROOT / str(source_spec["config"])
            source_sim = ROOT / str(source_spec["sim_config"])
            source_runtime = json.loads((SOURCE / source_name / "runtime.json").read_text())
            source_decision = json.loads((SOURCE / source_name / "decision.json").read_text())
            run_name = name(method, seed)
            directory = OUT / run_name
            directory.mkdir()
            config = yaml.safe_load(source_config.read_text())
            config["world"]["no_warning"] = False
            config["model"].update(name=run_name, train_model=False, test_model=True, load_model=True)
            config["logger"]["save_model"] = False
            config_path = ROOT / "configs/tsc" / f"{run_name}.yml"
            if config_path.exists():
                raise FileExistsError(config_path)
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))

            sim = json.loads(source_sim.read_text())
            sim.update(name=run_name, no_warning=False)
            source_sumocfg = Path(str(sim["combined_file"]))
            if not source_sumocfg.is_absolute():
                source_sumocfg = ROOT / source_sumocfg
            tree = ET.parse(source_sumocfg)
            runtime_sumocfg = directory / "runtime.sumocfg"
            tree.write(runtime_sumocfg)
            sim["combined_file"] = str(runtime_sumocfg.resolve())
            sim_path = ROOT / "configs/sim" / f"{run_name}.cfg"
            if sim_path.exists():
                raise FileExistsError(sim_path)
            sim_path.write_text(json.dumps(sim, indent=2))

            checkpoint_hashes: dict[str, str] = {}
            if learned:
                source_model = ROOT / str(source_spec["output_dir"]) / "model"
                target_model = output_path(run_name, seed) / "model"
                target_model.mkdir(parents=True, exist_ok=True)
                checkpoints = sorted(source_model.glob("50_*.pt"))
                if len(checkpoints) != 16:
                    raise RuntimeError(f"Expected 16 episode-50 checkpoints for {source_name}")
                for checkpoint in checkpoints:
                    target = target_model / checkpoint.name
                    shutil.copy2(checkpoint, target)
                    if digest(target) != digest(checkpoint):
                        raise RuntimeError(f"Checkpoint copy mismatch: {checkpoint}")
                    checkpoint_hashes[str(checkpoint.relative_to(ROOT))] = digest(checkpoint)
                    checkpoint_hashes[str(target.relative_to(ROOT))] = digest(target)
            source_step = ROOT / str(source_runtime["final_test_step_log"])
            source_signature = step_signature(source_step)
            spec = {
                "run_name": run_name,
                "source_run_name": source_name,
                "method": method,
                "seed": seed,
                "learned": learned,
                "episodes_loaded": 50 if learned else 0,
                "training_enabled": False,
                "test_simulation_seconds": 3600,
                "config": str(config_path.relative_to(ROOT)),
                "sim_config": str(sim_path.relative_to(ROOT)),
                "output_dir": str(output_path(run_name, seed).relative_to(ROOT)),
                "log_path": str((directory / "run.log").relative_to(ROOT)),
                "source_decision": source_decision,
                "source_signature": source_signature,
            }
            runs.append(spec)
            save(directory / "status.json", {"status": "PENDING"})
            for path in (source_config, source_sim, source_step, config_path, sim_path, runtime_sumocfg):
                hashes[str(path.relative_to(ROOT))] = digest(path)
            hashes.update(checkpoint_hashes)
    registration = {
        "created_before_runs": True,
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "source_screen": str(SOURCE.relative_to(ROOT)),
        "methods": list(METHODS),
        "seeds": list(SEEDS),
        "max_parallel": 3,
        "only_warning_visibility_changed": True,
        "hashes": hashes,
        "runs": runs,
    }
    save(OUT / "registration.json", registration)
    write_status(runs)
    return registration


def child(run_name: str) -> None:
    import agent  # noqa: F401
    from common.registry import Registry

    registration = json.loads((OUT / "registration.json").read_text())
    spec = next(item for item in registration["runs"] if item["run_name"] == run_name)
    model_key = METHODS[str(spec["method"])][0]
    Registry.mapping["model_mapping"][run_name] = Registry.mapping["model_mapping"][model_key]
    metrics: list[object] = []
    screen.install_common_metrics(metrics)
    sys.argv = [
        "run.py", "-t", "tsc", "-a", run_name, "-w", "sumo", "-n", run_name,
        "-d", "onfly", "--interface", "libsumo", "--seed", str(spec["seed"]),
        "--prefix", f"seed{spec['seed']}", "--ngpu", "0", "--debug", "false",
    ]
    runpy.run_path(str(ROOT / "run.py"), run_name="__main__")
    if len(metrics) != 1:
        raise RuntimeError(f"Expected one metric instance, found {len(metrics)}")
    metric = metrics[0]
    logger_dir = output_path(run_name, int(spec["seed"])) / "logger"
    step_files = list(logger_dir.glob("*_STEP.jsonl"))
    if len(step_files) != 1:
        raise RuntimeError(f"Expected one replay step log, found {len(step_files)}")
    runtime = {
        "common": metric.b22_common.result(),
        "native": {
            "queue": float(metric.queue()),
            "delay": float(metric.delay()),
            "travel_time": float(metric.real_average_travel_time()),
            "throughput": int(metric.throughput()),
        },
        "step_log": str(step_files[0].relative_to(ROOT)),
        "signature": step_signature(step_files[0]),
    }
    save(OUT / run_name / "runtime.json", runtime)


def execute(spec: dict[str, object], hashes: dict[str, str]) -> dict[str, object]:
    run_name = str(spec["run_name"])
    directory = OUT / run_name
    started = time.time()
    try:
        if not all((ROOT / path).exists() and digest(ROOT / path) == expected for path, expected in hashes.items()):
            raise RuntimeError("Registered input or checkpoint drift")
        with (directory / "run.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", __file__, "--child", run_name],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, SUMO_HOME="/usr/share/sumo"),
            )
            save(directory / "status.json", {"status": "RUNNING", "pid": process.pid, "start_time": started})
            code = process.wait(timeout=1800)
        runtime = json.loads((directory / "runtime.json").read_text())
        source = spec["source_decision"]
        source_signature = spec["source_signature"]
        signature = runtime["signature"]
        common = runtime["common"]
        warnings = parse_warnings(directory / "run.log")
        for row in warnings:
            row.update(run_name=run_name, method=str(spec["method"]), seed=str(spec["seed"]))
        checks = {
            "exit_ok": code == 0,
            "training_disabled": spec["training_enabled"] is False,
            "records_match": signature["records"] == source_signature["records"] == 7200,
            "phase_sequence_exact": signature["phase_sequence_sha256"] == source_signature["phase_sequence_sha256"],
            "teleport_starts_exact": signature["teleport_starts"] == source_signature["teleport_starts"],
            "queue_exact": abs(float(common["queue"]) - float(source["metrics"]["queue"])) <= 1e-8,
            "delay_exact": abs(float(common["delay"]) - float(source["metrics"]["delay"])) <= 1e-8,
            "travel_time_exact": abs(float(runtime["native"]["travel_time"]) - float(source["travel_time"])) <= 1e-6,
            "throughput_exact": int(runtime["native"]["throughput"]) == int(source["throughput"]),
            "zero_collisions": signature["collisions"] == 0,
            "registered_hashes_match": all(
                (ROOT / path).exists() and digest(ROOT / path) == expected
                for path, expected in hashes.items()
            ),
        }
        result = {
            "run_name": run_name,
            "method": spec["method"],
            "seed": spec["seed"],
            "status": "COMPLETED",
            "valid_replay": all(checks.values()),
            "checks": checks,
            "teleport_starts": signature["teleport_starts"],
            "warning_count": len(warnings),
            "warnings": warnings,
            "common": common,
            "native": runtime["native"],
            "seconds": time.time() - started,
        }
        save(directory / "decision.json", result)
        save(directory / "status.json", {"status": "COMPLETED", "valid_replay": result["valid_replay"], "end_time": time.time()})
        return result
    except Exception as error:
        result = {"run_name": run_name, "method": spec["method"], "seed": spec["seed"], "status": "FAILED", "error": repr(error)}
        save(directory / "decision.json", result)
        save(directory / "status.json", {"status": "FAILED", "error": repr(error), "end_time": time.time()})
        return result


def write_status(runs: list[dict[str, object]]) -> None:
    fields = ["run_name", "source_run_name", "method", "seed", "training_enabled", "status", "pid", "valid_replay", "log_path", "output_dir"]
    temporary = OUT / "run_status.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for spec in runs:
            status = json.loads((OUT / str(spec["run_name"]) / "status.json").read_text())
            writer.writerow({
                **{key: spec[key] for key in ("run_name", "source_run_name", "method", "seed", "training_enabled", "log_path", "output_dir")},
                "status": status.get("status"),
                "pid": status.get("pid", ""),
                "valid_replay": status.get("valid_replay", ""),
            })
    temporary.replace(OUT / "run_status.csv")


def finalize(results: list[dict[str, object]]) -> dict[str, object]:
    warnings = [warning for result in results for warning in result.get("warnings", [])]
    warning_fields = ["run_name", "method", "seed", "vehicle_id", "reason_text", "raw_warning"]
    with (OUT / "teleport_warnings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=warning_fields)
        writer.writeheader()
        writer.writerows(warnings)
    decision = {
        "status": "COMPLETED" if all(result.get("status") == "COMPLETED" for result in results) else "FAILED",
        "runs": len(results),
        "valid_replays": sum(bool(result.get("valid_replay")) for result in results),
        "failed": sum(result.get("status") == "FAILED" for result in results),
        "teleport_starts": sum(int(result.get("teleport_starts", 0)) for result in results),
        "parsed_warning_count": len(warnings),
        "strongest_baseline_confirmed": False,
        "ranking_changed": False,
        "next": "analyze_explicit_teleport_causes",
        "results": sorted(results, key=lambda item: str(item["run_name"])),
    }
    save(OUT / "decision.json", decision)
    return decision


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--max-parallel", type=int, default=3)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.child:
        child(args.child)
        return
    if not args.all or args.max_parallel not in (1, 2, 3):
        raise ValueError("Use --all and max parallel 1-3")
    registration = prepare()
    runs = registration["runs"]
    results: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
        futures = {pool.submit(execute, spec, registration["hashes"]): spec for spec in runs}
        for future in as_completed(futures):
            results.append(future.result())
            write_status(runs)
    decision = finalize(results)
    write_status(runs)
    print(json.dumps({key: decision[key] for key in ("status", "runs", "valid_replays", "failed", "teleport_starts", "parsed_warning_count")}, indent=2))


if __name__ == "__main__":
    main()
