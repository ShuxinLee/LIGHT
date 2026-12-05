from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from .run_dbh_redesign_v2_jobs import (
        acquire_controller_lock,
        initialize_status,
        latest_episode,
        load_rows,
        now_text,
        scan_errors,
        write_rows,
    )
except ImportError:
    from run_dbh_redesign_v2_jobs import (
        acquire_controller_lock,
        initialize_status,
        latest_episode,
        load_rows,
        now_text,
        scan_errors,
        write_rows,
    )


NETWORK = "changsha4x4"
METHODS = [
    ("shared_ppo_lc", "Shared-PPO-LC", "redesign_h13_shared_ppo_lc"),
    (
        "shared_local_neighbor_ppo",
        "Shared-LocalNeighbor-PPO",
        "redesign_h13_shared_local_neighbor_ppo",
    ),
]


def build_jobs(root: Path, mode: str) -> tuple[list[dict[str, Any]], Path]:
    smoke = mode == "smoke"
    confirmation = mode == "confirm"
    seeds = [251] if smoke else ([261, 262, 263] if confirmation else [251, 252, 253])
    episodes = 1 if smoke else (200 if confirmation else 50)
    steps = 300 if smoke else 3600
    summary_dir = root / "outputs" / "behavior_signal_summary" / (
        "dbh_redesign_h13_smoke"
        if smoke
        else (
            "dbh_redesign_h13_confirmation_200ep"
            if confirmation
            else "dbh_redesign_h13_screening_50ep"
        )
    )
    jobs: list[dict[str, Any]] = []
    for short_name, method, stem in METHODS:
        config_prefix = "smoke_" if smoke else ("confirm_" if confirmation else "exp_")
        config = f"{config_prefix}{stem}"
        config_path = root / "configs" / "tsc" / f"{config}.yml"
        if not config_path.exists():
            raise FileNotFoundError(config_path)
        for seed in seeds:
            prefix = f"dbh_redesign_h13_{mode}_{short_name}_seed{seed}"
            jobs.append(
                {
                    "run_name": prefix,
                    "mode": mode,
                    "method": method,
                    "config": config,
                    "network": NETWORK,
                    "seed": str(seed),
                    "episodes": str(episodes),
                    "steps": str(steps),
                    "test_steps": str(steps),
                    "status": "PENDING",
                    "pid": "",
                    "start_time": "",
                    "end_time": "",
                    "runtime_seconds": "",
                    "exit_code": "",
                    "last_episode": "",
                    "output_dir": str(
                        Path("data")
                        / "output_data"
                        / "tsc"
                        / config
                        / NETWORK
                        / prefix
                    ),
                    "log_path": str(
                        summary_dir.relative_to(root) / "logs" / f"{prefix}.log"
                    ),
                    "prefix": prefix,
                    "error_summary": "",
                    "notes": (
                        "fixed_od;fixed_route_path;only_signal_control;"
                        "reward_scheme_a;cuda;h13_frozen;one_hop_physical_adjacency;"
                        "degree_normalized_neighbor_mean;actor_and_critic_context;"
                        "zero_initialized_context_columns;no_behavior_input"
                    ),
                }
            )
    for field in ("run_name", "prefix", "output_dir", "log_path"):
        values = [str(job[field]) for job in jobs]
        if len(values) != len(set(values)):
            raise ValueError(f"duplicate {field} in H13 job matrix")
    return jobs, summary_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run frozen H13 topology-local neighbor-context jobs."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--mode", choices=("smoke", "screen", "confirm"), required=True)
    parser.add_argument("--max_parallel", type=int, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry_failed", action="store_true")
    parser.add_argument("--authorize_smoke", action="store_true")
    parser.add_argument("--authorize_screening", action="store_true")
    parser.add_argument("--authorize_confirmation", action="store_true")
    parser.add_argument("--python", default=os.environ.get("PYTHON_BIN", sys.executable))
    args = parser.parse_args()

    if args.mode == "smoke" and not args.authorize_smoke:
        raise SystemExit("H13 smoke is not authorized; the static entry audit must pass first")
    if args.mode == "screen" and not args.authorize_screening:
        raise SystemExit("H13 screening is not authorized; the paired smoke gate must pass first")
    if args.mode == "confirm" and not args.authorize_confirmation:
        raise SystemExit("H13 confirmation is not authorized; screening must pass first")

    root = Path(args.root).resolve()
    jobs, summary_dir = build_jobs(root, args.mode)
    status_path = summary_dir / "run_status.csv"
    controller_lock = acquire_controller_lock(summary_dir / "controller.lock")
    _ = controller_lock
    rows = initialize_status(status_path, jobs)
    runnable_statuses = {"PENDING", "PENDING_RETRY", ""}
    if args.retry_failed:
        runnable_statuses.add("FAILED")
    runnable = [row for row in rows if row.get("status") in runnable_statuses]
    if not args.all:
        runnable = runnable[:1]
    max_parallel = max(1, int(args.max_parallel or (1 if args.mode == "smoke" else 2)))
    if args.mode == "smoke" and max_parallel != 1:
        raise SystemExit("H13 frozen smoke requires max_parallel=1")
    if args.mode in {"screen", "confirm"} and max_parallel > 2:
        raise SystemExit("H13 frozen protocol caps max_parallel at 2")
    print(
        f"mode={args.mode} total={len(rows)} runnable={len(runnable)} "
        f"max_parallel={max_parallel} network={NETWORK} status={status_path}",
        flush=True,
    )
    status_lock = threading.Lock()

    def update(run_name: str, values: dict[str, Any]) -> None:
        with status_lock:
            current = load_rows(status_path)
            for item in current:
                if item["run_name"] == run_name:
                    item.update(values)
                    break
            write_rows(status_path, current)

    def run_one(row: dict[str, Any]) -> dict[str, Any]:
        run_name = str(row["run_name"])
        log_path = root / str(row["log_path"])
        if args.retry_failed and row.get("status") == "FAILED" and log_path.exists():
            stamp = time.strftime("%Y%m%d_%H%M%S")
            log_path = log_path.with_name(
                f"{log_path.stem}.retry_{stamp}{log_path.suffix}"
            )
        output_dir = root / str(row["output_dir"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        command = [
            args.python,
            "run.py",
            "-t",
            "tsc",
            "-a",
            str(row["config"]),
            "-w",
            "sumo",
            "-n",
            NETWORK,
            "--interface",
            "libsumo",
            "--thread_num",
            "1",
            "--prefix",
            str(row["prefix"]),
            "--seed",
            str(row["seed"]),
            "--debug",
            "False",
        ]
        started = time.time()
        with log_path.open("a", encoding="utf-8", errors="ignore") as log:
            log.write("\n[DBHH13Runner] ===== new attempt =====\n")
            log.write(f"[DBHH13Runner] command={' '.join(command)}\n")
            log.write(
                "[DBHH13Runner] fixed_od=True fixed_route_path=True "
                "only_signal_control=True disable_route_guidance=True "
                "disable_reroute=True disable_dynamic_assignment=True "
                "behavior_input=False reward=scheme_a action=signal_phase "
                "neighbor_source=frozen_physical_one_hop "
                "neighbor_aggregation=synchronized_degree_normalized_one_hop_mean "
                "future_state=False route_input=False\n"
            )
            log.flush()
            process = subprocess.Popen(
                command,
                cwd=root,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )
            update(
                run_name,
                {
                    "status": "RUNNING",
                    "pid": str(process.pid),
                    "start_time": now_text(),
                    "end_time": "",
                    "error_summary": "",
                    "log_path": str(log_path.relative_to(root)),
                },
            )
            exit_code = process.wait()
        error_summary = scan_errors(log_path)
        result = {
            "status": "COMPLETED" if exit_code == 0 and not error_summary else "FAILED",
            "pid": "",
            "end_time": now_text(),
            "runtime_seconds": f"{time.time() - started:.3f}",
            "exit_code": str(exit_code),
            "last_episode": latest_episode(log_path),
            "error_summary": error_summary,
            "log_path": str(log_path.relative_to(root)),
        }
        update(run_name, result)
        return {**row, **result}

    with ThreadPoolExecutor(max_workers=max_parallel) as executor:
        futures = [executor.submit(run_one, row) for row in runnable]
        for future in as_completed(futures):
            result = future.result()
            print(
                f"{result['run_name']}: {result['status']} "
                f"episode={result.get('last_episode', '')} "
                f"{result.get('error_summary', '')}",
                flush=True,
            )

    counts: dict[str, int] = {}
    for row in load_rows(status_path):
        status = row.get("status", "")
        counts[status] = counts.get(status, 0) + 1
    print(f"Final status counts: {counts}", flush=True)


if __name__ == "__main__":
    main()
