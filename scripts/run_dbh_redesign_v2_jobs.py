from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - the formal runner is executed in WSL.
    fcntl = None


METHODS = [
    ("ppo_lc", "PPO-LC", "redesign_01_ppo_lc"),
    ("ppo_ats", "PPO-ATS", "redesign_02_ppo_ats_v2"),
    ("dbh_film", "DBH-FiLM-PPO", "redesign_03_dbh_film_ppo_v2"),
    ("dbh_experts", "DBH-Experts-PPO", "redesign_04_dbh_experts_ppo_v2"),
]

STATUS_FIELDS = [
    "run_name",
    "mode",
    "method",
    "config",
    "seed",
    "episodes",
    "steps",
    "test_steps",
    "status",
    "pid",
    "start_time",
    "end_time",
    "runtime_seconds",
    "exit_code",
    "last_episode",
    "output_dir",
    "log_path",
    "prefix",
    "error_summary",
    "notes",
]

EPISODE_RE = re.compile(r"episode:(?P<episode>\d+)/(?P<total>\d+)", re.IGNORECASE)
ERROR_PATTERNS = {
    "traceback": re.compile(r"Traceback", re.IGNORECASE),
    "killed": re.compile(r"\bKilled\b", re.IGNORECASE),
    "type_error": re.compile(r"TypeError", re.IGNORECASE),
    "cuda_oom": re.compile(r"CUDA error|CUDA.*out of memory|out of memory|\bOOM\b", re.IGNORECASE),
    "phase_error": re.compile(r"phase index|phase.*out of range", re.IGNORECASE),
    "observation_shape": re.compile(r"observation.*shape|shape.*observation", re.IGNORECASE),
    "action_space": re.compile(r"action space|invalid action", re.IGNORECASE),
    "reward_shape": re.compile(r"reward.*shape|shape.*reward", re.IGNORECASE),
    "behavior_data": re.compile(r"behavior_data.*(?:error|failed)|BehaviorProvider.*(?:error|failed)", re.IGNORECASE),
    "route_control": re.compile(
        r"(?<!disable_)(?:route_guidance|reroute|dynamic_assignment)\s*[=:]\s*(?:true|1)",
        re.IGNORECASE,
    ),
}


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=STATUS_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in STATUS_FIELDS})
    temporary.replace(path)


def tail_text(path: Path, max_chars: int = 600_000) -> str:
    if not path.exists():
        return ""
    data = path.read_bytes()
    return data[-max_chars:].decode("utf-8", errors="ignore")


def latest_episode(path: Path) -> str:
    matches = list(EPISODE_RE.finditer(tail_text(path)))
    return matches[-1].group("episode") if matches else ""


def scan_errors(path: Path) -> str:
    text = tail_text(path)
    markers = (
        "[DBHRedesignRunner] ===== new attempt =====",
        "[DBHH5Runner] ===== new attempt =====",
    )
    last_marker = max((text.rfind(marker) for marker in markers), default=-1)
    if last_marker >= 0:
        text = text[last_marker:]
    return ";".join(name for name, pattern in ERROR_PATTERNS.items() if pattern.search(text))


def pid_alive(pid_text: str) -> bool:
    try:
        os.kill(int(pid_text), 0)
    except (ValueError, TypeError, ProcessLookupError, PermissionError):
        return False
    return True


def acquire_controller_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", encoding="utf-8")
    if fcntl is None:
        raise RuntimeError("This runner requires WSL/Linux fcntl locking.")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"A controller already owns {path}") from exc
    handle.write(f"pid={os.getpid()}\nstarted={now_text()}\n")
    handle.flush()
    return handle


def build_jobs(root: Path, mode: str) -> tuple[list[dict[str, Any]], Path]:
    smoke = mode == "smoke"
    seeds = [51] if smoke else [51, 52, 53]
    episodes = 1 if smoke else 50
    steps = 300 if smoke else 3600
    test_steps = steps
    summary_dir = root / "outputs" / "behavior_signal_summary" / (
        "dbh_redesign_v2_smoke" if smoke else "dbh_redesign_v2_screening_50ep"
    )
    jobs: list[dict[str, Any]] = []
    for short_name, method, stem in METHODS:
        config = f"{'smoke_' if smoke else 'exp_'}{stem}"
        config_path = root / "configs" / "tsc" / f"{config}.yml"
        if not config_path.exists():
            raise FileNotFoundError(config_path)
        for seed in seeds:
            prefix = f"dbh_redesign_v2_{mode}_{short_name}_seed{seed}"
            jobs.append(
                {
                    "run_name": prefix,
                    "mode": mode,
                    "method": method,
                    "config": config,
                    "seed": str(seed),
                    "episodes": str(episodes),
                    "steps": str(steps),
                    "test_steps": str(test_steps),
                    "status": "PENDING",
                    "pid": "",
                    "start_time": "",
                    "end_time": "",
                    "runtime_seconds": "",
                    "exit_code": "",
                    "last_episode": "",
                    "output_dir": str(
                        Path("data") / "output_data" / "tsc" / config / "changsha4x4" / prefix
                    ),
                    "log_path": str(Path("outputs") / "behavior_signal_summary" / summary_dir.name / "logs" / f"{prefix}.log"),
                    "prefix": prefix,
                    "error_summary": "",
                    "notes": "fixed_route;only_signal_control;reward_scheme_a;cuda",
                }
            )
    for field in ("run_name", "prefix", "output_dir", "log_path"):
        values = [str(job[field]) for job in jobs]
        if len(values) != len(set(values)):
            raise ValueError(f"duplicate {field} in job matrix")
    return jobs, summary_dir


def initialize_status(path: Path, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    existing = {row["run_name"]: row for row in load_rows(path)}
    initialized: list[dict[str, Any]] = []
    for job in jobs:
        previous = existing.get(str(job["run_name"]))
        if previous:
            merged = dict(job)
            merged.update(previous)
            if merged.get("status") == "RUNNING" and not pid_alive(merged.get("pid", "")):
                merged.update(
                    {
                        "status": "PENDING_RETRY",
                        "pid": "",
                        "notes": str(merged.get("notes", "")) + ";stale_running_recovered",
                    }
                )
            initialized.append(merged)
        else:
            initialized.append(dict(job))
    write_rows(path, initialized)
    return initialized


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DBH-DRL v2 smoke or 50-episode screening jobs.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--mode", choices=("smoke", "screen"), required=True)
    parser.add_argument("--max_parallel", type=int, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--python", default=os.environ.get("PYTHON_BIN", sys.executable))
    args = parser.parse_args()

    root = Path(args.root).resolve()
    jobs, summary_dir = build_jobs(root, args.mode)
    status_path = summary_dir / "run_status.csv"
    controller_lock = acquire_controller_lock(summary_dir / "controller.lock")
    _ = controller_lock
    rows = initialize_status(status_path, jobs)
    runnable = [row for row in rows if row.get("status") in {"PENDING", "PENDING_RETRY", ""}]
    if not args.all:
        runnable = runnable[:1]
    max_parallel = args.max_parallel or (1 if args.mode == "smoke" else 2)
    max_parallel = max(1, int(max_parallel))
    print(
        f"mode={args.mode} total={len(rows)} runnable={len(runnable)} "
        f"max_parallel={max_parallel} status={status_path}",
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
            "changsha4x4",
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
            log.write("\n[DBHRedesignRunner] ===== new attempt =====\n")
            log.write(f"[DBHRedesignRunner] command={' '.join(command)}\n")
            log.write(
                "[DBHRedesignRunner] fixed_route=True only_signal_control=True "
                "disable_route_guidance=True disable_reroute=True "
                "disable_dynamic_assignment=True reward=scheme_a action=signal_phase\n"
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
        }
        update(run_name, result)
        return {**row, **result}

    with ThreadPoolExecutor(max_workers=max_parallel) as executor:
        futures = [executor.submit(run_one, row) for row in runnable]
        for future in as_completed(futures):
            result = future.result()
            print(
                f"{result['run_name']}: {result['status']} "
                f"episode={result.get('last_episode', '')} {result.get('error_summary', '')}",
                flush=True,
            )

    counts: dict[str, int] = {}
    for row in load_rows(status_path):
        status = row.get("status", "")
        counts[status] = counts.get(status, 0) + 1
    print(f"Final status counts: {counts}", flush=True)


if __name__ == "__main__":
    main()
