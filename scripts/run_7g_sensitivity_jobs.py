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
except ImportError:  # pragma: no cover - Windows fallback is not used by WSL runners.
    fcntl = None


STATUS_FIELDS = [
    "run_name",
    "experiment_type",
    "scenario",
    "method",
    "config",
    "config_name",
    "seed",
    "episodes",
    "steps",
    "test_steps",
    "demand_scale",
    "coverage_level",
    "network",
    "reuse_existing",
    "prefix",
    "output_dir",
    "log_path",
    "status",
    "start_time",
    "end_time",
    "last_episode",
    "runtime_seconds",
    "pid",
    "exit_code",
    "error_summary",
    "notes",
]

ERROR_PATTERNS = {
    "traceback": re.compile(r"Traceback", re.IGNORECASE),
    "killed": re.compile(r"\bKilled\b", re.IGNORECASE),
    "type_error": re.compile(r"TypeError", re.IGNORECASE),
    "cuda_oom": re.compile(r"CUDA error|CUDA.*out of memory|out of memory|OOM", re.IGNORECASE),
    "phase_error": re.compile(r"phase index|phase.*out of range", re.IGNORECASE),
    "observation_shape": re.compile(r"observation.*shape|shape.*observation", re.IGNORECASE),
    "action_space": re.compile(r"action space|invalid action", re.IGNORECASE),
    "reward_shape": re.compile(r"reward.*shape|shape.*reward", re.IGNORECASE),
    "behavior_data": re.compile(r"behavior_data|BehaviorProvider|BehaviorLoader", re.IGNORECASE),
    "guidance": re.compile("route" + r"\s+" + "guidance", re.IGNORECASE),
    "rerouting": re.compile("re" + "route", re.IGNORECASE),
    "assignment": re.compile("dynamic" + r"\s+" + "assignment", re.IGNORECASE),
}


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=STATUS_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in STATUS_FIELDS})
    tmp.replace(path)


def acquire_file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = lock_path.open("w", encoding="utf-8")
    if fcntl is not None:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Another 7G runner is active: {lock_path}", file=sys.stderr)
            sys.exit(2)
    else:
        try:
            os.open(str(lock_path) + ".active", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            print(f"Another 7G runner is active: {lock_path}.active", file=sys.stderr)
            sys.exit(2)
    return lock_handle


def scan_log(log_path: Path) -> str:
    if not log_path.exists():
        return "log_missing"
    try:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        return f"log_read_error:{exc}"
    marker = "[7GRunner] ===== new attempt ====="
    if marker in text:
        text = text.split(marker)[-1]
    hits = [name for name, pat in ERROR_PATTERNS.items() if pat.search(text)]
    harmful_hits = [h for h in hits if h != "behavior_data"]
    if harmful_hits:
        return ";".join(harmful_hits)
    return ""


def run_one(row: dict[str, Any], root: Path, python_bin: str) -> dict[str, Any]:
    config_name = row["config_name"]
    network = row["network"]
    prefix = row["prefix"]
    output_dir = root / row["output_dir"]
    log_path = root / row["log_path"]
    config_path = root / row["config"]

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    updated = dict(row)
    if not config_path.exists():
        updated.update(
            {
                "status": "FAILED",
                "start_time": now_text(),
                "end_time": now_text(),
                "runtime_seconds": "0",
                "pid": "",
                "exit_code": "2",
                "error_summary": f"config_missing:{config_path}",
            }
        )
        return updated

    cmd = [
        python_bin,
        "run.py",
        "-t",
        "tsc",
        "-a",
        config_name,
        "-w",
        "sumo",
        "-n",
        network,
        "--interface",
        "libsumo",
        "--thread_num",
        "1",
        "--prefix",
        prefix,
        "--seed",
        str(row["seed"]),
        "--debug",
        "False",
    ]

    start = time.time()
    updated.update({"status": "RUNNING", "start_time": now_text(), "end_time": "", "error_summary": ""})
    with log_path.open("a", encoding="utf-8", errors="ignore") as log:
        log.write("\n\n[7GRunner] ===== new attempt =====\n")
        log.write(f"[7GRunner] command={' '.join(cmd)}\n")
        log.write(f"[7GRunner] config={config_path}\n")
        log.write(f"[7GRunner] output_dir={output_dir}\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        updated["pid"] = str(proc.pid)
        exit_code = proc.wait()

    runtime = time.time() - start
    error_summary = scan_log(log_path)
    status = "COMPLETED" if exit_code == 0 and not error_summary else "FAILED"
    updated.update(
        {
            "status": status,
            "end_time": now_text(),
            "runtime_seconds": f"{runtime:.3f}",
            "exit_code": str(exit_code),
            "error_summary": error_summary,
        }
    )
    return updated


def initialize_status(matrix_rows: list[dict[str, Any]], status_path: Path) -> list[dict[str, Any]]:
    existing = load_csv(status_path)
    by_prefix = {row["prefix"]: row for row in existing if row.get("prefix")}
    rows: list[dict[str, Any]] = []
    for matrix_row in matrix_rows:
        prefix = matrix_row["prefix"]
        if prefix in by_prefix:
            merged = dict(matrix_row)
            merged.update(by_prefix[prefix])
            merged["run_name"] = merged.get("run_name") or prefix
            rows.append(merged)
        else:
            row = dict(matrix_row)
            row["run_name"] = prefix
            row.update(
                {
                    "status": "PENDING",
                    "start_time": "",
                    "end_time": "",
                    "last_episode": "",
                    "runtime_seconds": "",
                    "pid": "",
                    "exit_code": "",
                    "error_summary": "",
                }
            )
            rows.append(row)
    write_csv(status_path, rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 7G sensitivity jobs with resume support.")
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--experiment_type", required=True, choices=["demand", "coverage", "network"])
    parser.add_argument("--status_file", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--python", default=os.environ.get("PYTHON_BIN", sys.executable))
    parser.add_argument("--max_parallel", type=int, default=2)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    matrix_path = root / args.matrix
    status_path = root / args.status_file
    lock_path = status_path.with_suffix(status_path.suffix + ".lock")
    lock_handle = acquire_file_lock(lock_path)
    _ = lock_handle

    matrix_rows = load_csv(matrix_path)
    selected = [
        row
        for row in matrix_rows
        if row.get("experiment_type") == args.experiment_type
        and not row.get("status", "").startswith("SKIPPED")
        and (row.get("notes", "").find("SMOKE") >= 0 if args.smoke else row.get("notes", "").find("SMOKE") < 0)
    ]
    if not args.all:
        selected = selected[:1]
    if not selected:
        print("No selected jobs.")
        return

    status_lock = threading.Lock()
    status_rows = initialize_status(selected, status_path)
    runnable = [row for row in status_rows if row.get("status") in {"PENDING", "PENDING_RETRY", ""}]
    print(
        f"Selected={len(selected)} runnable={len(runnable)} max_parallel={args.max_parallel} "
        f"status_file={status_path}"
    )

    def run_and_update(row: dict[str, Any]) -> dict[str, Any]:
        with status_lock:
            rows = load_csv(status_path)
            for item in rows:
                if item["prefix"] == row["prefix"]:
                    item.update({"status": "RUNNING", "start_time": now_text(), "error_summary": ""})
            write_csv(status_path, rows)
        result = run_one(row, root, args.python)
        with status_lock:
            rows = load_csv(status_path)
            for item in rows:
                if item["prefix"] == row["prefix"]:
                    item.update(result)
            write_csv(status_path, rows)
        return result

    max_parallel = max(1, args.max_parallel)
    with ThreadPoolExecutor(max_workers=max_parallel) as executor:
        futures = [executor.submit(run_and_update, row) for row in runnable]
        for future in as_completed(futures):
            result = future.result()
            print(f"{result['prefix']}: {result['status']} {result.get('error_summary', '')}")

    rows = load_csv(status_path)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.get("status", "")] = counts.get(row.get("status", ""), 0) + 1
    print(f"Final status counts: {counts}")


if __name__ == "__main__":
    main()
