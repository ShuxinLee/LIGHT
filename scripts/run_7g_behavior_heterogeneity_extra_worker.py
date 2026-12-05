from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


ERROR_PATTERNS = {
    "traceback": re.compile(r"Traceback", re.IGNORECASE),
    "killed": re.compile(r"\bKilled\b", re.IGNORECASE),
    "type_error": re.compile(r"TypeError", re.IGNORECASE),
    "cuda_oom": re.compile(r"CUDA error|CUDA.*out of memory|out of memory|OOM", re.IGNORECASE),
    "phase_error": re.compile(r"phase index|phase.*out of range", re.IGNORECASE),
    "observation_shape": re.compile(r"observation.*shape|shape.*observation", re.IGNORECASE),
    "action_space": re.compile(r"action space|invalid action", re.IGNORECASE),
    "reward_shape": re.compile(r"reward.*shape|shape.*reward", re.IGNORECASE),
    "behavior_data_error": re.compile(r"behavior_data.*error|BehaviorProvider.*error|BehaviorLoader.*error", re.IGNORECASE),
}
EPISODE_RE = re.compile(r"episode:(?P<episode>\d+)/(?P<total>\d+)", re.IGNORECASE)


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".extra.tmp")
    fields = list(rows[0].keys())
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def scan_log(path: Path) -> str:
    if not path.exists():
        return "missing_log"
    text = path.read_text(encoding="utf-8", errors="ignore")
    hits = [name for name, pattern in ERROR_PATTERNS.items() if pattern.search(text)]
    return ";".join(hits)


def latest_episode(path: Path) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="ignore")
    matches = list(EPISODE_RE.finditer(text))
    return matches[-1].group("episode") if matches else ""


def claim_one(status_path: Path, preferred_prefix: str | None = None) -> dict[str, Any] | None:
    rows = load_csv(status_path)
    chosen_index: int | None = None
    for index, row in enumerate(rows):
        if row.get("status") not in {"PENDING", "PENDING_RETRY", ""}:
            continue
        if preferred_prefix and row.get("prefix") != preferred_prefix:
            continue
        chosen_index = index
        break
    if chosen_index is None:
        return None
    row = rows[chosen_index]
    row.update({"status": "RUNNING", "start_time": now_text(), "end_time": "", "error_summary": "extra_worker_claimed"})
    rows[chosen_index] = row
    write_csv(status_path, rows)
    return dict(row)


def update_row(status_path: Path, prefix: str, updates: dict[str, Any]) -> None:
    rows = load_csv(status_path)
    for row in rows:
        if row.get("prefix") == prefix:
            row.update(updates)
            break
    write_csv(status_path, rows)


def run_one(row: dict[str, Any], root: Path, python_bin: str, status_path: Path) -> dict[str, Any]:
    prefix = row["prefix"]
    log_path = root / row["log_path"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        python_bin,
        "run.py",
        "-t",
        "tsc",
        "-a",
        row["config_name"],
        "-w",
        "sumo",
        "-n",
        row["network"],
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
    with log_path.open("a", encoding="utf-8", errors="ignore") as log:
        log.write("\n\n[7GDExtraWorker] ===== new attempt =====\n")
        log.write(f"[7GDExtraWorker] command={' '.join(cmd)}\n")
        log.write(f"[7GDExtraWorker] config={root / row['config']}\n")
        log.write(f"[7GDExtraWorker] behavior_state_file={root / row['behavior_state_file']}\n")
        log.write(f"[7GDExtraWorker] route_file={root / row['route_file']}\n")
        log.write(f"[7GDExtraWorker] vtype_file={root / row['vtype_file']}\n")
        log.write("[7GDExtraWorker] only_signal_control=True disable_route_guidance=True disable_reroute=True disable_dynamic_assignment=True\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, text=True)
        update_row(status_path, prefix, {"pid": str(proc.pid), "error_summary": "extra_worker_running"})
        exit_code = proc.wait()
    runtime = time.time() - start
    error_summary = scan_log(log_path)
    status = "COMPLETED" if exit_code == 0 and not error_summary else "FAILED"
    result = {
        "status": status,
        "end_time": now_text(),
        "runtime_seconds": f"{runtime:.3f}",
        "exit_code": str(exit_code),
        "last_episode": latest_episode(log_path),
        "error_summary": error_summary,
    }
    update_row(status_path, prefix, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one extra 7G-D job to raise effective parallelism by one.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--status_file", required=True)
    parser.add_argument("--python", default=os.environ.get("PYTHON_BIN", sys.executable))
    parser.add_argument("--preferred_prefix", default="")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    status_path = root / args.status_file
    row = claim_one(status_path, args.preferred_prefix or None)
    if row is None:
        print("No PENDING/PENDING_RETRY run available.")
        return
    print(f"Claimed {row['prefix']}")
    result = run_one(row, root, args.python, status_path)
    print(f"{row['prefix']}: {result['status']} {result.get('error_summary', '')}")


if __name__ == "__main__":
    main()
