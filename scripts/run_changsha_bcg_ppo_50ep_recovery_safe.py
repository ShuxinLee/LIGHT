#!/usr/bin/env python3
"""Safe recovery runner for Stage 7C BCG-PPO 50ep screening.

This runner only claims PENDING/PENDING_RETRY rows from the BCG-PPO 50ep
status file. It is intentionally limited to execution bookkeeping and does not
modify algorithm, action, reward, or routing logic.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List


CONFIGS = [
    "exp_bcg_01_ppo_base",
    "exp_bcg_02_ppo_concat_bs",
    "exp_bcg_03_ppo_gate",
    "exp_bcg_04_ppo_gate_confidence",
    "exp_bcg_05_ppo_graph_no_confidence",
    "exp_bcg_06_bcg_ppo_full",
    "exp_bcg_07_bcg_ppo_random_behavior",
    "exp_bcg_08_bcg_ppo_time_shift_behavior",
    "exp_bcg_09_bcg_ppo_space_shuffle_behavior",
]
SEEDS = ["42", "43", "44"]
STATUS_FILE = Path("outputs/behavior_signal_summary/bcg_ppo_50ep/bcg_ppo_50ep_run_status.csv")
LOCK_FILE = Path("outputs/behavior_signal_summary/bcg_ppo_50ep/bcg_ppo_50ep_run_status.lock")
LOG_DIR = Path("outputs/behavior_signal_bcg_ppo_50ep/changsha/logs")
OUT_DIR = Path("outputs/behavior_signal_bcg_ppo_50ep/changsha")
FIELDNAMES = [
    "config",
    "seed",
    "prefix",
    "status",
    "start_time",
    "end_time",
    "runtime_seconds",
    "pid",
    "exit_code",
    "log_path",
    "error_summary",
    "run_name",
    "output_dir",
    "recovery_note",
]


@contextmanager
def status_lock() -> Iterable[None]:
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_FILE.open("w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_rows() -> List[Dict[str, str]]:
    if not STATUS_FILE.exists():
        raise FileNotFoundError(f"missing status file: {STATUS_FILE}")
    with STATUS_FILE.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in FIELDNAMES:
            row.setdefault(key, "")
        if not row.get("run_name"):
            row["run_name"] = row.get("prefix", "")
        if not row.get("output_dir") and row.get("prefix"):
            row["output_dir"] = str(OUT_DIR / row["prefix"])
    return rows


def write_rows(rows: List[Dict[str, str]]) -> None:
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with STATUS_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def ensure_expected_rows(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    existing = {row.get("prefix") for row in rows}
    changed = False
    for config in CONFIGS:
        for seed in SEEDS:
            prefix = f"{config}_seed{seed}"
            if prefix in existing:
                continue
            rows.append(
                {
                    "config": config,
                    "seed": seed,
                    "prefix": prefix,
                    "status": "PENDING_RETRY",
                    "start_time": "",
                    "end_time": "",
                    "runtime_seconds": "",
                    "pid": "",
                    "exit_code": "",
                    "log_path": str(LOG_DIR / f"{prefix}.log"),
                    "error_summary": "restored missing status row by safe recovery runner",
                    "run_name": prefix,
                    "output_dir": str(OUT_DIR / prefix),
                    "recovery_note": "safe_runner_restored_missing_row",
                }
            )
            changed = True
    if changed:
        rows.sort(key=lambda r: (CONFIGS.index(r["config"]) if r.get("config") in CONFIGS else 999, int(r.get("seed") or 0)))
    return rows


def live_prefixes() -> set[str]:
    try:
        proc = subprocess.run(["ps", "-eo", "args"], check=False, text=True, capture_output=True)
    except OSError:
        return set()
    live: set[str] = set()
    for line in proc.stdout.splitlines():
        if "run.py" not in line or "--prefix" not in line:
            continue
        parts = line.split()
        for idx, part in enumerate(parts[:-1]):
            if part == "--prefix":
                live.add(parts[idx + 1])
    return live


def choose_log_path(prefix: str) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    base = LOG_DIR / f"{prefix}.log"
    if base.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return LOG_DIR / f"{prefix}_recovery_safe_{stamp}.log"
    return base


def prepare_env() -> Dict[str, str]:
    env = os.environ.copy()
    if not env.get("SUMO_HOME") and Path("/usr/share/sumo").exists():
        env["SUMO_HOME"] = "/usr/share/sumo"
    if env.get("SUMO_HOME"):
        env["PATH"] = f"{env['SUMO_HOME']}/bin:{env.get('PATH', '')}"
        env["PYTHONPATH"] = f"{env.get('PYTHONPATH', '')}:{env['SUMO_HOME']}/tools"
    return env


def claim_next(live: set[str]) -> Dict[str, str] | None:
    with status_lock():
        rows = ensure_expected_rows(read_rows())
        for row in rows:
            if row.get("status") not in {"PENDING", "PENDING_RETRY"}:
                continue
            config = row.get("config", "")
            prefix = row.get("prefix", "")
            if config not in CONFIGS:
                row["status"] = "CONFIG_NAME_INVALID"
                row["error_summary"] = f"config not in BCG whitelist: {config}"
                row["recovery_note"] = "safe_runner_config_name_invalid"
                write_rows(rows)
                continue
            config_path = Path("configs/tsc") / f"{config}.yml"
            if not config_path.exists():
                row["status"] = "CONFIG_MISSING"
                row["error_summary"] = f"missing config path: {config_path}"
                row["recovery_note"] = "safe_runner_config_missing"
                write_rows(rows)
                continue
            if prefix in live:
                continue
            log_path = choose_log_path(prefix)
            row["status"] = "RUNNING"
            row["start_time"] = now()
            row["end_time"] = ""
            row["runtime_seconds"] = ""
            row["pid"] = ""
            row["exit_code"] = ""
            row["log_path"] = str(log_path)
            row["run_name"] = prefix
            row["output_dir"] = str(OUT_DIR / prefix)
            row["error_summary"] = ""
            row["recovery_note"] = "safe_recovery_runner_claimed"
            write_rows(rows)
            return dict(row)
        write_rows(rows)
    return None


def update_finished(prefix: str, pid: int, started: float, exit_code: int, log_path: Path) -> None:
    elapsed = int(time.time() - started)
    err = ""
    status = "COMPLETED"
    if exit_code != 0:
        status = "FAILED"
        try:
            lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-20:]
            err = " ".join(lines).replace(",", ";")
        except OSError:
            err = f"exit_code={exit_code}; log unavailable"
    with status_lock():
        rows = read_rows()
        for row in rows:
            if row.get("prefix") == prefix:
                row["status"] = status
                row["end_time"] = now()
                row["runtime_seconds"] = str(elapsed)
                row["pid"] = str(pid)
                row["exit_code"] = str(exit_code)
                row["log_path"] = str(log_path)
                row["error_summary"] = err
                row["recovery_note"] = "safe_recovery_runner_finished"
                break
        write_rows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_parallel", type=int, default=3)
    args = parser.parse_args()
    max_parallel = max(1, min(args.max_parallel, 5))
    python_bin = os.environ.get("PYTHON_BIN", sys.executable)
    env = prepare_env()
    running: Dict[subprocess.Popen[bytes], tuple[str, float, Path]] = {}
    print(f"[BCG-50EP-SAFE] start max_parallel={max_parallel} python={python_bin}", flush=True)
    while True:
        finished = [proc for proc in running if proc.poll() is not None]
        for proc in finished:
            prefix, started, log_path = running.pop(proc)
            update_finished(prefix, proc.pid, started, int(proc.returncode or 0), log_path)
            print(f"[BCG-50EP-SAFE] finished {prefix} exit={proc.returncode}", flush=True)

        while len(running) < max_parallel:
            row = claim_next(live_prefixes())
            if row is None:
                break
            config = row["config"]
            seed = row["seed"]
            prefix = row["prefix"]
            log_path = Path(row["log_path"])
            cmd = [
                python_bin,
                "run.py",
                "-t",
                "tsc",
                "-a",
                config,
                "-w",
                "sumo",
                "-n",
                "changsha4x4",
                "--interface",
                "libsumo",
                "--thread_num",
                "1",
                "--prefix",
                prefix,
                "--debug",
                "False",
                "--seed",
                str(seed),
            ]
            log_file = log_path.open("wb")
            proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
            log_file.close()
            running[proc] = (prefix, time.time(), log_path)
            with status_lock():
                rows = read_rows()
                for status_row in rows:
                    if status_row.get("prefix") == prefix:
                        status_row["pid"] = str(proc.pid)
                        break
                write_rows(rows)
            print(f"[BCG-50EP-SAFE] launched {prefix} pid={proc.pid} log={log_path}", flush=True)

        if not running:
            with status_lock():
                rows = read_rows()
            if not any(row.get("status") in {"PENDING", "PENDING_RETRY"} for row in rows):
                print("[BCG-50EP-SAFE] no pending work remains", flush=True)
                return 0
        time.sleep(5)


if __name__ == "__main__":
    raise SystemExit(main())
