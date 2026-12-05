"""Pre-run checks for Stage 7E Behavior-Gated PPO/IPPO 200ep.

This script does not launch training. It validates that Stage 7D supports the
7E decision, that only the six allowed BG-PPO configs are present in the run
plan, and that no stale controller/process is visible before starting smoke or
formal runs.
"""

from __future__ import annotations

import csv
import os
import subprocess
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary" / "bg_ppo_200ep"
REPORT = SUMMARY_DIR / "pre_run_check.md"
RANKING = ROOT / "outputs" / "behavior_signal_summary" / "bcg_ppo_50ep" / "main_metric_ranking.csv"
STATUS_FILE = SUMMARY_DIR / "bg_ppo_200ep_run_status.csv"

CONFIGS = [
    "exp_bg_01_ppo_base_200ep",
    "exp_bg_02_ppo_concat_bs_200ep",
    "exp_bg_03_ppo_gate_200ep",
    "exp_bg_04_ppo_gate_random_bs_200ep",
    "exp_bg_05_ppo_gate_time_shift_bs_200ep",
    "exp_bg_06_ppo_gate_space_shuffle_bs_200ep",
]
SMOKE_CONFIGS = [
    "smoke_bg_01_ppo_base_200ep",
    "smoke_bg_02_ppo_concat_bs_200ep",
    "smoke_bg_03_ppo_gate_200ep",
    "smoke_bg_04_ppo_gate_random_bs_200ep",
    "smoke_bg_05_ppo_gate_time_shift_bs_200ep",
    "smoke_bg_06_ppo_gate_space_shuffle_bs_200ep",
]
FORBIDDEN = [
    "exp_bcg_06_bcg_ppo_full",
    "exp_bcg_05_ppo_graph_no_confidence",
    "exp_bcg_04_ppo_gate_confidence",
    "colight",
    "bha_ddqn",
    "presslight",
    "dqn",
]


def run_cmd(args: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, timeout=10)
        return proc.returncode, (proc.stdout + proc.stderr).strip()
    except Exception as exc:  # pragma: no cover - defensive process probe
        return 99, repr(exc)


def visible_bg_processes(allow_controller: bool) -> str:
    code, text = run_cmd(["ps", "-eo", "pid=,args="])
    if code != 0:
        return text
    current = str(os.getpid())
    matches: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(maxsplit=1)
        pid = parts[0]
        args = parts[1] if len(parts) > 1 else ""
        if pid == current:
            continue
        is_bg_run = "run.py" in args and "exp_bg_" in args
        is_bg_controller = "run_changsha_bg_ppo_200ep.sh" in args
        is_checker = "check_changsha_bg_ppo_200ep_pre_run.py" in args
        if is_checker:
            continue
        if is_bg_run or (is_bg_controller and not allow_controller):
            matches.append(stripped)
    return "\n".join(matches)


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def add_check(rows: list[dict[str, str]], name: str, ok: bool, detail: str) -> None:
    rows.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})


def file_exists(path: Path) -> bool:
    return path.exists() and path.is_file()


def unique(items: Iterable[str]) -> bool:
    values = list(items)
    return len(values) == len(set(values))


def main() -> int:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, str]] = []

    if file_exists(RANKING):
        rows = csv_rows(RANKING)
        top = rows[0].get("method", "") if rows else ""
        full_rank = next((row.get("main_metric_rank", "") for row in rows if row.get("method") == "BCG-PPO Full"), "")
        add_check(checks, "7d_ranking_top_is_ppo_gate", top == "PPO+Gate", f"top={top}")
        add_check(checks, "bcg_full_not_promoted", full_rank not in {"1", "2"}, f"BCG-PPO Full rank={full_rank}")
    else:
        add_check(checks, "7d_ranking_exists", False, f"missing {RANKING}")

    for cfg in CONFIGS:
        add_check(checks, f"config_exists:{cfg}", file_exists(ROOT / "configs" / "tsc" / f"{cfg}.yml"), cfg)
    for cfg in SMOKE_CONFIGS:
        add_check(checks, f"smoke_config_exists:{cfg}", file_exists(ROOT / "configs" / "tsc" / f"{cfg}.yml"), cfg)

    all_names = CONFIGS + SMOKE_CONFIGS
    add_check(checks, "run_name_templates_unique", unique(all_names), ",".join(all_names))
    forbidden_hit = [name for name in all_names for bad in FORBIDDEN if bad in name.lower()]
    add_check(checks, "forbidden_algorithms_absent", not forbidden_hit, ",".join(forbidden_hit) or "none")

    for script in ["scripts/run_changsha_bg_ppo_200ep_smoke.sh", "scripts/run_changsha_bg_ppo_200ep.sh"]:
        add_check(checks, f"script_exists:{script}", file_exists(ROOT / script), script)

    if STATUS_FILE.exists():
        status_rows = csv_rows(STATUS_FILE)
        configs = {row.get("config", "") for row in status_rows}
        prefixes = [row.get("prefix", "") for row in status_rows]
        logs = [row.get("log_path", "") for row in status_rows]
        add_check(checks, "status_rows_safe_or_empty", configs.issubset(set(CONFIGS)), f"rows={len(status_rows)} configs={sorted(configs)}")
        add_check(checks, "status_prefix_unique", unique(prefixes), f"prefixes={len(prefixes)}")
        add_check(checks, "status_log_path_unique", unique(logs), f"logs={len(logs)}")
    else:
        add_check(checks, "status_file_absent_or_safe", True, "status will be initialized by runner")

    allow_controller = os.environ.get("BG_PPO_ALLOW_CONTROLLER") == "1"
    if allow_controller:
        process_check_name = "no_old_run_py"
    else:
        process_check_name = "no_old_controller_or_run_py"
    visible = visible_bg_processes(allow_controller).strip()
    add_check(checks, process_check_name, visible == "", visible or "none")

    lines = [
        "# Stage 7E Pre-run Check",
        "",
        "| check | status | detail |",
        "| --- | --- | --- |",
    ]
    for row in checks:
        detail = row["detail"].replace("|", "/")
        lines.append(f"| {row['check']} | {row['status']} | {detail} |")
    failures = [row for row in checks if row["status"] == "FAIL"]
    lines.extend(["", f"Overall: {'FAIL' if failures else 'PASS'}"])
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {REPORT}")
    if failures:
        for row in failures:
            print(f"FAIL {row['check']}: {row['detail']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
