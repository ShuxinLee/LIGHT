from __future__ import annotations

import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = ROOT / "outputs/behavior_signal_summary/7g_demand_sensitivity_200ep"
OUTPUT_ROOT = ROOT / "outputs/behavior_signal_7g_demand_sensitivity_200ep/changsha"
CONFIG_ROOT = ROOT / "configs/experiments_behavior_signal_changsha_7g_demand_sensitivity_200ep"
STATUS_PATH = SUMMARY_ROOT / "7g_demand_sensitivity_200ep_run_status.csv"
MATRIX_PATH = SUMMARY_ROOT / "7g_demand_sensitivity_200ep_matrix.csv"
REUSE_AUDIT = SUMMARY_ROOT / "7g_b_demand_1p0_reuse_audit.md"
PRE_RUN = SUMMARY_ROOT / "7g_b_200ep_pre_run_check.md"
FAILURE_AUDIT = SUMMARY_ROOT / "7g_b_200ep_failure_audit.md"

BG_STATUS = ROOT / "outputs/behavior_signal_summary/bg_ppo_200ep/bg_ppo_200ep_run_status.csv"
BG_BY_SEED = ROOT / "outputs/behavior_signal_summary/bg_ppo_200ep/summary_by_seed.csv"
BG_MEAN_STD = ROOT / "outputs/behavior_signal_summary/bg_ppo_200ep/summary_mean_std.csv"
BG_REPORT = ROOT / "outputs/behavior_signal_summary/bg_ppo_200ep/bg_ppo_200ep_summary_report.md"

BEHAVIOR_MAIN = "data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_main_subset.csv"
MAPPING_FILE = "data/behavior/changsha/intersection_grid_mapping.csv"
SIM_START = "2023-09-08 18:30:00"

METHODS = [
    {
        "method": "PPO",
        "slug": "ppo",
        "engineering": "PPO",
        "include": "configs/experiments_behavior_signal_changsha_bg_ppo_200ep/exp_bg_01_ppo_base_200ep.yml",
        "model": "ppo",
        "behavior_state": False,
        "gate": False,
        "reuse_name": "PPO",
    },
    {
        "method": "DBH-DRL(PPO)",
        "slug": "dbh_drl_ppo",
        "engineering": "PPO+Concat-BS",
        "include": "configs/experiments_behavior_signal_changsha_bg_ppo_200ep/exp_bg_02_ppo_concat_bs_200ep.yml",
        "model": "ppo",
        "behavior_state": True,
        "gate": False,
        "reuse_name": "PPO+Concat-BS",
    },
    {
        "method": "BG-PPO",
        "slug": "bg_ppo",
        "engineering": "PPO+Gate",
        "include": "configs/experiments_behavior_signal_changsha_bg_ppo_200ep/exp_bg_03_ppo_gate_200ep.yml",
        "model": "bcg_ppo",
        "behavior_state": True,
        "gate": True,
        "reuse_name": "PPO+Gate",
    },
]

DEMANDS = [
    ("demand_0.8", "08", 0.8, "changsha4x4_demand_08"),
    ("demand_1.2", "12", 1.2, "changsha4x4_demand_12"),
    ("demand_1.4", "14", 1.4, "changsha4x4_demand_14"),
]

STATUS_FIELDS = [
    "run_name",
    "experiment_type",
    "demand_scale",
    "method",
    "config",
    "config_name",
    "seed",
    "episodes",
    "steps",
    "test_steps",
    "status",
    "pid",
    "start_time",
    "end_time",
    "last_episode",
    "output_dir",
    "log_path",
    "notes",
    "scenario",
    "network",
    "prefix",
    "exit_code",
    "error_summary",
]


def ensure(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    ensure(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    tmp.replace(path)


def write_text(path: Path, text: str) -> None:
    ensure(path.parent)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    ensure(path.parent)
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )


def config_data(method: dict[str, Any], scenario: str, scale: float, network: str, config_name: str) -> dict[str, Any]:
    return {
        "includes": [method["include"]],
        "world": {
            "network": network,
            "interface": "libsumo",
            "only_signal_control": True,
            "disable_route_guidance": True,
            "disable_emv_injection": True,
            "disable_emv_preemption": True,
            "behavior_data": {
                "enabled": True,
                "style_distribution_file": BEHAVIOR_MAIN,
                "intersection_mapping_file": MAPPING_FILE,
                "simulation_start_time": SIM_START,
                "time_bin_minutes": 15,
            },
            "behavior_state": {"enabled": bool(method["behavior_state"])},
            "behavior_reward": {"enabled": False},
            "behavior_perturbation": {"enabled": False, "mode": "none"},
        },
        "model": {
            "name": method["model"],
            "use_behavior_gate": bool(method["gate"]),
            "use_behavior_graph": False,
            "use_behavior_confidence": False,
            "behavior_gate": bool(method["gate"]),
            "behavior_confidence": False,
            "behavior_graph": False,
            "behavior_confidence_gate": False,
            "use_gpu": True,
            "device": "cuda",
            "log_behavior_gate": bool(method["gate"]),
            "diagnostic_log_interval_steps": 60,
            "diagnostic_dir": f"outputs/behavior_signal_7g_demand_sensitivity_200ep/changsha/diagnostics/{config_name}",
        },
        "trainer": {
            "episodes": 200,
            "steps": 3600,
            "test_steps": 3600,
            "test_when_train": False,
        },
        "partc_7g_b_200ep": {
            "stage": "7G-B-Demand-Sensitivity-200ep-Reuse-Baseline",
            "scenario": scenario,
            "method": method["method"],
            "engineering_name": method["engineering"],
            "demand_scale": scale,
            "demand_1p0_reuse_policy": "reuse_existing_7E_200ep",
            "behavior_reward": False,
            "behavior_graph": False,
            "behavior_confidence": False,
        },
    }


def generate_configs_and_matrix() -> list[dict[str, Any]]:
    ensure(CONFIG_ROOT)
    rows: list[dict[str, Any]] = []
    for scenario, suffix, scale, network in DEMANDS:
        for method in METHODS:
            config_name = f"exp_7g_demand_200ep_{scenario.replace('.', '')}_{method['slug']}"
            config_path = CONFIG_ROOT / f"{config_name}.yml"
            write_yaml(config_path, config_data(method, scenario, scale, network, config_name))
            write_yaml(ROOT / f"configs/tsc/{config_name}.yml", {"includes": [rel(config_path)]})
            for seed in [42, 43, 44]:
                prefix = f"7g_demand_200ep_{scenario.replace('.', '')}_{method['slug']}_seed{seed}"
                rows.append(
                    {
                        "run_name": prefix,
                        "experiment_type": "demand",
                        "demand_scale": scale,
                        "method": method["method"],
                        "config": rel(config_path),
                        "config_name": config_name,
                        "seed": seed,
                        "episodes": 200,
                        "steps": 3600,
                        "test_steps": 3600,
                        "status": "PENDING",
                        "pid": "",
                        "start_time": "",
                        "end_time": "",
                        "last_episode": "",
                        "output_dir": f"outputs/behavior_signal_7g_demand_sensitivity_200ep/changsha/{prefix}",
                        "log_path": f"outputs/behavior_signal_7g_demand_sensitivity_200ep/changsha/logs/{prefix}.log",
                        "notes": "new 200ep demand sensitivity run; demand_1.0 reused from 7E",
                        "scenario": scenario,
                        "network": network,
                        "prefix": prefix,
                        "exit_code": "",
                        "error_summary": "",
                    }
                )
    write_csv(MATRIX_PATH, rows, STATUS_FIELDS)
    try:
        pd.DataFrame(rows).to_excel(SUMMARY_ROOT / "7g_demand_sensitivity_200ep_matrix.xlsx", index=False)
    except Exception as exc:
        write_text(SUMMARY_ROOT / "7g_demand_sensitivity_200ep_matrix_xlsx_warning.txt", str(exc))
    return rows


def audit_reuse() -> str:
    required = [BG_STATUS, BG_BY_SEED, BG_MEAN_STD, BG_REPORT]
    missing = [p for p in required if not p.exists()]
    status = read_csv(BG_STATUS)
    wanted = {m["reuse_name"] for m in METHODS}
    status_subset = [r for r in status if r.get("experiment_name") in wanted]
    seeds_by_method: dict[str, set[str]] = {name: set() for name in wanted}
    bad_status = []
    for row in status_subset:
        if row.get("status") != "COMPLETED":
            bad_status.append(row)
        seeds_by_method.setdefault(row.get("experiment_name", ""), set()).add(str(row.get("seed", "")))
    complete = (
        not missing
        and len(status_subset) == 9
        and not bad_status
        and all(seeds == {"42", "43", "44"} for seeds in seeds_by_method.values())
    )
    decision = "REUSED_EXISTING_200EP" if complete else "DIFFERENT_RUN_VERSION"
    lines = [
        "# 7G-B Demand 1.0 Reuse Audit",
        "",
        f"Reuse decision: `{decision}`",
        "",
        "Checked files:",
    ]
    lines.extend([f"- `{rel(p)}`: {'exists' if p.exists() else 'MISSING'}" for p in required])
    lines.extend(
        [
            "",
            "Method seed completeness:",
            "| method | seeds | complete |",
            "|---|---|---|",
        ]
    )
    for name, seeds in sorted(seeds_by_method.items()):
        lines.append(f"| {name} | {', '.join(sorted(seeds))} | {seeds == {'42', '43', '44'}} |")
    lines.extend(
        [
            "",
            "Boundary interpretation:",
            "- 7E BG-PPO 200ep used the same fixed-route Changsha setting as the formal 200ep experiments.",
            "- The selected reused methods are PPO, PPO+Concat-BS/DBH-DRL(PPO), and PPO+Gate/BG-PPO.",
            "- demand_1.0 is therefore not scheduled for new 7G-B 200ep training.",
            "- If later config-level equivalence is disputed, keep this run version separated instead of silently mixing it.",
        ]
    )
    write_text(REUSE_AUDIT, "\n".join(lines))
    return decision


def pre_run_check(rows: list[dict[str, Any]], reuse_decision: str) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if reuse_decision not in {"REUSED_EXISTING_200EP", "DIFFERENT_RUN_VERSION"}:
        errors.append("invalid demand_1.0 reuse decision")
    if len(rows) != 27:
        errors.append(f"expected 27 new runs, found {len(rows)}")
    demands = {str(row["demand_scale"]) for row in rows}
    if demands != {"0.8", "1.2", "1.4"}:
        errors.append(f"demand scales should be 0.8/1.2/1.4 only, found {sorted(demands)}")
    if any(str(row["episodes"]) != "200" for row in rows):
        errors.append("found non-200ep task")
    for unique_field in ["run_name", "output_dir", "log_path"]:
        values = [row[unique_field] for row in rows]
        if len(values) != len(set(values)):
            errors.append(f"{unique_field} is not unique")
    for row in rows:
        cfg_path = ROOT / row["config"]
        if not cfg_path.exists():
            errors.append(f"config missing: {row['config']}")
            continue
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        world = cfg.get("world", {})
        model = cfg.get("model", {})
        trainer = cfg.get("trainer", {})
        if world.get("only_signal_control") is not True:
            errors.append(f"{row['config']}: only_signal_control not true")
        if world.get("disable_route_guidance") is not True:
            errors.append(f"{row['config']}: disable_route_guidance not true")
        if world.get("behavior_reward", {}).get("enabled") is not False:
            errors.append(f"{row['config']}: behavior_reward not false")
        if model.get("use_behavior_graph") is not False or model.get("behavior_graph") is not False:
            errors.append(f"{row['config']}: graph not false")
        if model.get("use_behavior_confidence") is not False or model.get("behavior_confidence") is not False:
            errors.append(f"{row['config']}: confidence not false")
        if int(trainer.get("episodes", 0)) != 200 or int(trainer.get("steps", 0)) != 3600 or int(trainer.get("test_steps", 0)) != 3600:
            errors.append(f"{row['config']}: trainer budget mismatch")
        if "demand_10" in row["config"] or "demand_1.0" in row["config"]:
            errors.append(f"{row['config']}: demand_1.0 new config is not allowed")
    passed = not errors
    lines = [
        "# 7G-B 200ep Demand Sensitivity Pre-run Check",
        "",
        f"Pre-run check passed: {passed}",
        f"Demand 1.0 reuse decision: `{reuse_decision}`",
        f"New run rows: {len(rows)}",
        "Demand scales: 0.8, 1.2, 1.4",
        "Methods: PPO, DBH-DRL(PPO), BG-PPO",
        "Seeds: 42, 43, 44",
        "Episodes/steps/test_steps: 200/3600/3600",
        "",
        "Boundary checks:",
        "- only_signal_control=true",
        "- disable_route_guidance=true",
        "- behavior_reward=false",
        "- graph/confidence disabled",
        "- no demand_1.0 new training task",
        "- action/reward/route logic is not modified by this stage",
        "",
        "Errors:",
    ]
    lines.extend([f"- {err}" for err in errors] or ["- none"])
    write_text(PRE_RUN, "\n".join(lines))
    write_text(FAILURE_AUDIT, "# 7G-B 200ep Failure Audit\n\nNo failure has been observed before launch.\n")
    return passed, errors


def initialize_status(rows: list[dict[str, Any]]) -> None:
    if STATUS_PATH.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = SUMMARY_ROOT / f"recovery_backup_{stamp}"
        ensure(backup)
        shutil.copy2(STATUS_PATH, backup / STATUS_PATH.name)
        existing = read_csv(STATUS_PATH)
    else:
        existing = []
    existing_by_run = {r.get("run_name") or r.get("prefix"): r for r in existing}
    merged = []
    for row in rows:
        old = existing_by_run.get(row["run_name"])
        if old and old.get("status") == "COMPLETED":
            row.update(old)
        elif old and old.get("status") in {"RUNNING", "RUNNING_VERIFIED"}:
            row.update(old)
            row["status"] = "PENDING_RETRY"
            row["notes"] = (row.get("notes", "") + "; stale-running-reset-on-prepare").strip("; ")
        elif old and old.get("status") in {"FAILED", "PENDING_RETRY"}:
            row.update(old)
            row["status"] = "PENDING_RETRY"
        merged.append(row)
    write_csv(STATUS_PATH, merged, STATUS_FIELDS)


def write_runner() -> None:
    path = ROOT / "scripts/run_changsha_7g_demand_sensitivity_200ep.sh"
    content = """#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lee/anaconda3/envs/tc_cu128/bin/python}"

export SUMO_HOME="${SUMO_HOME:-/usr/share/sumo}"
export PATH="$SUMO_HOME/bin:$PATH"
if [[ -d "$SUMO_HOME/tools" ]]; then
  export PYTHONPATH="$SUMO_HOME/tools:${PYTHONPATH:-}"
fi

"$PYTHON_BIN" "$ROOT_DIR/scripts/run_7g_sensitivity_jobs.py" \
  --root "$ROOT_DIR" \
  --matrix outputs/behavior_signal_summary/7g_demand_sensitivity_200ep/7g_demand_sensitivity_200ep_matrix.csv \
  --experiment_type demand \
  --status_file outputs/behavior_signal_summary/7g_demand_sensitivity_200ep/7g_demand_sensitivity_200ep_run_status.csv \
  --max_parallel 2 \
  "$@"
"""
    path.write_text(content, encoding="utf-8", newline="\n")
    path.chmod(0o755)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 7G-B demand sensitivity 200ep reuse-baseline run.")
    parser.add_argument("--no_init_status", action="store_true")
    args = parser.parse_args()
    ensure(SUMMARY_ROOT)
    ensure(OUTPUT_ROOT / "logs")
    reuse_decision = audit_reuse()
    rows = generate_configs_and_matrix()
    passed, _ = pre_run_check(rows, reuse_decision)
    write_runner()
    if passed and not args.no_init_status:
        initialize_status(rows)
    print(f"reuse_decision={reuse_decision}")
    print(f"pre_run_passed={passed}")
    print(f"status_file={STATUS_PATH}")
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
