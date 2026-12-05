from __future__ import annotations

import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = ROOT / "outputs/behavior_signal_summary/7g_demand_sensitivity"
PARTC_ROOT = ROOT / "outputs/behavior_signal_summary/partc_evidence_7g"
MATRIX_PATH = PARTC_ROOT / "7g_experiment_matrix.csv"
SMOKE_STATUS = REPORT_ROOT / "demand_smoke_run_status.csv"
STATUS_PATH = REPORT_ROOT / "7g_demand_sensitivity_run_status.csv"
PRE_RUN_REPORT = REPORT_ROOT / "7g_b_pre_run_check.md"
FAILURE_AUDIT = REPORT_ROOT / "7g_b_failure_audit.md"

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


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=STATUS_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in STATUS_FIELDS})
    tmp.replace(path)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def nested_get(data: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    cur: Any = data
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def normalize_matrix_row(row: dict[str, Any]) -> dict[str, Any]:
    prefix = row["prefix"]
    return {
        "run_name": prefix,
        "experiment_type": row["experiment_type"],
        "demand_scale": row["demand_scale"],
        "method": row["method"],
        "config": row["config"],
        "config_name": row["config_name"],
        "seed": row["seed"],
        "episodes": row["episodes"],
        "steps": row["steps"],
        "test_steps": row["test_steps"],
        "status": "PENDING",
        "pid": "",
        "start_time": "",
        "end_time": "",
        "last_episode": "",
        "output_dir": row["output_dir"],
        "log_path": row["log_path"],
        "notes": row.get("notes", ""),
        "scenario": row["scenario"],
        "network": row["network"],
        "prefix": prefix,
        "exit_code": "",
        "error_summary": "",
    }


def select_demand_formal_rows() -> list[dict[str, Any]]:
    rows = read_csv(MATRIX_PATH)
    selected = [
        row
        for row in rows
        if row.get("experiment_type") == "demand"
        and "SMOKE" not in row.get("notes", "")
        and not row.get("status", "").startswith("SKIPPED")
    ]
    return selected


def check_configs(rows: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    for row in rows:
        config_path = ROOT / row["config"]
        if not config_path.exists():
            errors.append(f"missing config: {row['config']}")
            continue
        cfg = load_yaml(config_path)
        method = row["method"]
        world = cfg.get("world", {})
        model = cfg.get("model", {})
        trainer = cfg.get("trainer", {})
        if world.get("only_signal_control") is not True:
            errors.append(f"{row['config']}: only_signal_control is not true")
        if world.get("disable_route_guidance") is not True:
            errors.append(f"{row['config']}: disable_route_guidance is not true")
        if nested_get(world, ["behavior_reward", "enabled"]) is not False:
            errors.append(f"{row['config']}: behavior_reward is not false")
        if model.get("use_behavior_graph") is not False or model.get("behavior_graph") is not False:
            errors.append(f"{row['config']}: graph branch is not disabled")
        if model.get("use_behavior_confidence") is not False or model.get("behavior_confidence") is not False:
            errors.append(f"{row['config']}: confidence branch is not disabled")
        if method == "PPO":
            if nested_get(world, ["behavior_state", "enabled"]) is not False:
                errors.append(f"{row['config']}: PPO baseline behavior_state should be false")
            if model.get("name") != "ppo":
                errors.append(f"{row['config']}: PPO baseline model name should be ppo")
        if method == "DBH-DRL(PPO)":
            if nested_get(world, ["behavior_state", "enabled"]) is not True:
                errors.append(f"{row['config']}: DBH-DRL(PPO) behavior_state should be true")
            if model.get("use_behavior_gate") is not False:
                errors.append(f"{row['config']}: DBH-DRL(PPO) gate should be false")
        if method == "BG-PPO":
            if nested_get(world, ["behavior_state", "enabled"]) is not True:
                errors.append(f"{row['config']}: BG-PPO behavior_state should be true")
            if model.get("use_behavior_gate") is not True:
                errors.append(f"{row['config']}: BG-PPO gate should be true")
        if str(trainer.get("episodes")) != "100":
            errors.append(f"{row['config']}: episodes is not 100")
        if str(trainer.get("steps")) != "3600":
            errors.append(f"{row['config']}: steps is not 3600")
        if str(trainer.get("test_steps")) != "3600":
            errors.append(f"{row['config']}: test_steps is not 3600")

        sim_cfg_path = ROOT / f"configs/sim/{row['network']}.cfg"
        if not sim_cfg_path.exists():
            errors.append(f"{row['config']}: sim cfg missing for network={row['network']}")
    output_dirs = [row["output_dir"] for row in rows]
    log_paths = [row["log_path"] for row in rows]
    if len(output_dirs) != len(set(output_dirs)):
        errors.append("output_dir is not unique")
    if len(log_paths) != len(set(log_paths)):
        errors.append("log_path is not unique")
    if any("BCG-PPO" in row["method"] for row in rows):
        errors.append("BCG-PPO Full family should not be in 7G-B demand matrix")
    return errors, warnings


def initialize_status(rows: list[dict[str, Any]]) -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    if STATUS_PATH.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = REPORT_ROOT / f"recovery_backup_{stamp}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(STATUS_PATH, backup_dir / STATUS_PATH.name)
        existing = read_csv(STATUS_PATH)
    else:
        existing = []
    by_prefix = {row.get("prefix", row.get("run_name", "")): row for row in existing}
    normalized = []
    for matrix_row in rows:
        row = normalize_matrix_row(matrix_row)
        old = by_prefix.get(row["prefix"])
        if old:
            old_status = old.get("status", "")
            if old_status == "COMPLETED":
                row.update(old)
            elif old_status in {"RUNNING", "RUNNING_VERIFIED"}:
                row.update(old)
                row["status"] = "PENDING_RETRY"
                row["notes"] = (row.get("notes", "") + "; stale-running-reset-before-7G-B").strip("; ")
            elif old_status in {"PENDING_RETRY", "FAILED"}:
                row.update(old)
                row["status"] = "PENDING_RETRY"
            else:
                row.update(old)
                row["status"] = old_status or "PENDING"
        normalized.append(row)
    write_csv(STATUS_PATH, normalized)


def smoke_passed() -> bool:
    rows = read_csv(SMOKE_STATUS)
    return len(rows) == 12 and all(row.get("status") == "COMPLETED" for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 7G-B demand sensitivity 100ep run.")
    parser.add_argument("--no_init_status", action="store_true")
    args = parser.parse_args()

    rows = select_demand_formal_rows()
    errors, warnings = check_configs(rows)
    if len(rows) != 36:
        errors.append(f"expected 36 demand formal rows, found {len(rows)}")
    if not smoke_passed():
        errors.append("demand smoke is not 12/12 COMPLETED")
    methods = sorted({row["method"] for row in rows})
    demands = sorted({row["scenario"] for row in rows})
    seeds = sorted({row["seed"] for row in rows})
    passed = not errors
    if passed and not args.no_init_status:
        initialize_status(rows)

    report = [
        "# 7G-B Demand Sensitivity Pre-run Check",
        "",
        f"Pre-run check passed: {passed}",
        f"Total demand formal rows: {len(rows)}",
        f"Methods: {', '.join(methods)}",
        f"Demand scenarios: {', '.join(demands)}",
        f"Seeds: {', '.join(seeds)}",
        f"Demand smoke 12/12 completed: {smoke_passed()}",
        f"Status file: `{STATUS_PATH.relative_to(ROOT).as_posix()}`",
        "",
        "Boundary checks:",
        "- only_signal_control=true in generated demand configs",
        "- disable_route_guidance=true in generated demand configs",
        "- behavior_reward.enabled=false in generated demand configs",
        "- graph/confidence branches disabled",
        "- action and reward definitions are not modified by this pre-run step",
        "- route files are fixed generated route-flow files for demand scaling",
        "",
        "Errors:",
    ]
    report.extend([f"- {err}" for err in errors] or ["- none"])
    report.append("")
    report.append("Warnings:")
    report.extend([f"- {warn}" for warn in warnings] or ["- none"])
    write_text(PRE_RUN_REPORT, "\n".join(report))
    write_text(
        FAILURE_AUDIT,
        "# 7G-B Failure Audit\n\nNo failure has been observed before launching 7G-B.\n",
    )
    print(f"pre_run_passed={passed}")
    print(f"status_file={STATUS_PATH}")
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
