from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from build_behavior_coverage_masks import build_masks


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs/behavior_signal_summary/partc_evidence_7g"
MATRIX_CSV = REPORT_DIR / "7g_experiment_matrix.csv"
MATRIX_XLSX = REPORT_DIR / "7g_experiment_matrix.xlsx"

BEHAVIOR_MAIN = Path(
    "data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_main_subset.csv"
)
MAPPING_FILE = Path("data/behavior/changsha/intersection_grid_mapping.csv")
SIM_START = "2023-09-08 18:30:00"

METHODS = [
    {
        "method": "PPO",
        "method_slug": "ppo",
        "engineering_name": "PPO/IPPO",
        "include": "configs/experiments_behavior_signal_changsha_bg_ppo_200ep/exp_bg_01_ppo_base_200ep.yml",
        "model_name": "ppo",
        "behavior_state": False,
        "behavior_gate": False,
    },
    {
        "method": "DBH-DRL(PPO)",
        "method_slug": "dbh_drl_ppo",
        "engineering_name": "PPO+Concat-BS",
        "include": "configs/experiments_behavior_signal_changsha_bg_ppo_200ep/exp_bg_02_ppo_concat_bs_200ep.yml",
        "model_name": "ppo",
        "behavior_state": True,
        "behavior_gate": False,
    },
    {
        "method": "BG-PPO",
        "method_slug": "bg_ppo",
        "engineering_name": "PPO+Gate",
        "include": "configs/experiments_behavior_signal_changsha_bg_ppo_200ep/exp_bg_03_ppo_gate_200ep.yml",
        "model_name": "bcg_ppo",
        "behavior_state": True,
        "behavior_gate": True,
    },
]

DEMAND_LEVELS = [
    ("demand_0.8", "08", 0.8),
    ("demand_1.0", "10", 1.0),
    ("demand_1.2", "12", 1.2),
    ("demand_1.4", "14", 1.4),
]
COVERAGE_LEVELS = [
    ("coverage_25", "25"),
    ("coverage_50", "50"),
    ("coverage_75", "75"),
    ("coverage_100", "100"),
]


def rel(path: Path) -> str:
    return path.as_posix()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").rstrip() + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(normalized)


def clone_element(element: ET.Element) -> ET.Element:
    return copy.deepcopy(element)


def scale_route_file(scale: float, label: str, seed: int = 42) -> tuple[Path, int, int]:
    src = ROOT / "data/raw_data/changsha4x4/changsha4x4.rou.xml"
    out_dir = ROOT / f"data/raw_data/changsha4x4_7g_demand/{label}"
    ensure_dir(out_dir)
    dst = out_dir / f"changsha4x4_{label}.rou.xml"
    if scale == 1.0:
        shutil.copy2(src, dst)
        tree = ET.parse(src)
        root = tree.getroot()
        vehicles = [child for child in list(root) if child.tag == "vehicle"]
        return dst, len(vehicles), len(vehicles)

    tree = ET.parse(src)
    root = tree.getroot()
    children = list(root)
    vehicles = [child for child in children if child.tag == "vehicle"]
    non_vehicles = [child for child in children if child.tag != "vehicle"]
    rng = random.Random(seed)
    original_count = len(vehicles)

    if scale < 1.0:
        retained_count = max(1, int(round(original_count * scale)))
        retained_indices = set(rng.sample(range(original_count), retained_count))
        scaled_vehicles = [clone_element(v) for idx, v in enumerate(vehicles) if idx in retained_indices]
    else:
        extra_count = int(round(original_count * (scale - 1.0)))
        extra_indices = [rng.randrange(original_count) for _ in range(extra_count)]
        scaled_vehicles = [clone_element(v) for v in vehicles]
        for dup_idx, src_idx in enumerate(extra_indices):
            v = clone_element(vehicles[src_idx])
            old_id = v.attrib.get("id", f"veh_{src_idx}")
            v.attrib["id"] = f"{old_id}_7gdup{dup_idx}"
            if "depart" in v.attrib:
                try:
                    v.attrib["depart"] = f"{float(v.attrib['depart']) + 0.01 * (dup_idx + 1):.2f}"
                except ValueError:
                    pass
            scaled_vehicles.append(v)

    root[:] = non_vehicles + scaled_vehicles
    tree.write(dst, encoding="UTF-8", xml_declaration=True)
    return dst, original_count, len(scaled_vehicles)


def generate_demand_sim_configs() -> pd.DataFrame:
    rows = []
    for scenario, suffix, scale in DEMAND_LEVELS:
        route_path, original_count, scaled_count = scale_route_file(scale, scenario)
        network_name = f"changsha4x4_{scenario.replace('.', '')}"
        cfg = {
            "network": network_name,
            "interval": 1.0,
            "seed": 42,
            "dir": "data/",
            "roadnetFile": "raw_data/changsha4x4/changsha4x4.net.xml",
            "flowFile": rel(route_path.relative_to(ROOT / "data")),
            "rlTrafficLight": True,
            "no_warning": True,
            "name": "debug",
            "yellow_length": 3,
            "gui": False,
            "scale": 1.0,
            "demand_scale": scale,
            "base_network": "changsha4x4",
        }
        cfg_path = ROOT / f"configs/sim/{network_name}.cfg"
        ensure_dir(cfg_path.parent)
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rows.append(
            {
                "scenario": scenario,
                "network": network_name,
                "demand_scale": scale,
                "route_file": rel(route_path.relative_to(ROOT)),
                "original_vehicle_count": original_count,
                "scaled_vehicle_count": scaled_count,
                "actual_scale": scaled_count / original_count if original_count else 0,
                "sim_config": rel(cfg_path.relative_to(ROOT)),
            }
        )
    return pd.DataFrame(rows)


def method_config(
    method: dict[str, Any],
    *,
    config_name: str,
    scenario: str,
    experiment_type: str,
    network: str,
    behavior_file: Path,
    episodes: int,
    steps: int,
    test_steps: int,
    demand_scale: float | str = "",
    coverage_level: str = "",
    output_root: str,
    smoke: bool,
) -> dict[str, Any]:
    diagnostic_dir = f"{output_root}/diagnostics/{config_name}"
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
                "style_distribution_file": rel(behavior_file),
                "intersection_mapping_file": rel(MAPPING_FILE),
                "simulation_start_time": SIM_START,
                "time_bin_minutes": 15,
            },
            "behavior_state": {"enabled": bool(method["behavior_state"])},
            "behavior_reward": {"enabled": False},
            "behavior_perturbation": {"enabled": False, "mode": "none"},
        },
        "model": {
            "name": method["model_name"],
            "use_behavior_gate": bool(method["behavior_gate"]),
            "use_behavior_graph": False,
            "use_behavior_confidence": False,
            "behavior_gate": bool(method["behavior_gate"]),
            "behavior_confidence": False,
            "behavior_graph": False,
            "behavior_confidence_gate": False,
            "use_gpu": True,
            "device": "cuda",
            "log_behavior_gate": bool(method["behavior_gate"]),
            "diagnostic_log_interval_steps": 60,
            "diagnostic_dir": diagnostic_dir,
        },
        "trainer": {
            "episodes": episodes,
            "steps": steps,
            "test_steps": test_steps,
            "test_when_train": False,
        },
        "partc_7g": {
            "stage": "7G-A",
            "experiment_type": experiment_type,
            "scenario": scenario,
            "method": method["method"],
            "engineering_name": method["engineering_name"],
            "demand_scale": demand_scale,
            "coverage_level": coverage_level,
            "smoke": smoke,
            "only_signal_control_boundary": True,
            "behavior_reward": False,
            "behavior_graph": False,
            "behavior_confidence": False,
        },
    }


def write_config_pair(config_dir: Path, config_name: str, data: dict[str, Any]) -> Path:
    config_path = config_dir / f"{config_name}.yml"
    write_yaml(config_path, data)
    write_yaml(ROOT / f"configs/tsc/{config_name}.yml", {"includes": [rel(config_path.relative_to(ROOT))]})
    return config_path


def generate_configs(mask_summary: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seeds = [42, 43, 44]
    demand_dir = ROOT / "configs/experiments_behavior_signal_changsha_7g_demand_sensitivity"
    demand_smoke_dir = ROOT / "configs/experiments_behavior_signal_changsha_7g_demand_sensitivity_smoke"
    coverage_dir = ROOT / "configs/experiments_behavior_signal_changsha_7g_coverage_sensitivity"
    coverage_smoke_dir = ROOT / "configs/experiments_behavior_signal_changsha_7g_coverage_sensitivity_smoke"

    mask_files = {
        row["coverage_level"]: Path(str(row["masked_behavior_file"]))
        for _, row in mask_summary.iterrows()
    }

    for scenario, suffix, scale in DEMAND_LEVELS:
        network = f"changsha4x4_{scenario.replace('.', '')}"
        for method in METHODS:
            base_name = f"exp_7g_demand_{scenario.replace('.', '')}_{method['method_slug']}"
            cfg = method_config(
                method,
                config_name=base_name,
                scenario=scenario,
                experiment_type="demand",
                network=network,
                behavior_file=BEHAVIOR_MAIN,
                episodes=100,
                steps=3600,
                test_steps=3600,
                demand_scale=scale,
                output_root="outputs/behavior_signal_7g_demand_sensitivity/changsha",
                smoke=False,
            )
            config_path = write_config_pair(demand_dir, base_name, cfg)
            for seed in seeds:
                prefix = f"7g_demand_{scenario.replace('.', '')}_{method['method_slug']}_seed{seed}"
                rows.append(
                    matrix_row(
                        "demand",
                        scenario,
                        method["method"],
                        config_path,
                        base_name,
                        seed,
                        100,
                        3600,
                        3600,
                        scale,
                        "",
                        network,
                        False,
                        prefix,
                        "outputs/behavior_signal_7g_demand_sensitivity/changsha",
                        smoke=False,
                        status="PLANNED",
                        notes="formal draft; demand_1.0 is run in 7G-B for equal 100ep sensitivity length",
                    )
                )

            smoke_name = f"{base_name}_smoke"
            smoke_cfg = method_config(
                method,
                config_name=smoke_name,
                scenario=scenario,
                experiment_type="demand",
                network=network,
                behavior_file=BEHAVIOR_MAIN,
                episodes=1,
                steps=300,
                test_steps=300,
                demand_scale=scale,
                output_root="outputs/behavior_signal_7g_demand_sensitivity/changsha",
                smoke=True,
            )
            smoke_path = write_config_pair(demand_smoke_dir, smoke_name, smoke_cfg)
            prefix = f"7g_smoke_demand_{scenario.replace('.', '')}_{method['method_slug']}_seed42"
            rows.append(
                matrix_row(
                    "demand",
                    scenario,
                    method["method"],
                    smoke_path,
                    smoke_name,
                    42,
                    1,
                    300,
                    300,
                    scale,
                    "",
                    network,
                    False,
                    prefix,
                    "outputs/behavior_signal_7g_demand_sensitivity/changsha",
                    smoke=True,
                    status="PLANNED",
                    notes="SMOKE",
                )
            )

    for coverage_level, suffix in COVERAGE_LEVELS:
        behavior_file = mask_files[coverage_level]
        for method in METHODS:
            base_name = f"exp_7g_coverage_{coverage_level}_{method['method_slug']}"
            cfg = method_config(
                method,
                config_name=base_name,
                scenario=coverage_level,
                experiment_type="coverage",
                network="changsha4x4",
                behavior_file=behavior_file,
                episodes=100,
                steps=3600,
                test_steps=3600,
                coverage_level=coverage_level,
                output_root="outputs/behavior_signal_7g_coverage_sensitivity/changsha",
                smoke=False,
            )
            config_path = write_config_pair(coverage_dir, base_name, cfg)
            for seed in seeds:
                prefix = f"7g_coverage_{coverage_level}_{method['method_slug']}_seed{seed}"
                rows.append(
                    matrix_row(
                        "coverage",
                        coverage_level,
                        method["method"],
                        config_path,
                        base_name,
                        seed,
                        100,
                        3600,
                        3600,
                        "",
                        coverage_level,
                        "changsha4x4",
                        False,
                        prefix,
                        "outputs/behavior_signal_7g_coverage_sensitivity/changsha",
                        smoke=False,
                        status="PLANNED",
                        notes="formal draft",
                    )
                )

            smoke_name = f"{base_name}_smoke"
            smoke_cfg = method_config(
                method,
                config_name=smoke_name,
                scenario=coverage_level,
                experiment_type="coverage",
                network="changsha4x4",
                behavior_file=behavior_file,
                episodes=1,
                steps=300,
                test_steps=300,
                coverage_level=coverage_level,
                output_root="outputs/behavior_signal_7g_coverage_sensitivity/changsha",
                smoke=True,
            )
            smoke_path = write_config_pair(coverage_smoke_dir, smoke_name, smoke_cfg)
            prefix = f"7g_smoke_coverage_{coverage_level}_{method['method_slug']}_seed42"
            rows.append(
                matrix_row(
                    "coverage",
                    coverage_level,
                    method["method"],
                    smoke_path,
                    smoke_name,
                    42,
                    1,
                    300,
                    300,
                    "",
                    coverage_level,
                    "changsha4x4",
                    False,
                    prefix,
                    "outputs/behavior_signal_7g_coverage_sensitivity/changsha",
                    smoke=True,
                    status="PLANNED",
                    notes="SMOKE",
                )
            )

    network_dir = ROOT / "configs/experiments_behavior_signal_7g_network_sensitivity"
    ensure_dir(network_dir)
    for method in METHODS:
        todo_name = f"exp_7g_network_todo_{method['method_slug']}"
        todo_path = network_dir / f"{todo_name}.yml"
        write_yaml(
            todo_path,
            {
                "partc_7g_network_sensitivity": {
                    "status": "TODO_MAPPING_UNCONFIRMED",
                    "method": method["method"],
                    "reason": "No verified behavior-grid mapping for a secondary synthetic network yet.",
                }
            },
        )
        rows.append(
            matrix_row(
                "network",
                "TODO_MAPPING_UNCONFIRMED",
                method["method"],
                todo_path,
                todo_name,
                42,
                100,
                3600,
                3600,
                "",
                "",
                "TODO",
                False,
                f"7g_network_todo_{method['method_slug']}_seed42",
                "outputs/behavior_signal_7g_network_sensitivity",
                smoke=False,
                status="SKIPPED_FEASIBILITY",
                notes="network sensitivity requires verified synthetic behavior mapping before smoke",
            )
        )
    return rows


def matrix_row(
    experiment_type: str,
    scenario: str,
    method: str,
    config_path: Path,
    config_name: str,
    seed: int,
    episodes: int,
    steps: int,
    test_steps: int,
    demand_scale: float | str,
    coverage_level: str,
    network: str,
    reuse_existing: bool,
    prefix: str,
    output_root: str,
    *,
    smoke: bool,
    status: str,
    notes: str,
) -> dict[str, Any]:
    output_dir = f"{output_root}/{prefix}"
    log_path = f"{output_root}/logs/{prefix}.log"
    return {
        "experiment_type": experiment_type,
        "scenario": scenario,
        "method": method,
        "config": rel(config_path.relative_to(ROOT)),
        "config_name": config_name,
        "seed": seed,
        "episodes": episodes,
        "steps": steps,
        "test_steps": test_steps,
        "demand_scale": demand_scale,
        "coverage_level": coverage_level,
        "network": network,
        "reuse_existing": str(reuse_existing).lower(),
        "prefix": prefix,
        "output_dir": output_dir,
        "log_path": log_path,
        "status": status,
        "notes": notes + (";SMOKE" if smoke and "SMOKE" not in notes else ""),
    }


def write_runner_scripts() -> None:
    scripts = {
        "run_changsha_7g_demand_sensitivity_smoke.sh": (
            "demand",
            "outputs/behavior_signal_summary/7g_demand_sensitivity/demand_smoke_run_status.csv",
            True,
            1,
        ),
        "run_changsha_7g_demand_sensitivity.sh": (
            "demand",
            "outputs/behavior_signal_summary/7g_demand_sensitivity/7g_demand_sensitivity_run_status.csv",
            False,
            2,
        ),
        "run_changsha_7g_coverage_sensitivity_smoke.sh": (
            "coverage",
            "outputs/behavior_signal_summary/7g_coverage_sensitivity/coverage_smoke_run_status.csv",
            True,
            1,
        ),
        "run_changsha_7g_coverage_sensitivity.sh": (
            "coverage",
            "outputs/behavior_signal_summary/7g_coverage_sensitivity/coverage_run_status.csv",
            False,
            2,
        ),
        "run_7g_network_sensitivity_smoke.sh": (
            "network",
            "outputs/behavior_signal_summary/7g_network_sensitivity/network_smoke_run_status.csv",
            True,
            1,
        ),
        "run_7g_network_sensitivity.sh": (
            "network",
            "outputs/behavior_signal_summary/7g_network_sensitivity/network_run_status.csv",
            False,
            2,
        ),
    }
    for name, (experiment_type, status_file, smoke, default_parallel) in scripts.items():
        smoke_arg = "--smoke" if smoke else ""
        content = f"""#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")/.." && pwd)"
PYTHON_BIN="${{PYTHON_BIN:-/home/lee/anaconda3/envs/tc_cu128/bin/python}}"

export SUMO_HOME="${{SUMO_HOME:-/usr/share/sumo}}"
export PATH="$SUMO_HOME/bin:$PATH"
if [[ -d "$SUMO_HOME/tools" ]]; then
  export PYTHONPATH="$SUMO_HOME/tools:${{PYTHONPATH:-}}"
fi

"$PYTHON_BIN" "$ROOT_DIR/scripts/run_7g_sensitivity_jobs.py" \\
  --root "$ROOT_DIR" \\
  --matrix outputs/behavior_signal_summary/partc_evidence_7g/7g_experiment_matrix.csv \\
  --experiment_type {experiment_type} \\
  --status_file {status_file} \\
  --max_parallel {default_parallel} \\
  {smoke_arg} \\
  "$@"
"""
        path = ROOT / f"scripts/{name}"
        write_text(path, content)
        path.chmod(0o755)


def write_reports(
    matrix: pd.DataFrame,
    demand_routes: pd.DataFrame,
    mask_summary: pd.DataFrame,
) -> None:
    ensure_dir(REPORT_DIR)
    write_text(
        REPORT_DIR / "7g_a_config_and_smoke_rationale.md",
        """# 7G-A Configuration and Smoke Rationale

Stage 7H reframed the paper around DBH-DRL rather than a new PPO loss. The remaining Part C evidence gap is robustness: the framework should be inspected under demand changes, behavior-data coverage changes, and possible secondary network settings before manuscript rebuilding.

Demand sensitivity is prioritized because traffic signal control performance is strongly conditioned by demand level. The test changes only the fixed route-flow input while keeping the signal-control action, reward and route set fixed.

Behavior coverage sensitivity is needed because the current behavior subset has incomplete grid-time coverage. The masks remove available behavior records and rely on the configured fallback rule, so they test whether behavior-state benefits survive reduced data availability without synthesizing new behavior observations.

Network sensitivity is useful for external validity, but only after a secondary network has a verified behavior-to-intersection mapping. Until that mapping is safe, this stage records a TODO rather than running a misleading smoke.

This stage runs only configuration and short smoke checks. It does not start long 100ep or 200ep training. The retained methods are PPO, DBH-DRL(PPO), and BG-PPO because they match the reframed paper story: baseline, behavior-state framework implementation, and behavior-gated variant. Screening-only branches using graph or confidence components are intentionally excluded from the Part C mainline.

All generated configs preserve fixed OD/route files, signal-phase actions, the existing traffic-control reward, `only_signal_control=true`, and the disabled route-control switches already used in the formal experiments.
""",
    )
    write_text(
        REPORT_DIR / "7g_method_selection.md",
        """# 7G Method Selection

Included methods:

| Method name in paper | Engineering config family | Behavior state | Gate | Confidence | Graph | Behavior reward |
|---|---|---:|---:|---:|---:|---:|
| PPO | PPO/IPPO baseline | false | false | false | false | false |
| DBH-DRL(PPO) | PPO+Concat-BS | true | false | false | false | false |
| BG-PPO | PPO+Gate | true | true | false | false | false |

Excluded from 7G-A:

- BCG-PPO Full and confidence/graph branches: not retained as the Part C main method after 7F/7H.
- CoLight, BHA-DDQN and new PressLight runs: outside the narrowed evidence-strengthening scope.
- Any route-control or assignment branch: outside the fixed-route signal-control setting.
""",
    )
    write_text(
        REPORT_DIR / "network_sensitivity_feasibility_check.md",
        """# Network Sensitivity Feasibility Check

Candidate secondary networks were inspected through existing simulation configs. A safe network sensitivity smoke is not started in 7G-A because the secondary network behavior-to-intersection mapping has not been formally verified.

Decision: `TODO_MAPPING_UNCONFIRMED`.

Required before network sensitivity smoke:

1. Select a concrete 4x4 or 5x5 synthetic network with fixed route files.
2. Generate or declare a synthetic behavior distribution and label it as synthetic.
3. Build an intersection-to-behavior-grid mapping for that network.
4. Run the same pre-run checks used for Changsha.

No network sensitivity training or smoke is launched by this stage.
""",
    )
    write_text(
        REPORT_DIR / "7g_pre_run_check.md",
        pre_run_check_text(matrix, demand_routes, mask_summary),
    )
    write_text(
        REPORT_DIR / "7g_next_action_recommendation.md",
        next_action_text(),
    )
    write_text(
        REPORT_DIR / "7g_prohibited_check.md",
        prohibited_check_text(REPORT_DIR),
    )


def pre_run_check_text(matrix: pd.DataFrame, demand_routes: pd.DataFrame, mask_summary: pd.DataFrame) -> str:
    config_exists = matrix["config"].map(lambda p: (ROOT / p).exists())
    output_unique = matrix["output_dir"].is_unique
    log_unique = matrix["log_path"].is_unique
    no_excluded = not matrix["method"].astype(str).str.contains("BCG|CoLight|BHA", case=False, regex=True).any()
    demand_formal = matrix[(matrix.experiment_type == "demand") & ~matrix.notes.str.contains("SMOKE")]
    coverage_formal = matrix[(matrix.experiment_type == "coverage") & ~matrix.notes.str.contains("SMOKE")]
    demand_configs = demand_formal["config"].nunique()
    coverage_configs = coverage_formal["config"].nunique()
    demand_seed_rows = demand_formal.shape[0]
    coverage_seed_rows = coverage_formal.shape[0]
    demand_table = dataframe_to_markdown(demand_routes)
    coverage_table = dataframe_to_markdown(
        mask_summary[
            [
                "coverage_level",
                "retained_rows",
                "fallback_rows",
                "retained_ratio",
                "fallback_ratio",
                "masked_behavior_file",
            ]
        ]
    )
    return f"""# 7G Pre-run Check

| Check item | Result |
|---|---|
| Demand formal config drafts | {demand_configs} configs / {demand_seed_rows} seed rows |
| Coverage formal config drafts | {coverage_configs} configs / {coverage_seed_rows} seed rows |
| Coverage masks generated | {len(mask_summary)} levels |
| Demand scaled route files generated | {len(demand_routes)} levels |
| All config paths exist | {bool(config_exists.all())} |
| Output directories unique | {bool(output_unique)} |
| Log paths unique | {bool(log_unique)} |
| Excluded method families absent from matrix | {bool(no_excluded)} |
| Behavior reward disabled by config generation | true |
| only_signal_control enabled by config generation | true |
| Graph branch disabled | true |
| Confidence branch disabled | true |
| Long training started by this generator | false |

Demand route scaling summary:

{demand_table}

Coverage mask summary:

{coverage_table}
"""


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    columns = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        values = [str(row[col]).replace("\n", " ") for col in df.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def read_status(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def write_smoke_summary() -> None:
    demand_status = read_status(ROOT / "outputs/behavior_signal_summary/7g_demand_sensitivity/demand_smoke_run_status.csv")
    coverage_status = read_status(ROOT / "outputs/behavior_signal_summary/7g_coverage_sensitivity/coverage_smoke_run_status.csv")
    network_status = read_status(ROOT / "outputs/behavior_signal_summary/7g_network_sensitivity/network_smoke_run_status.csv")
    frames = []
    for label, df in [("demand", demand_status), ("coverage", coverage_status), ("network", network_status)]:
        if not df.empty:
            temp = df.copy()
            temp["smoke_group"] = label
            frames.append(temp)
    overview = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    overview_path = REPORT_DIR / "7g_smoke_run_status_overview.csv"
    ensure_dir(overview_path.parent)
    overview.to_csv(overview_path, index=False)

    def counts(df: pd.DataFrame) -> dict[str, int]:
        if df.empty or "status" not in df.columns:
            return {"NOT_RUN": 0}
        return df["status"].value_counts().to_dict()

    demand_counts = counts(demand_status)
    coverage_counts = counts(coverage_status)
    network_counts = counts(network_status)
    demand_pass = bool(not demand_status.empty and set(demand_status["status"]) == {"COMPLETED"})
    coverage_pass = bool(not coverage_status.empty and set(coverage_status["status"]) == {"COMPLETED"})
    network_note = "SKIPPED_FEASIBILITY" if network_status.empty else str(network_counts)
    write_text(
        REPORT_DIR / "7g_smoke_report.md",
        f"""# 7G Smoke Report

| Smoke group | Status counts |
|---|---|
| Demand sensitivity | {demand_counts} |
| Coverage sensitivity | {coverage_counts} |
| Network sensitivity | {network_note} |

Demand smoke pass: {demand_pass}

Coverage smoke pass: {coverage_pass}

Network smoke is intentionally skipped unless the feasibility check is resolved.

The smoke logs should be inspected if any run is not `COMPLETED`. No long training result is claimed by this report.
""",
    )


def next_action_text() -> str:
    return """# 7G Next Action Recommendation

Recommended order:

1. Start 7G-B demand sensitivity 100ep only after demand smoke is fully completed.
2. Start 7G-C coverage sensitivity 100ep after demand sensitivity is complete or deliberately paused.
3. Defer network sensitivity until a verified secondary-network behavior mapping exists.

Do not start all sensitivity families simultaneously. Do not start screening-only graph/confidence branches. Do not treat BG-PPO as the best method unless the sensitivity results support that specific statement.
"""


def prohibited_check_text(report_dir: Path) -> str:
    terms = [
        "BCG-PPO Full main method",
        "Graph mainline",
        "Confidence mainline",
        "new PPO algorithm",
        "significantly outperforms all",
        "state-of-the-art",
        "waiting_time improvement",
        "number_of_stops improvement",
        "reward ranking",
        "delete abnormal seed",
    ]
    hits = []
    for path in report_dir.glob("7g*.md"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for term in terms:
            if term.lower() in text.lower():
                hits.append({"file": rel(path.relative_to(ROOT)), "term": term})
    hit_text = dataframe_to_markdown(pd.DataFrame(hits)) if hits else "No prohibited wording hits in generated 7G-A reports."
    return f"""# 7G Prohibited Wording Check

{hit_text}

Note: configuration keys that disable excluded capabilities are not interpreted as claims that those capabilities are used.
"""


def write_matrix(rows: list[dict[str, Any]]) -> pd.DataFrame:
    matrix = pd.DataFrame(rows)
    ensure_dir(REPORT_DIR)
    matrix.to_csv(MATRIX_CSV, index=False)
    try:
        matrix.to_excel(MATRIX_XLSX, index=False)
    except Exception as exc:
        write_text(REPORT_DIR / "7g_experiment_matrix_xlsx_warning.txt", f"Could not write xlsx: {exc}")
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 7G-A Part C evidence configs and reports.")
    parser.add_argument("--summarize_smoke_only", action="store_true")
    args = parser.parse_args()

    ensure_dir(REPORT_DIR)
    if args.summarize_smoke_only:
        write_smoke_summary()
        write_text(REPORT_DIR / "7g_next_action_recommendation.md", next_action_text())
        return

    demand_routes = generate_demand_sim_configs()
    mask_summary = build_masks(report_dir=REPORT_DIR)
    rows = generate_configs(mask_summary)
    matrix = write_matrix(rows)
    write_runner_scripts()
    write_reports(matrix, demand_routes, mask_summary)
    write_smoke_summary()
    print(f"Generated 7G-A configs and matrix: {MATRIX_CSV}")


if __name__ == "__main__":
    main()
