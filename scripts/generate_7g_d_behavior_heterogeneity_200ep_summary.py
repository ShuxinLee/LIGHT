"""Summarize completed Stage 7G-D behavior-heterogeneity experiments.

This script is read-only with respect to training artifacts. It validates the
36 synthetic 200-episode runs, reuses the audited Stage 7E real-observed
results, and writes cautious tables, diagnostics, figures, and reports.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "behavior_signal_summary" / "7g_behavior_heterogeneity_200ep"
RUN = ROOT / "outputs" / "behavior_signal_7g_behavior_heterogeneity_200ep" / "changsha"
STATUS = OUT / "7g_behavior_heterogeneity_200ep_run_status.csv"
REUSED = ROOT / "outputs" / "behavior_signal_summary" / "bg_ppo_200ep" / "summary_by_seed.csv"
SCENARIO_DIR = ROOT / "data" / "behavior" / "changsha" / "heterogeneity_scenarios"
OBSERVED = ROOT / "data" / "behavior" / "changsha" / "grid_time_style_distribution_changsha4x4_formal_main_subset.csv"
MAPPING = ROOT / "data" / "behavior" / "changsha" / "intersection_grid_mapping.csv"
SCENARIOS = ["calm_dominant", "balanced_high_entropy", "aggressive_dominant", "spatially_heterogeneous", "real_observed"]
SYNTHETIC = SCENARIOS[:-1]
METHODS = ["PPO", "DBH-DRL(PPO)", "BG-PPO"]
METRICS = ["travel_time", "queue", "delay", "throughput"]
LOWER = {"travel_time": True, "queue": True, "delay": True, "throughput": False}
METHOD_MAP = {"PPO": "PPO", "PPO+Concat-BS": "DBH-DRL(PPO)", "PPO+Gate": "BG-PPO"}
SCENARIO_LABELS = {
    "calm_dominant": "Calm-dominant",
    "balanced_high_entropy": "Balanced high-entropy",
    "aggressive_dominant": "Aggressive-dominant",
    "spatially_heterogeneous": "Spatially heterogeneous",
    "real_observed": "Real observed",
}
COLORS = {"PPO": "#0072B2", "DBH-DRL(PPO)": "#D55E00", "BG-PPO": "#009E73"}
FINAL = re.compile(
    r"Final Travel Time is\s*(?P<travel_time>[-+0-9.eE]+),\s*"
    r"mean rewards:\s*(?P<reward>[-+0-9.eE]+),\s*"
    r"queue:\s*(?P<queue>[-+0-9.eE]+),\s*"
    r"delay:\s*(?P<delay>[-+0-9.eE]+),\s*"
    r"throughput:\s*(?P<throughput>[-+0-9.eE]+)",
    re.I,
)
ERRORS = {
    "killed": r"\bkilled\b",
    "typeerror": r"typeerror",
    "cuda_oom": r"cuda.*error|out of memory|\boom\b",
    "traceback": r"traceback",
    "phase_error": r"phase index|phase.*error|index out of range",
    "observation_shape_error": r"observation shape|shape mismatch|dimension mismatch",
    "action_space_error": r"action space|invalid action",
    "reward_shape_error": r"reward shape|reward.*error",
    "behavior_data_error": r"behavior_data.*error|behavior.*exception",
}


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def value(item: object) -> float:
    try:
        return float(item)
    except (TypeError, ValueError):
        return math.nan


def sd(items: pd.Series) -> float:
    values = pd.to_numeric(items, errors="coerce").dropna()
    return float(values.std(ddof=1)) if len(values) > 1 else 0.0


def improvement(method_value: float, baseline_value: float, metric: str) -> float:
    if math.isnan(method_value) or math.isnan(baseline_value) or baseline_value == 0:
        return math.nan
    if LOWER[metric]:
        return (baseline_value - method_value) / abs(baseline_value) * 100.0
    return (method_value - baseline_value) / abs(baseline_value) * 100.0


def relative(path: Path | str) -> str:
    candidate = Path(path)
    try:
        return candidate.relative_to(ROOT).as_posix()
    except ValueError:
        return candidate.as_posix()


def md_table(frame: pd.DataFrame, limit: int = 30) -> str:
    if frame.empty:
        return "No rows available."
    frame = frame.head(limit).copy().map(lambda x: "" if pd.isna(x) else str(x))
    columns = list(frame.columns)
    rows = frame.values.tolist()
    widths = [max(len(c), *(len(row[i]) for row in rows)) for i, c in enumerate(columns)]
    lines = [
        "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(columns)) + " |",
        "| " + " | ".join("-" * width for width in widths) + " |",
    ]
    lines.extend("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(columns))) + " |" for row in rows)
    return "\n".join(lines)


def parse_log(log_path: Path) -> tuple[dict[str, float], dict[str, bool]]:
    text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.exists() else ""
    matches = list(FINAL.finditer(text))
    metrics = {metric: math.nan for metric in METRICS}
    metrics["reward_if_available"] = math.nan
    if matches:
        final = matches[-1].groupdict()
        metrics = {metric: float(final[metric]) for metric in METRICS}
        metrics["reward_if_available"] = float(final["reward"])
    flags = {name: bool(re.search(pattern, text, re.I)) for name, pattern in ERRORS.items()}
    flags.update(
        {
            "episode_200_seen": "episode:200/200" in text,
            "final_test_seen": bool(matches),
            "only_signal_control_seen": "only_signal_control=True" in text,
            "guidance_disabled_seen": "disable_route_guidance=True" in text,
            "reroute_disabled_seen": "disable_reroute=True" in text,
            "assignment_disabled_seen": "disable_dynamic_assignment=True" in text,
            "device_cuda_seen": "device=cuda" in text,
            "behavior_state_file_seen": "[7GDRunner] behavior_state_file=" in text,
            "route_file_seen": "[7GDRunner] route_file=" in text,
            "vtype_file_seen": "[7GDRunner] vtype_file=" in text,
        }
    )
    return metrics, flags


def load_synthetic() -> tuple[pd.DataFrame, pd.DataFrame]:
    status = pd.read_csv(STATUS, dtype=str, encoding="utf-8-sig").fillna("")
    summary, integrity = [], []
    for _, row in status.iterrows():
        log_path, output_dir = ROOT / row["log_path"], ROOT / row["output_dir"]
        metrics, flags = parse_log(log_path)
        error_found = any(flags[name] for name in ERRORS)
        integrity.append(
            {
                "run_name": row["run_name"],
                "scenario_name": row["scenario_name"],
                "method": row["method"],
                "seed": int(row["seed"]),
                "status": row["status"],
                "log_path": relative(log_path),
                "output_dir": relative(output_dir),
                "log_exists": log_path.exists(),
                "output_dir_exists": output_dir.exists(),
                "episode_200_seen": flags["episode_200_seen"],
                "final_test_seen": flags["final_test_seen"],
                "error_found": error_found,
                "only_signal_control_seen": flags["only_signal_control_seen"],
                "guidance_disabled_seen": flags["guidance_disabled_seen"],
                "reroute_disabled_seen": flags["reroute_disabled_seen"],
                "assignment_disabled_seen": flags["assignment_disabled_seen"],
                "device_cuda_seen": flags["device_cuda_seen"],
                "behavior_state_file_seen": flags["behavior_state_file_seen"],
                "route_file_seen": flags["route_file_seen"],
                "vtype_file_seen": flags["vtype_file_seen"],
                **{name: flags[name] for name in ERRORS},
            }
        )
        method = row["method"]
        summary.append(
            {
                "scenario_name": row["scenario_name"],
                "behavior_composition": row["behavior_composition"],
                "method": method,
                "engineering_method": "PPO+Concat-BS" if method == "DBH-DRL(PPO)" else "PPO+Gate" if method == "BG-PPO" else "PPO",
                "config": row["config_name"],
                "seed": int(row["seed"]),
                "episodes": int(row["episodes"]),
                "steps": int(row["steps"]),
                "test_steps": int(row["test_steps"]),
                **metrics,
                "source": "NEW_7G_D_SYNTHETIC_200EP",
                "reuse_source": "",
                "reuse_status": "",
                "status": row["status"],
                "prefix": row["prefix"],
                "log_path": relative(log_path),
                "output_dir": relative(output_dir),
                "notes": "synthetic controlled behavior scenario; final test metrics parsed from log",
            }
        )
    return pd.DataFrame(summary), pd.DataFrame(integrity)


def check_integrity(summary: pd.DataFrame, integrity: pd.DataFrame) -> tuple[bool, str]:
    expected = {(s, m, seed) for s in SYNTHETIC for m in METHODS for seed in (42, 43, 44)}
    actual = set(tuple(row) for row in summary[["scenario_name", "method", "seed"]].itertuples(index=False, name=None))
    needs = [
        "log_exists",
        "output_dir_exists",
        "episode_200_seen",
        "final_test_seen",
        "only_signal_control_seen",
        "guidance_disabled_seen",
        "reroute_disabled_seen",
        "assignment_disabled_seen",
        "route_file_seen",
        "vtype_file_seen",
    ]
    bad = integrity[~integrity[needs].all(axis=1) | integrity["error_found"]]
    issues = []
    if len(summary) != 36 or actual != expected:
        issues.append("The expected 4 scenario x 3 method x 3 seed matrix is incomplete.")
    if set(integrity["status"]) != {"COMPLETED"}:
        issues.append("At least one run status is not COMPLETED.")
    if not bad.empty:
        issues.append("Per-run validation failed: " + ", ".join(bad["run_name"].tolist()))
    if summary[METRICS].apply(pd.to_numeric, errors="coerce").isna().any(axis=None):
        issues.append("At least one final main metric is missing.")
    lines = [
        "# 7G-D Summary Integrity Check",
        "",
        "Expected completed synthetic runs: 36.",
        f"Observed status rows: {len(summary)}.",
        "Reward is preserved only as a within-run training metric and excluded from all main rankings.",
        "",
        "## Per-run validation",
        md_table(integrity.sort_values(["scenario_name", "method", "seed"]), 40),
        "",
        "## Decision",
        "PASS" if not issues else "FAIL",
    ]
    lines.extend(f"- {issue}" for issue in issues)
    return not issues, "\n".join(lines)


def load_reused() -> pd.DataFrame:
    data = pd.read_csv(REUSED, dtype=str, encoding="utf-8-sig").fillna("")
    data = data[data["method"].isin(METHOD_MAP)]
    rows = []
    for _, row in data.iterrows():
        rows.append(
            {
                "scenario_name": "real_observed",
                "behavior_composition": "observed_behavior_subset_with_fallback",
                "method": METHOD_MAP[row["method"]],
                "engineering_method": row["method"],
                "config": row["config"],
                "seed": int(row["seed"]),
                "episodes": 200,
                "steps": 3600,
                "test_steps": 3600,
                "travel_time": value(row["travel_time"]),
                "queue": value(row["queue"]),
                "delay": value(row["delay"]),
                "throughput": value(row["throughput"]),
                "reward_if_available": value(row.get("reward_if_available", math.nan)),
                "source": "REUSED_7E_BG_PPO_200EP",
                "reuse_source": "7E_BG_PPO_200EP",
                "reuse_status": "REUSED_EXISTING_200EP",
                "status": row["status"],
                "prefix": row["prefix"],
                "log_path": row["log_path"],
                "output_dir": "",
                "notes": "reused Stage 7E 200ep real observed result",
            }
        )
    result = pd.DataFrame(rows)
    expected = {(method, seed) for method in METHODS for seed in (42, 43, 44)}
    actual = set(tuple(row) for row in result[["method", "seed"]].itertuples(index=False, name=None))
    if len(result) != 9 or actual != expected or result[METRICS].isna().any(axis=None):
        raise RuntimeError("Real observed reuse set is incomplete or has a missing metric.")
    return result


def ranked_stats(summary: pd.DataFrame) -> pd.DataFrame:
    records = []
    active_scenarios = [
        scenario for scenario in SCENARIOS if scenario in set(summary["scenario_name"])
    ]
    for scenario in active_scenarios:
        for method in METHODS:
            frame = summary[(summary["scenario_name"] == scenario) & (summary["method"] == method)]
            row = {"scenario_name": scenario, "method": method, "n_seeds": len(frame)}
            for metric in METRICS + ["reward_if_available"]:
                vals = pd.to_numeric(frame[metric], errors="coerce")
                row.update(
                    {
                        f"{metric}_mean": float(vals.mean()),
                        f"{metric}_std": sd(vals),
                        f"{metric}_min": float(vals.min()),
                        f"{metric}_max": float(vals.max()),
                    }
                )
            records.append(row)
    result = pd.DataFrame(records)
    blocks = []
    for scenario, frame in result.groupby("scenario_name", sort=False):
        frame = frame.copy()
        score = np.zeros(len(frame))
        for metric in METRICS:
            vals = pd.to_numeric(frame[f"{metric}_mean"], errors="coerce")
            frame[f"{metric}_rank"] = vals.rank(method="min", ascending=LOWER[metric]).astype(int)
            score += np.ones(len(frame)) if vals.max() == vals.min() else ((vals.max() - vals) / (vals.max() - vals.min())).to_numpy() if LOWER[metric] else ((vals - vals.min()) / (vals.max() - vals.min())).to_numpy()
        frame["main_metric_score"] = score / len(METRICS)
        frame["rank_by_main_metrics"] = frame["main_metric_score"].rank(method="min", ascending=False).astype(int)
        blocks.append(frame)
    order = {name: index for index, name in enumerate(SCENARIOS)}
    result = pd.concat(blocks, ignore_index=True)
    return result.assign(order=result["scenario_name"].map(order)).sort_values(["order", "rank_by_main_metrics"]).drop(columns="order")


def make_ablation(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparisons = [
        ("DBH-DRL(PPO)", "PPO", "DBH-DRL(PPO) vs PPO"),
        ("BG-PPO", "DBH-DRL(PPO)", "BG-PPO vs DBH-DRL(PPO)"),
        ("BG-PPO", "PPO", "BG-PPO vs PPO"),
    ]
    records = []
    for scenario in SCENARIOS:
        scenario_data = summary[summary["scenario_name"] == scenario]
        for method, baseline, comparison in comparisons:
            lhs = scenario_data[scenario_data["method"] == method].set_index("seed")
            rhs = scenario_data[scenario_data["method"] == baseline].set_index("seed")
            for seed in sorted(set(lhs.index) & set(rhs.index)):
                row = {"scenario_name": scenario, "comparison": comparison, "method": method, "baseline": baseline, "seed": seed}
                for metric in METRICS:
                    gain = improvement(value(lhs.loc[seed, metric]), value(rhs.loc[seed, metric]), metric)
                    row[f"{metric}_improvement_pct"] = gain
                    row[f"{metric}_improved"] = gain > 0
                row["main_metric_win_count"] = sum(row[f"{metric}_improved"] for metric in METRICS)
                records.append(row)
    by_seed = pd.DataFrame(records)
    summary_rows = []
    for keys, frame in by_seed.groupby(["scenario_name", "comparison", "method", "baseline"], sort=False):
        scenario, comparison, method, baseline = keys
        row = {"scenario_name": scenario, "comparison": comparison, "method": method, "baseline": baseline, "n_seeds": len(frame)}
        for metric in METRICS:
            vals = frame[f"{metric}_improvement_pct"]
            row[f"{metric}_mean_improvement_pct"] = float(vals.mean())
            row[f"{metric}_std_improvement_pct"] = sd(vals)
            row[f"{metric}_seeds_improved"] = int((vals > 0).sum())
            row[f"{metric}_all_3_improved"] = int((vals > 0).sum()) == 3
        row["mean_main_metric_win_count"] = float(frame["main_metric_win_count"].mean())
        row["at_least_two_main_metrics_improved"] = row["mean_main_metric_win_count"] >= 2
        row["travel_time_and_queue_both_improved"] = row["travel_time_mean_improvement_pct"] > 0 and row["queue_mean_improvement_pct"] > 0
        summary_rows.append(row)
    return by_seed, pd.DataFrame(summary_rows)


def scenario_characteristics() -> pd.DataFrame:
    rows = []
    for scenario in SYNTHETIC:
        path = SCENARIO_DIR / f"behavior_state_{scenario}.csv"
        data = pd.read_csv(path)
        by_inter = data.groupby("intersection_id")[["p_calm", "p_neutral", "p_aggressive"]].mean()
        rows.append(
            {
                "scenario_name": scenario,
                "scenario_type": "SYNTHETIC_CONTROLLED_SCENARIO",
                "p_calm": data["p_calm"].mean(),
                "p_neutral": data["p_neutral"].mean(),
                "p_aggressive": data["p_aggressive"].mean(),
                "aggressive_share": data["p_aggressive"].mean(),
                "entropy": data["behavior_entropy"].mean(),
                "entropy_level": "high" if data["behavior_entropy"].mean() >= 1 else "moderate",
                "spatial_heterogeneity_indicator": by_inter.std(ddof=0).mean(),
                "behavior_state_rows": len(data),
                "fallback_ratio": 0.0,
                "scenario_source": relative(path),
            }
        )
    data = pd.read_csv(OBSERVED)
    calm, neutral, aggressive = data["calm_share"].mean(), data["neutral_share"].mean(), data["aggressive_share"].mean()
    entropy = -sum(part * math.log(max(part, 1e-12)) for part in (calm, neutral, aggressive))
    by_grid = data.groupby(["grid_x", "grid_y"])[["calm_share", "neutral_share", "aggressive_share"]].mean()
    mapped = len(pd.read_csv(MAPPING)[["grid_x", "grid_y"]].drop_duplicates())
    rows.append(
        {
            "scenario_name": "real_observed",
            "scenario_type": "REUSED_OBSERVED_BEHAVIOR_WITH_FALLBACK",
            "p_calm": calm,
            "p_neutral": neutral,
            "p_aggressive": aggressive,
            "aggressive_share": aggressive,
            "entropy": entropy,
            "entropy_level": "observed",
            "spatial_heterogeneity_indicator": by_grid.std(ddof=0).mean(),
            "behavior_state_rows": len(data),
            "fallback_ratio": 1 - len(data) / (mapped * 5),
            "scenario_source": relative(OBSERVED),
        }
    )
    result = pd.DataFrame(rows)
    order = {item: index for index, item in enumerate(SCENARIOS)}
    return result.assign(order=result["scenario_name"].map(order)).sort_values("order").drop(columns="order")


def scenario_validity() -> tuple[bool, str]:
    audit_files = {
        "feasibility": OUT / "7g_d_behavior_feasibility_audit.md",
        "profiles": OUT / "behavior_vehicle_profile_definition.md",
        "scenarios": OUT / "behavior_scenario_definition.md",
        "reuse": OUT / "real_observed_reuse_audit.md",
    }
    text = {name: path.read_text(encoding="utf-8", errors="ignore") if path.exists() else "" for name, path in audit_files.items()}
    checks = {
        "feasibility_pass": "Decision:" in text["feasibility"] and "PASS" in text["feasibility"],
        "vehicle_dynamics_and_state": "both vehicle dynamics and behavior-state inputs" in text["feasibility"],
        "not_observation_only": "not an observation-only perturbation" in text["feasibility"],
        "synthetic_profiles_marked": "SYNTHETIC_CONTROLLED_PROFILE" in text["profiles"],
        "synthetic_scenarios_marked": "SYNTHETIC_CONTROLLED_SCENARIO" in text["scenarios"],
        "real_observed_reused": "REUSED_EXISTING_200EP" in text["reuse"],
    }
    route_rows = []
    for scenario in SYNTHETIC:
        path = ROOT / "data" / "sumo" / "changsha4x4" / "heterogeneity_scenarios" / f"{scenario}_route_equivalence_audit.md"
        contents = path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""
        passed = (
            "Decision:" in contents
            and "PASS" in contents
            and "Vehicle IDs unchanged: True" in contents
            and "Depart time and route edges unchanged: True" in contents
            and "vType definitions are changed." in contents
        )
        route_rows.append({"scenario_name": scenario, "audit_path": relative(path), "route_equivalence_pass": passed})
    routes = pd.DataFrame(route_rows)
    passed = all(checks.values()) and routes["route_equivalence_pass"].all()
    lines = [
        "# Behavior Scenario Validity Audit",
        "",
        "Decision: PASS" if passed else "Decision: SCENARIO_VALIDITY_LIMITED_OBSERVATION_ONLY",
        "",
        "Controlled synthetic scenarios synchronize vehicle behavior parameters with behavior-state inputs.",
        "Vehicle identifiers, OD, route edges, departure timing, and total flow are held fixed.",
        "Synthetic profiles are not presented as field-calibrated parameters.",
        "",
        "## Evidence checks",
        md_table(pd.DataFrame([checks])),
        "",
        "## Route and vType audits",
        md_table(routes),
    ]
    return passed, "\n".join(lines)


def adaptability(ablation: pd.DataFrame, chars: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    dbh = ablation[ablation["comparison"] == "DBH-DRL(PPO) vs PPO"].merge(chars, on="scenario_name", how="left")
    gate = ablation[ablation["comparison"] == "BG-PPO vs DBH-DRL(PPO)"][
        ["scenario_name", *[f"{metric}_mean_improvement_pct" for metric in METRICS]]
    ]
    gate = gate.rename(columns={f"{metric}_mean_improvement_pct": f"gate_vs_concat_{metric}_improvement_pct" for metric in METRICS})
    dbh = dbh.merge(gate, on="scenario_name", how="left")
    dbh["positive_main_metric_count"] = sum(dbh[f"{metric}_mean_improvement_pct"] > 0 for metric in METRICS)
    synthetic = dbh[dbh["scenario_name"].isin(SYNTHETIC)]
    lines = ["# Behavior Adaptability Interpretation", "", "Associations are descriptive across synthetic controlled scenarios; they are not powered statistical tests.", ""]
    for feature in ("aggressive_share", "entropy", "spatial_heterogeneity_indicator"):
        for metric in METRICS:
            corr = synthetic[feature].corr(synthetic[f"{metric}_mean_improvement_pct"])
            lines.append(f"- r({feature}, DBH {metric} improvement) = {corr:.3f}.")
    ordered = dbh.sort_values("positive_main_metric_count", ascending=False)
    lines.extend(["", f"Most supportive scenario by positive-metric count: {ordered.iloc[0]['scenario_name']}.", f"Least supportive scenario by positive-metric count: {ordered.iloc[-1]['scenario_name']}.", "A throughput-only change is treated as a trade-off when travel time or queue deteriorates."])
    return dbh, "\n".join(lines)


def robust_stats(ranks: pd.DataFrame, ablation: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    rows = []
    for method in METHODS:
        frame = ranks[ranks["method"] == method]
        row = {
            "method": method,
            "n_scenarios": len(frame),
            "mean_main_rank": frame["rank_by_main_metrics"].mean(),
            "rank_variance": frame["rank_by_main_metrics"].var(ddof=0),
            "best_case_rank": frame["rank_by_main_metrics"].min(),
            "worst_case_rank": frame["rank_by_main_metrics"].max(),
            "scenario_win_count": int((frame["rank_by_main_metrics"] == 1).sum()),
        }
        for metric in METRICS:
            row[f"{metric}_cv"] = frame[f"{metric}_mean"].std(ddof=1) / frame[f"{metric}_mean"].mean()
        if method == "PPO":
            row["worst_case_degradation_relative_to_ppo_pct"] = 0.0
        else:
            data = ablation[ablation["comparison"] == f"{method} vs PPO"]
            row["worst_case_degradation_relative_to_ppo_pct"] = min(value(item[f"{metric}_mean_improvement_pct"]) for _, item in data.iterrows() for metric in METRICS)
        rows.append(row)
    result = pd.DataFrame(rows).sort_values(["mean_main_rank", "method"])
    return result, f"# Cross-scenario Robustness Interpretation\n\nEach scenario is ranked internally because controlled vehicle dynamics differ. Lowest mean internal rank: {result.iloc[0]['method']}."


def read_diagnostic(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, on_bad_lines="skip", low_memory=False)


def mechanism(integrity: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], str]:
    gate_rows, action_rows, inter_rows, availability, raw = [], [], [], [], {}
    for scenario in SYNTHETIC:
        folder = RUN / "diagnostics" / f"exp_7g_behavior_200ep_{scenario}_bg_ppo"
        paths = {"gate": folder / "gate_diagnostics.csv", "action": folder / "action_diagnostics.csv", "intersection": folder / "intersection_metric_diagnostics.csv"}
        for kind, path in paths.items():
            available = path.exists()
            availability.append({"scenario_name": scenario, "diagnostic": kind, "status": "AVAILABLE" if available else "UNAVAILABLE_IN_LOG", "rows": len(read_diagnostic(path)) if available else 0})
        if paths["gate"].exists():
            data = read_diagnostic(paths["gate"])
            raw[scenario] = data
            vals = pd.to_numeric(data["gate_mean"], errors="coerce")
            gate_rows.append(
                {
                    "scenario_name": scenario,
                    "rows": len(data),
                    "gate_mean": vals.mean(),
                    "gate_std_over_records": sd(vals),
                    "gate_min": vals.min(),
                    "gate_max": vals.max(),
                    "gate_nonconstant": bool(vals.max() > vals.min()),
                    "behavior_entropy_mean": pd.to_numeric(data["behavior_entropy"], errors="coerce").mean(),
                    "aggressive_share_mean": pd.to_numeric(data["p_aggressive"], errors="coerce").mean(),
                    "default_behavior_rate": data["is_default"].astype(str).str.lower().eq("true").mean(),
                    "intersection_count": data["intersection_id"].nunique(),
                }
            )
        if paths["action"].exists():
            data = read_diagnostic(paths["action"])
            phases = pd.to_numeric(data["selected_phase"], errors="coerce").dropna()
            for phase, count in phases.value_counts().sort_index().items():
                action_rows.append({"scenario_name": scenario, "record_type": "phase_share", "selected_phase": int(phase), "value": count / len(phases), "count": int(count)})
            action_rows.append({"scenario_name": scenario, "record_type": "phase_switch_rate", "selected_phase": math.nan, "value": pd.to_numeric(data["phase_switch"], errors="coerce").mean(), "count": len(data)})
        if paths["intersection"].exists():
            data = read_diagnostic(paths["intersection"])
            row = {"scenario_name": scenario, "rows": len(data)}
            for metric in ("queue", "delay", "pressure_if_available", "throughput_if_available"):
                vals = pd.to_numeric(data[metric], errors="coerce")
                row[f"{metric}_mean"] = vals.mean() if vals.notna().any() else math.nan
                row[f"{metric}_available"] = vals.notna().any()
            inter_rows.append(row)
    gate, action, inter, avail = pd.DataFrame(gate_rows), pd.DataFrame(action_rows), pd.DataFrame(inter_rows), pd.DataFrame(availability)
    loaded = integrity.groupby("scenario_name")[["behavior_state_file_seen", "route_file_seen", "vtype_file_seen"]].all().reset_index()
    text = "\n".join(["# Mechanism Diagnostics Summary", "", "Graph diagnostics: GRAPH_DISABLED_BY_DESIGN.", "Gate and action diagnostics are descriptive and do not rank methods.", "", "## Availability", md_table(avail, 20), "", "## Scenario input loading", md_table(loaded, 10), "", "## Gate response", md_table(gate.round(6), 10) if not gate.empty else "UNAVAILABLE_IN_LOG"])
    return gate, action, inter, avail, raw, text


def paired(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparisons = [("DBH-DRL(PPO)", "PPO"), ("BG-PPO", "PPO"), ("BG-PPO", "DBH-DRL(PPO)")]
    rows = []
    for scenario in SCENARIOS:
        data = summary[summary["scenario_name"] == scenario]
        for method, baseline in comparisons:
            left, right = data[data["method"] == method].set_index("seed"), data[data["method"] == baseline].set_index("seed")
            for seed in sorted(set(left.index) & set(right.index)):
                row = {"scenario_name": scenario, "method": method, "baseline": baseline, "seed": seed}
                for metric in METRICS:
                    raw = value(left.loc[seed, metric]) - value(right.loc[seed, metric])
                    adjusted = -raw if LOWER[metric] else raw
                    row[f"{metric}_raw_difference"] = raw
                    row[f"{metric}_direction_adjusted_difference"] = adjusted
                    row[f"{metric}_method_better"] = adjusted > 0
                rows.append(row)
    by_seed = pd.DataFrame(rows)
    aggregate = []
    for keys, data in by_seed.groupby(["scenario_name", "method", "baseline"], sort=False):
        scenario, method, baseline = keys
        row = {"scenario_name": scenario, "method": method, "baseline": baseline, "n_seeds": len(data)}
        for metric in METRICS:
            vals = data[f"{metric}_direction_adjusted_difference"]
            row[f"{metric}_mean_direction_adjusted_difference"] = vals.mean()
            row[f"{metric}_std_direction_adjusted_difference"] = sd(vals)
            row[f"{metric}_win_count"] = int((vals > 0).sum())
            row[f"{metric}_all_3_same_direction"] = int((vals > 0).sum()) in (0, 3)
        aggregate.append(row)
    return by_seed, pd.DataFrame(aggregate)


def style() -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9, "legend.fontsize": 8, "legend.frameon": False, "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.15})


def save(fig: plt.Figure, name: str) -> None:
    directory = OUT / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def figures(ranks: pd.DataFrame, gains: pd.DataFrame, chars: pd.DataFrame, adapts: pd.DataFrame, raw_gate: dict[str, pd.DataFrame], actions: pd.DataFrame) -> None:
    x, width = np.arange(len(SCENARIOS)), 0.24
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.8))
    for axis, metric in zip(axes.flat, METRICS):
        for index, method in enumerate(METHODS):
            data = ranks[ranks["method"] == method].set_index("scenario_name").reindex(SCENARIOS)
            axis.bar(x + (index - 1) * width, data[f"{metric}_mean"], width, yerr=data[f"{metric}_std"], capsize=2, label=method, color=COLORS[method], edgecolor="white")
        axis.set_title(metric.replace("_", " ").title())
        axis.set_xticks(x)
        axis.set_xticklabels([SCENARIO_LABELS[item] for item in SCENARIOS], rotation=20, ha="right")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("7G-D controlled behavior scenarios, mean plus SD, n=3", y=1.1)
    fig.tight_layout()
    save(fig, "fig_7g_d_main_metrics_by_scenario")

    for comparison, name, title in (("DBH-DRL(PPO) vs PPO", "fig_7g_d_ablation_gain_by_scenario", "DBH-DRL(PPO) improvement versus PPO"), ("BG-PPO vs DBH-DRL(PPO)", "fig_7g_d_gate_effect_by_scenario", "BG-PPO improvement versus DBH-DRL(PPO)")):
        data = gains[gains["comparison"] == comparison].set_index("scenario_name").reindex(SCENARIOS)
        fig, axis = plt.subplots(figsize=(8.3, 3.5))
        for index, metric in enumerate(METRICS):
            axis.bar(x + (index - 1.5) * 0.18, data[f"{metric}_mean_improvement_pct"], 0.18, label=metric.replace("_", " ").title(), edgecolor="white")
        axis.axhline(0, color="#555555", linewidth=0.8)
        axis.set_xticks(x)
        axis.set_xticklabels([SCENARIO_LABELS[item] for item in SCENARIOS], rotation=18, ha="right")
        axis.set_ylabel("Mean improvement (%)")
        axis.set_title(title)
        axis.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2))
        fig.tight_layout()
        save(fig, name)

    data, bottom = chars.set_index("scenario_name").reindex(SCENARIOS), np.zeros(len(SCENARIOS))
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.3), gridspec_kw={"width_ratios": [1.35, 1]})
    for column, label, color in (("p_calm", "Calm", "#56B4E9"), ("p_neutral", "Neutral", "#E69F00"), ("p_aggressive", "Aggressive", "#D55E00")):
        axes[0].bar(x, data[column], bottom=bottom, label=label, color=color, edgecolor="white")
        bottom += data[column].to_numpy()
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Behavior composition")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([SCENARIO_LABELS[item] for item in SCENARIOS], rotation=20, ha="right")
    axes[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    axes[1].bar(x - 0.17, data["entropy"], 0.34, label="Entropy", color="#009E73")
    axes[1].bar(x + 0.17, data["spatial_heterogeneity_indicator"], 0.34, label="Spatial heterogeneity", color="#CC79A7")
    axes[1].set_title("Scenario characteristics")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([SCENARIO_LABELS[item] for item in SCENARIOS], rotation=20, ha="right")
    axes[1].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.tight_layout()
    save(fig, "fig_7g_d_behavior_characteristics")

    data = adapts.set_index("scenario_name").reindex(SCENARIOS)
    matrix = np.array([data[f"{metric}_mean_improvement_pct"].to_numpy() for metric in METRICS]).T
    bound = max(0.5, float(np.nanmax(np.abs(matrix))))
    fig, axis = plt.subplots(figsize=(7.2, 3.6))
    image = axis.imshow(matrix, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
    axis.set_xticks(range(len(METRICS)))
    axis.set_xticklabels([metric.replace("_", " ").title() for metric in METRICS])
    axis.set_yticks(range(len(SCENARIOS)))
    axis.set_yticklabels([SCENARIO_LABELS[item] for item in SCENARIOS])
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axis, label="DBH-DRL(PPO) improvement versus PPO (%)")
    fig.tight_layout()
    save(fig, "fig_7g_d_adaptability_heatmap")

    fig, axis = plt.subplots(figsize=(7.5, 3.5))
    for method, marker in (("PPO", "o"), ("DBH-DRL(PPO)", "s"), ("BG-PPO", "^")):
        data = ranks[ranks["method"] == method].set_index("scenario_name").reindex(SCENARIOS)
        axis.plot(x, data["rank_by_main_metrics"], marker=marker, label=method, color=COLORS[method])
    axis.set_xticks(x)
    axis.set_xticklabels([SCENARIO_LABELS[item] for item in SCENARIOS], rotation=18, ha="right")
    axis.set_yticks([1, 2, 3])
    axis.invert_yaxis()
    axis.set_ylabel("Internal scenario rank (1 is best)")
    axis.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.tight_layout()
    save(fig, "fig_7g_d_rank_stability")

    arrays, labels = [], []
    for scenario in SYNTHETIC:
        if scenario in raw_gate:
            vals = pd.to_numeric(raw_gate[scenario]["gate_mean"], errors="coerce").dropna()
            arrays.append(vals.sample(min(len(vals), 10000), random_state=42).to_numpy())
            labels.append(SCENARIO_LABELS[scenario])
    if arrays:
        fig, axis = plt.subplots(figsize=(7.2, 3.6))
        boxes = axis.boxplot(arrays, labels=labels, patch_artist=True, showfliers=False)
        for box in boxes["boxes"]:
            box.set_facecolor("#009E73")
            box.set_alpha(0.75)
        axis.set_ylabel("Gate mean")
        axis.set_title("BG-PPO gate distribution by scenario")
        axis.tick_params(axis="x", rotation=16)
        fig.tight_layout()
        save(fig, "fig_7g_d_gate_distribution_by_scenario")

    phases = actions[actions["record_type"] == "phase_share"]
    if not phases.empty:
        pivot = phases.pivot_table(index="scenario_name", columns="selected_phase", values="value", aggfunc="sum", fill_value=0).reindex(SYNTHETIC)
        fig, axis = plt.subplots(figsize=(7.5, 3.6))
        bottom = np.zeros(len(pivot))
        for index, phase in enumerate(pivot.columns):
            axis.bar(range(len(pivot)), pivot[phase], bottom=bottom, label=f"Phase {int(phase)}", edgecolor="white")
            bottom += pivot[phase].to_numpy()
        axis.set_ylim(0, 1)
        axis.set_xticks(range(len(pivot)))
        axis.set_xticklabels([SCENARIO_LABELS[item] for item in SYNTHETIC], rotation=18, ha="right")
        axis.set_ylabel("Selected phase share")
        axis.legend(ncol=min(4, len(pivot.columns)), loc="upper center", bbox_to_anchor=(0.5, 1.2))
        fig.tight_layout()
        save(fig, "fig_7g_d_action_distribution_by_scenario")


def decision(ranks: pd.DataFrame, gains: pd.DataFrame) -> tuple[str, str]:
    table_rank = ranks.pivot(index="scenario_name", columns="method", values="rank_by_main_metrics")
    dbh = gains[gains["comparison"] == "DBH-DRL(PPO) vs PPO"].set_index("scenario_name")
    wins = sum(
        table_rank.loc[scenario, "DBH-DRL(PPO)"] < table_rank.loc[scenario, "PPO"]
        and dbh.loc[scenario, "travel_time_mean_improvement_pct"] >= 0
        and dbh.loc[scenario, "queue_mean_improvement_pct"] >= 0
        for scenario in SCENARIOS
    )
    high = any(
        table_rank.loc[scenario, "DBH-DRL(PPO)"] < table_rank.loc[scenario, "PPO"]
        and dbh.loc[scenario, "travel_time_mean_improvement_pct"] >= 0
        and dbh.loc[scenario, "queue_mean_improvement_pct"] >= 0
        for scenario in ("aggressive_dominant", "spatially_heterogeneous")
    )
    if wins >= 3:
        result = "SUPPORT_DBH_DRL_AS_MAIN_METHOD"
    elif high:
        result = "SUPPORT_DBH_DRL_AS_CONDITIONAL_METHOD"
    elif any(dbh[f"{metric}_mean_improvement_pct"].gt(0).any() for metric in METRICS):
        result = "SUPPORT_BEHAVIOR_STATE_AS_DIAGNOSTIC_FEATURE_ONLY"
    else:
        result = "NOT_SUPPORT_CURRENT_DBH_DRL"
    return result, f"# Paper Framing Decision\n\nDecision: {result}.\n\nDBH-DRL(PPO) has a safer internal scenario advantage over PPO in {wins} of 5 scenarios. The decision uses four main traffic-control metrics; reward is excluded. Results remain bounded to the tested network, three seeds, and synthetic controlled driver profiles."


def prohibited(paths: list[Path]) -> str:
    patterns = {
        "overclaim_all_methods": r"significantly superior to all methods|显著优于所有方法",
        "sweep_claim": r"全面碾压",
        "state_of_the_art": r"state-of-the-art",
        "optimal_algorithm": r"optimal algorithm",
        "new_ppo": r"new PPO algorithm|新 PPO 算法",
        "graph_claim": r"graph improves",
        "confidence_claim": r"confidence improves",
        "reward_ranking": r"reward.*rank|rank.*reward",
        "seed_deletion": r"删除异常 seed|drop.*seed",
        "fabricated_curve": r"伪造训练曲线|fabricated training curve",
    }
    hits = []
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""
        for name, pattern in patterns.items():
            for line in text.splitlines():
                if not re.search(pattern, line, re.I):
                    continue
                if name == "reward_ranking" and (
                    "excluded" in line.lower() or "not used" in line.lower()
                ):
                    continue
                hits.append(f"- {relative(path)}: {name}")
    return "\n".join(["# Prohibited Wording Check", "", "Result: PASS. No prohibited overclaim wording found."] if not hits else ["# Prohibited Wording Check", "", "Result: REVIEW_REQUIRED", *hits])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    synthetic, integrity = load_synthetic()
    integrity.to_csv(OUT / "7g_d_summary_integrity_detail.csv", index=False)
    passed, report = check_integrity(synthetic, integrity)
    write(OUT / "7g_d_summary_integrity_check.md", report)
    if not passed:
        raise SystemExit("Integrity check failed; no summary produced.")
    valid, validity = scenario_validity()
    write(OUT / "behavior_scenario_validity_audit.md", validity)
    if not valid:
        raise SystemExit("Scenario validity failed; no summary produced.")
    reused = load_reused()
    synthetic.to_csv(OUT / "summary_by_seed_synthetic_only.csv", index=False)
    all_runs = pd.concat([synthetic, reused], ignore_index=True)
    order = {name: index for index, name in enumerate(SCENARIOS)}
    all_runs = all_runs.assign(order=all_runs["scenario_name"].map(order)).sort_values(["order", "method", "seed"]).drop(columns="order")
    all_runs.to_csv(OUT / "summary_by_seed_with_real_observed.csv", index=False)
    synthetic_stats, stats = ranked_stats(synthetic), ranked_stats(all_runs)
    synthetic_stats.to_csv(OUT / "summary_mean_std_synthetic_only.csv", index=False)
    stats.to_csv(OUT / "summary_mean_std_with_real_observed.csv", index=False)
    synthetic_stats.to_csv(OUT / "scenario_method_ranking_synthetic_only.csv", index=False)
    stats.to_csv(OUT / "scenario_method_ranking_with_real_observed.csv", index=False)
    write(OUT / "ranking_explanation.md", "# Scenario Ranking Explanation\n\nEach scenario is ranked independently using lower travel time, lower queue, lower delay, and higher throughput. The equal-weight composite is descriptive. Reward is excluded. Results with three seeds are trends rather than significance claims.")
    ablation_seed, gains = make_ablation(all_runs)
    ablation_seed.to_csv(OUT / "ablation_by_seed.csv", index=False)
    gains.to_csv(OUT / "ablation_mean_std.csv", index=False)
    write(OUT / "ablation_interpretation.md", "# Ablation Interpretation\n\nPositive values mean better metric direction for the named method. Improvements below 0.5 percent are not over-interpreted. Throughput-only gains are explicit trade-offs when travel time or queue deteriorates.\n\n" + md_table(gains.round(5), 20))
    chars = scenario_characteristics()
    chars.to_csv(OUT / "scenario_behavior_characteristics.csv", index=False)
    adapt, adapt_text = adaptability(gains, chars)
    adapt.to_csv(OUT / "behavior_adaptability_analysis.csv", index=False)
    write(OUT / "behavior_adaptability_interpretation.md", adapt_text)
    robust, robust_text = robust_stats(stats, gains)
    robust.to_csv(OUT / "method_robustness_across_scenarios.csv", index=False)
    write(OUT / "method_robustness_interpretation.md", robust_text)
    gate, actions, intersections, availability, raw_gate, mechanism_text = mechanism(integrity)
    gate.to_csv(OUT / "gate_by_scenario_summary.csv", index=False)
    actions.to_csv(OUT / "action_by_scenario_summary.csv", index=False)
    intersections.to_csv(OUT / "intersection_metric_by_scenario_summary.csv", index=False)
    availability.to_csv(OUT / "mechanism_diagnostic_availability.csv", index=False)
    write(OUT / "mechanism_diagnostics_summary.md", mechanism_text)
    pair, seed_robust = paired(all_runs)
    pair.to_csv(OUT / "paired_seed_difference.csv", index=False)
    seed_robust.to_csv(OUT / "seed_robustness_analysis.csv", index=False)
    write(OUT / "seed_robustness_interpretation.md", "# Seed Robustness Interpretation\n\nPaired differences align identical seeds within a scenario. Positive direction-adjusted values favor the named method. n=3 has low statistical power, so no null-hypothesis claim is made.")
    figures(stats, gains, chars, adapt, raw_gate, actions)
    frame, decision_text = decision(stats, gains)
    write(OUT / "paper_framing_decision.md", decision_text)
    next_stage = "8A-DBH-DRL-Manuscript-Rebuild" if frame in ("SUPPORT_DBH_DRL_AS_MAIN_METHOD", "SUPPORT_DBH_DRL_AS_CONDITIONAL_METHOD") else "7G-C coverage sensitivity summary or coverage 200ep" if frame == "SUPPORT_BEHAVIOR_STATE_AS_DIAGNOSTIC_FEATURE_ONLY" else "7H-Method-Revision-DBH-DRL-v2"
    write(OUT / "next_stage_recommendation.md", f"# Next-stage Recommendation\n\nRecommended stage: {next_stage}.\n\nNo new training is launched by this analysis.")
    dbh_gain = gains[gains["comparison"] == "DBH-DRL(PPO) vs PPO"]
    gate_gain = gains[gains["comparison"] == "BG-PPO vs DBH-DRL(PPO)"]
    summary_text = "\n".join(
        [
            "# 7G-D Driving-Behavior-Heterogeneity Sensitivity 200ep Summary",
            "",
            "## 1. Experiment completion",
            "All 36 synthetic controlled-scenario runs completed. The real observed scenario reuses the audited Stage 7E 200ep set.",
            "",
            "## 2. Scenario validity",
            "PASS: vehicle dynamics and behavior state changed together while OD and route paths remained fixed.",
            "Synthetic profiles are controlled settings, not field-calibrated parameters.",
            "",
            "## 3. Behavior scenarios",
            "The analysis covers calm-dominant, balanced high-entropy, aggressive-dominant, spatially heterogeneous, and reused real-observed behavior settings.",
            "",
            "## 4. Main results by scenario",
            md_table(
                stats[
                    [
                        "scenario_name",
                        "method",
                        "travel_time_mean",
                        "queue_mean",
                        "delay_mean",
                        "throughput_mean",
                        "rank_by_main_metrics",
                    ]
                ].round(5),
                20,
            ),
            "",
            "## 5. DBH-DRL(PPO) versus PPO",
            md_table(
                dbh_gain[
                    [
                        "scenario_name",
                        "travel_time_mean_improvement_pct",
                        "queue_mean_improvement_pct",
                        "delay_mean_improvement_pct",
                        "throughput_mean_improvement_pct",
                        "travel_time_and_queue_both_improved",
                    ]
                ].round(5),
                10,
            ),
            "",
            "## 6. BG-PPO versus DBH-DRL(PPO)",
            md_table(
                gate_gain[
                    [
                        "scenario_name",
                        "travel_time_mean_improvement_pct",
                        "queue_mean_improvement_pct",
                        "delay_mean_improvement_pct",
                        "throughput_mean_improvement_pct",
                    ]
                ].round(5),
                10,
            ),
            "",
            "## 7. Behavior adaptability",
            "The scenario-level associations are descriptive only. The adaptability table retains aggressive share, entropy, spatial heterogeneity, and each metric-direction improvement.",
            "",
            "## 8. Mechanism diagnostics",
            "Gate/action interpretations use available diagnostics only. A non-constant gate does not, by itself, establish a control advantage.",
            "",
            "## 9. Robustness across scenarios",
            md_table(robust.round(5), 10),
            "",
            "## 10. Implication for the DBH-DRL framework",
            f"Paper framing decision: {frame}.",
            "Reward is excluded from cross-method ranking.",
            "",
            "## 11. Limitations",
            "Claims remain bounded to fixed-route signal-phase control, one network, three seeds, controlled synthetic driver profiles, and the observed behavior fallback coverage.",
        ]
    )
    summary_path = OUT / "7g_d_behavior_heterogeneity_200ep_summary_report.md"
    write(summary_path, summary_text)
    docs = [OUT / "7g_d_summary_integrity_check.md", OUT / "behavior_scenario_validity_audit.md", OUT / "ranking_explanation.md", OUT / "ablation_interpretation.md", OUT / "behavior_adaptability_interpretation.md", OUT / "method_robustness_interpretation.md", OUT / "mechanism_diagnostics_summary.md", OUT / "seed_robustness_interpretation.md", OUT / "paper_framing_decision.md", OUT / "next_stage_recommendation.md", summary_path]
    write(OUT / "prohibited_wording_check.md", prohibited(docs))
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
