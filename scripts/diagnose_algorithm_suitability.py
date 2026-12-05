"""Diagnose algorithm suitability after Changsha 100ep/200ep formal runs.

The script is read-only with respect to experiment results and algorithm code.
It generates CSV/Markdown artifacts for Stage 5F: why DQN+Behavior State is
stronger in the current results, why BHA-DDQN is not yet suitable as the main
method, which algorithms are available in the repository, and what to test next.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_100 = ROOT / "outputs" / "behavior_signal_summary" / "formal_main_wsl_gpu_libsumo"
SUMMARY_200 = ROOT / "outputs" / "behavior_signal_summary" / "formal_main_wsl_gpu_libsumo_extend_200ep"
OUTPUT_DIR = ROOT / "outputs" / "behavior_signal_summary" / "algorithm_diagnosis"
SUBSET_REPORT = ROOT / "outputs" / "behavior_signal_summary" / "changsha4x4_formal_main_behavior_subset_report.txt"

METHOD_DQN = "DQN"
METHOD_BS = "DQN + Behavior State"
METHOD_BR = "DQN + Behavior State + Reward"
METHOD_BHA = "BHA-DDQN"
LEARNING_METHODS = [METHOD_DQN, METHOD_BS, METHOD_BR, METHOD_BHA]
METRICS = [
    "average_queue_length",
    "average_delay",
    "average_waiting_time",
    "throughput",
    "average_travel_time",
    "average_reward",
    "number_of_stops",
]
COST_METRICS = {
    "average_queue_length",
    "average_delay",
    "average_waiting_time",
    "average_travel_time",
    "number_of_stops",
}
PRIMARY_METRICS = ["average_delay", "average_queue_length", "average_travel_time", "throughput"]


def read_csv_or_empty(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def parse_kv_report(path: Path) -> Dict[str, str]:
    result: Dict[str, str] = {}
    if not path.exists():
        return result
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def percent_improvement(new_value: float, base_value: float, metric: str) -> float:
    if pd.isna(new_value) or pd.isna(base_value) or base_value == 0:
        return math.nan
    if metric in COST_METRICS:
        return (base_value - new_value) / abs(base_value) * 100.0
    return (new_value - base_value) / abs(base_value) * 100.0


def paired_seed_improvements(by_seed: pd.DataFrame, base: str, new: str, metric: str) -> List[float]:
    base_values = by_seed[by_seed["experiment_name"] == base].set_index("seed")[metric]
    new_values = by_seed[by_seed["experiment_name"] == new].set_index("seed")[metric]
    paired = pd.concat([base_values.rename("base"), new_values.rename("new")], axis=1).dropna()
    return [percent_improvement(float(row["new"]), float(row["base"]), metric) for _, row in paired.iterrows()]


def metric_mean(mean_std: pd.DataFrame, method: str, metric: str) -> float:
    rows = mean_std[mean_std["experiment_name"] == method]
    if rows.empty:
        return math.nan
    return float(rows.iloc[0][f"{metric}_mean"])


def metric_std(mean_std: pd.DataFrame, method: str, metric: str) -> float:
    rows = mean_std[mean_std["experiment_name"] == method]
    if rows.empty:
        return math.nan
    return float(rows.iloc[0][f"{metric}_std"])


def build_dqn_bs_advantage(by_seed: pd.DataFrame, mean_std: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for metric in METRICS:
        base_mean = metric_mean(mean_std, METHOD_DQN, metric)
        bs_mean = metric_mean(mean_std, METHOD_BS, metric)
        base_std = metric_std(mean_std, METHOD_DQN, metric)
        bs_std = metric_std(mean_std, METHOD_BS, metric)
        seed_imps = paired_seed_improvements(by_seed, METHOD_DQN, METHOD_BS, metric)
        improved_count = sum(value > 0 for value in seed_imps if not pd.isna(value))
        rows.append(
            {
                "diagnosis_item": "metric_improvement",
                "metric": metric,
                "dqn_mean": base_mean,
                "dqn_bs_mean": bs_mean,
                "mean_improvement_percent": percent_improvement(bs_mean, base_mean, metric),
                "improved_seed_count": improved_count,
                "n_seeds": len(seed_imps),
                "seed_consistent": improved_count == len(seed_imps),
                "dqn_std": base_std,
                "dqn_bs_std": bs_std,
                "std_reduced": bs_std < base_std if not pd.isna(bs_std) and not pd.isna(base_std) else False,
                "single_seed_only": improved_count == 1,
                "interpretation": "Behavior state improves this metric consistently." if improved_count == len(seed_imps) else "Effect is not seed-consistent.",
            }
        )
    rows.extend(
        [
            {
                "diagnosis_item": "intersection_time_effect",
                "metric": "not_available",
                "dqn_mean": math.nan,
                "dqn_bs_mean": math.nan,
                "mean_improvement_percent": math.nan,
                "improved_seed_count": math.nan,
                "n_seeds": math.nan,
                "seed_consistent": False,
                "dqn_std": math.nan,
                "dqn_bs_std": math.nan,
                "std_reduced": False,
                "single_seed_only": False,
                "interpretation": "Current summaries do not contain per-intersection or per-time-bin metric attribution; add intersection-level queue/delay logs to diagnose local behavior-state effects.",
            },
            {
                "diagnosis_item": "behavior_state_vs_reward_stability",
                "metric": "all_metrics",
                "dqn_mean": math.nan,
                "dqn_bs_mean": math.nan,
                "mean_improvement_percent": math.nan,
                "improved_seed_count": math.nan,
                "n_seeds": math.nan,
                "seed_consistent": False,
                "dqn_std": math.nan,
                "dqn_bs_std": math.nan,
                "std_reduced": False,
                "single_seed_only": False,
                "interpretation": "The 200ep ablation shows DQN+BS beats DQN+BS+BR on most tracked metrics, suggesting behavior state is currently more stable than behavior reward weighting.",
            },
        ]
    )
    return pd.DataFrame(rows)


def method_best_counts(mean_std: pd.DataFrame) -> Dict[str, int]:
    counts = {method: 0 for method in LEARNING_METHODS}
    for metric in METRICS:
        column = f"{metric}_mean"
        if column not in mean_std:
            continue
        idx = mean_std[column].idxmin() if metric in COST_METRICS else mean_std[column].idxmax()
        method = str(mean_std.loc[idx, "experiment_name"])
        counts[method] = counts.get(method, 0) + 1
    return counts


def build_bha_failure(
    mean_std: pd.DataFrame,
    convergence: pd.DataFrame,
    ablation: pd.DataFrame,
    coverage: pd.DataFrame,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    best_counts = method_best_counts(mean_std)
    coverage_ratio = coverage.loc[coverage["item"] == "coverage_ratio", "value"].iloc[0] if not coverage.empty and "coverage_ratio" in set(coverage["item"]) else math.nan
    default_ratio = coverage.loc[coverage["item"] == "default_behavior_ratio", "value"].iloc[0] if not coverage.empty and "default_behavior_ratio" in set(coverage["item"]) else math.nan
    conv_bha = convergence[convergence["experiment_name"] == METHOD_BHA]
    bha_stable = bool(conv_bha["stable_5pct_both"].iloc[0]) if not conv_bha.empty and "stable_5pct_both" in conv_bha else False
    bha_still_improving = bool(conv_bha["still_improving"].iloc[0]) if not conv_bha.empty and "still_improving" in conv_bha else True
    rows.append(
        {
            "check_item": "best_metric_count",
            "evidence": f"BHA-DDQN best on {best_counts.get(METHOD_BHA, 0)}/7 tracked metrics.",
            "diagnosis": "BHA-DDQN is not empirically suitable as the current main algorithm under this setting.",
            "next_measurement": "Keep as candidate, but compare against PPO/MAPPO/CoLight before making it the paper's core method.",
        }
    )
    rows.append(
        {
            "check_item": "learning_curve",
            "evidence": f"stable_5pct_both={bha_stable}, still_improving={bha_still_improving}.",
            "diagnosis": "The curve is stable but converges to a lower-performing policy rather than simply needing more episodes.",
            "next_measurement": "Compare policy entropy/action distribution and phase-switching frequency against DQN+BS.",
        }
    )
    for metric in PRIMARY_METRICS:
        bha = metric_mean(mean_std, METHOD_BHA, metric)
        bs = metric_mean(mean_std, METHOD_BS, metric)
        br = metric_mean(mean_std, METHOD_BR, metric)
        rows.append(
            {
                "check_item": f"primary_metric_gap_{metric}",
                "evidence": f"BHA={bha:.6g}, DQN+BS={bs:.6g}, DQN+BS+BR={br:.6g}",
                "diagnosis": "BHA-DDQN does not close the gap on this primary traffic metric.",
                "next_measurement": "Inspect if the BHA encoder over-weights sparse behavior features or underfits traffic features.",
            }
        )
    bha_effect = ablation[ablation["effect"] == "bha_encoder_effect"] if not ablation.empty else pd.DataFrame()
    supported = int(bha_effect["supports_effect"].sum()) if "supports_effect" in bha_effect else 0
    rows.append(
        {
            "check_item": "dual_encoder_sample_efficiency",
            "evidence": f"bha_encoder_effect supports {supported}/{len(bha_effect)} metric checks.",
            "diagnosis": "The dual-encoder structure likely increases parameters/optimization burden without enough behavior signal coverage.",
            "next_measurement": "Run compact BHA hidden sizes and fusion ablation; log train loss/Q-value/TD-error.",
        }
    )
    rows.append(
        {
            "check_item": "behavior_coverage",
            "evidence": f"coverage_ratio={coverage_ratio}, default_behavior_ratio={default_ratio}.",
            "diagnosis": "Low behavior grid-time coverage can dilute the benefit of behavior-aware encoders.",
            "next_measurement": "Construct a higher-coverage behavior window/scenario or report coverage as a limitation.",
        }
    )
    rows.append(
        {
            "check_item": "behavior_reward_weight",
            "evidence": "DQN+BS+BR is not consistently better than DQN+BS.",
            "diagnosis": "Behavior reward weighting may distort reward scale or amplify congestion penalties unevenly.",
            "next_measurement": "Run lambda_aggressive/lambda_entropy sensitivity before retaining behavior_reward as a core component.",
        }
    )
    for missing in ["phase_switching_frequency", "action_distribution", "q_value_statistics", "td_error_statistics"]:
        rows.append(
            {
                "check_item": missing,
                "evidence": "Not present in current formal summaries.",
                "diagnosis": "Cannot verify this failure mode from existing logs.",
                "next_measurement": f"Add read-only logging for {missing} in the next screening run.",
            }
        )
    return pd.DataFrame(rows)


def registry_present(path: Path) -> bool:
    if not path.exists():
        return False
    return "register_model" in path.read_text(encoding="utf-8", errors="ignore")


def build_inventory() -> pd.DataFrame:
    specs = [
        ("DQN", "agent/dqn.py", "configs/tsc/dqn.yml", "yes", "yes", "yes", "no", "no", "low", "A"),
        ("DDQN", "agent/bha_ddqn.py", "configs/tsc/behavior_signal_bha_ddqn.yml", "partial via BHA-DDQN", "yes", "yes", "no", "no", "medium", "B"),
        ("Dueling DQN", "", "", "no", "likely", "likely", "no", "no", "medium", "B"),
        ("D3QN", "", "", "no", "likely", "likely", "no", "no", "medium", "B"),
        ("PPO", "agent/ppo.py", "configs/tsc/ppo.yml", "yes", "yes", "yes", "no", "no", "low-medium", "A"),
        ("IPPO", "agent/ppo.py", "configs/tsc/ppo.yml", "partial via per-agent PPO", "yes", "yes", "no", "no", "low-medium", "A"),
        ("MAPPO", "agent/mappo.py", "configs/tsc/mappo.yml", "yes", "yes", "yes", "yes", "no", "medium", "A"),
        ("A2C/A3C", "agent/ma2c.py", "configs/tsc/ma2c.yml", "partial via MA2C", "yes", "yes", "yes", "no", "medium", "C"),
        ("PressLight", "agent/presslight.py", "configs/tsc/presslight.yml", "yes", "yes", "yes", "no", "pressure", "low-medium", "A"),
        ("CoLight", "agent/colight.py", "configs/tsc/colight.yml", "yes", "yes", "yes", "yes", "yes", "medium", "A"),
        ("FRAP", "agent/frap.py", "configs/tsc/frap.yml", "yes", "yes", "yes", "no", "phase relation", "medium", "B"),
        ("MPLight", "agent/mplight.py", "configs/tsc/mplight.yml", "yes", "yes", "yes", "no", "pressure", "medium", "B"),
        ("MaxPressure", "agent/maxpressure.py", "configs/tsc/maxpressure.yml", "yes", "yes", "not needed", "no", "pressure", "low", "baseline"),
    ]
    rows: List[Dict[str, object]] = []
    for name, agent_rel, config_rel, implemented_hint, multi, bs_compat, requires_global, requires_graph, effort, priority in specs:
        agent_path = ROOT / agent_rel if agent_rel else Path("")
        config_path = ROOT / config_rel if config_rel else Path("")
        agent_exists = bool(agent_rel) and agent_path.exists()
        config_exists = bool(config_rel) and config_path.exists()
        implemented = implemented_hint if agent_exists else "no"
        rows.append(
            {
                "algorithm_name": name,
                "implemented_or_not": implemented,
                "agent_file": agent_rel,
                "agent_registers_model": registry_present(agent_path) if agent_exists else False,
                "config_exists": config_exists,
                "config_file": config_rel,
                "multi_intersection_support": multi,
                "behavior_state_compatible": bs_compat,
                "behavior_reward_compatible": "yes" if bs_compat in {"yes", "likely"} else bs_compat,
                "requires_global_state": requires_global,
                "requires_graph": requires_graph,
                "estimated_code_effort": effort,
                "recommended_priority": priority,
            }
        )
    return pd.DataFrame(rows)


def build_candidate_priority(inventory: pd.DataFrame) -> pd.DataFrame:
    rows = [
        ("A", "DQN+BS", "Current strongest DRL baseline; keep as anchor.", "Run 50/100ep screening and 200ep confirmatory comparison."),
        ("A", "PPO/IPPO", "Actor-critic may handle stochastic phase policies better than value-only DQN.", "Create behavior-state PPO configs; smoke then 50/100ep screening."),
        ("A", "MAPPO", "Centralized training may suit 16-intersection coordination.", "Verify global-state handling and behavior-state dimensions first."),
        ("A", "CoLight or PressLight", "Graph/pressure-based methods align with multi-intersection signal control.", "Try PressLight first if CoLight graph setup is slower."),
        ("B", "Dueling DDQN", "Can separate state value and action advantage; useful if Q-value ranking is noisy.", "Implement only after logging Q-value/TD-error."),
        ("B", "D3QN", "Combines Double+Dueling; relevant but not currently implemented as standalone.", "Medium-effort extension from DQN."),
        ("B", "Behavior-aware CoLight", "Theoretically attractive graph + behavior state.", "Needs careful graph config and behavior feature propagation."),
        ("C", "Complex multi-objective actor-critic", "Too much engineering for the current evidence stage.", "Defer until simple PPO/MAPPO/CoLight screening."),
    ]
    return pd.DataFrame(rows, columns=["priority", "candidate_algorithm", "rationale", "next_action"])


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(empty)"
    rows = ["| " + " | ".join(str(c) for c in frame.columns) + " |"]
    rows.append("| " + " | ".join(["---"] * len(frame.columns)) + " |")
    for _, row in frame.iterrows():
        values = []
        for value in row.tolist():
            if pd.isna(value):
                values.append("")
            elif isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def write_screening_plan(path: Path, inventory: pd.DataFrame, priority: pd.DataFrame) -> None:
    lines = [
        "# Next Algorithm Screening Plan",
        "",
        "## Principle",
        "",
        "- Do not launch another full 200ep campaign before screening algorithm suitability.",
        "- Use the same changsha4x4, libsumo, cuda, formal_main_subset, mapping, and seeds for all candidates.",
        "- Treat screening results as engineering evidence, not final paper conclusions.",
        "",
        "## Suggested Screening Setting",
        "",
        "- network: changsha4x4",
        "- interface: libsumo",
        "- device: cuda",
        "- seeds: 42, 43, 44",
        "- episodes: 50 first; use 100 if curves are not informative",
        "- steps: 3600",
        "- test_steps: 3600",
        "- max_parallel: start at 3; increase only after resource and status-file checks remain stable.",
        "",
        "## Candidate Groups",
        "",
        "1. DQN+BS",
        "2. DQN+BS+BR",
        "3. PPO/IPPO",
        "4. PPO/IPPO+BS",
        "5. MAPPO",
        "6. MAPPO+BS",
        "7. CoLight or PressLight",
        "8. CoLight+BS or PressLight+BS",
        "",
        "If CoLight graph setup is slow, use PressLight as the pressure-based next candidate first. If MAPPO global-state integration is unstable, use PPO/IPPO before MAPPO.",
        "",
        "## Selection Rule",
        "",
        "- Advance top-2 algorithms to 200ep only if they improve queue/delay/travel time across at least two seeds.",
        "- Keep reward as auxiliary evidence when behavior_reward changes scale.",
        "- Add action distribution, phase switching, Q-value/TD-error or policy entropy logs in screening.",
        "",
        "## Current Inventory",
        "",
        markdown_table(inventory),
        "",
        "## Priority",
        "",
        markdown_table(priority),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_paper_strategy(path: Path, best_counts: Dict[str, int]) -> None:
    lines = [
        "# Paper Strategy Recommendation",
        "",
        "## Should BHA-DDQN remain the main method?",
        "",
        "Not as the sole main method under the current 200ep evidence. BHA-DDQN is not best on the tracked metrics, while DQN+BS is strongest in the current experiment.",
        "",
        "## Recommended paper logic",
        "",
        "Shift from a BHA-DDQN-centered story to an algorithm-screening plus behavior-heterogeneity enhancement story: first establish that behavior state is useful, then identify which signal-control algorithm family uses that signal most effectively.",
        "",
        "## If DQN+BS remains best",
        "",
        "Frame the contribution as a robust behavior-aware state interface for signal control rather than a new deep architecture. The main result can be that parsimonious behavior-state augmentation improves signal-control performance under fixed routes.",
        "",
        "## If MAPPO/CoLight becomes best",
        "",
        "Reframe the method around multi-intersection coordination with behavior-aware observations. BHA-DDQN can become an ablation or an exploratory baseline rather than the flagship method.",
        "",
        "## If behavior reward remains unstable",
        "",
        "Keep behavior reward as an optional sensitivity component or remove it from the main method. Do not claim it is universally beneficial unless follow-up experiments support it.",
        "",
        "## Behavior coverage limitation",
        "",
        "The formal_main_subset coverage is limited, so missing grid-time pairs fall back to default behavior. A higher-coverage scenario or a coverage sensitivity experiment would strengthen the paper.",
        "",
        "## Title and innovation adjustment",
        "",
        "A safer title remains close to: `考虑驾驶行为异质性的路网交叉口信号控制方法`. Avoid naming BHA-DDQN in the title until it becomes the strongest algorithm. Innovation should emphasize fixed-route signal-control-only setting, behavior heterogeneity interface, behavior-aware state/reward ablations, and algorithm suitability evidence.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_100_dir", default=str(SUMMARY_100))
    parser.add_argument("--summary_200_dir", default=str(SUMMARY_200))
    parser.add_argument("--output_dir", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    summary_100 = Path(args.summary_100_dir)
    summary_200 = Path(args.summary_200_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    by_seed_200 = read_csv_or_empty(summary_200 / "summary_by_seed.csv")
    mean_200 = read_csv_or_empty(summary_200 / "summary_mean_std.csv")
    convergence_200 = read_csv_or_empty(summary_200 / "convergence_diagnosis.csv")
    ablation_200 = read_csv_or_empty(summary_200 / "ablation_diagnosis.csv")
    coverage_200 = read_csv_or_empty(summary_200 / "behavior_coverage_effect_check.csv")
    comparison = read_csv_or_empty(summary_200 / "comparison_100ep_vs_200ep.csv")

    dqn_bs = build_dqn_bs_advantage(by_seed_200, mean_200)
    dqn_bs.to_csv(output_dir / "dqn_bs_advantage_diagnosis.csv", index=False, encoding="utf-8-sig")

    bha_failure = build_bha_failure(mean_200, convergence_200, ablation_200, coverage_200)
    bha_failure.to_csv(output_dir / "bha_ddqn_failure_diagnosis.csv", index=False, encoding="utf-8-sig")

    inventory = build_inventory()
    inventory.to_csv(output_dir / "available_algorithm_inventory.csv", index=False, encoding="utf-8-sig")

    priority = build_candidate_priority(inventory)
    priority.to_csv(output_dir / "algorithm_candidate_priority.csv", index=False, encoding="utf-8-sig")

    write_screening_plan(output_dir / "next_algorithm_screening_plan.md", inventory, priority)
    write_paper_strategy(output_dir / "paper_strategy_recommendation.md", method_best_counts(mean_200))

    summary_lines = [
        "# Algorithm Suitability Diagnosis Summary",
        "",
        "## DQN+BS Advantage",
        "",
        markdown_table(dqn_bs[dqn_bs["diagnosis_item"] == "metric_improvement"]),
        "",
        "## BHA-DDQN Failure Hypotheses",
        "",
        markdown_table(bha_failure),
        "",
        "## 100ep vs 200ep Improvement Snapshot",
        "",
        markdown_table(comparison[["experiment_name", "metric", "improvement_200_vs_100_percent"]] if not comparison.empty else comparison),
        "",
        "## Candidate Priority",
        "",
        markdown_table(priority),
    ]
    (output_dir / "algorithm_suitability_diagnosis_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"[OK] wrote algorithm diagnosis artifacts to {output_dir}")


if __name__ == "__main__":
    main()
