"""Write a readable Stage 5E diagnosis report from existing CSV artifacts.

This script is intentionally read-only with respect to experiment outputs. It
does not modify algorithms, actions, observations, rewards, or raw formal
results. It only formats diagnostic CSV files into a Markdown report.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary" / "formal_main_wsl_gpu_libsumo"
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


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(empty)"
    columns = list(frame.columns)
    rows = ["| " + " | ".join(str(col) for col in columns) + " |"]
    rows.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for _, row in frame.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if pd.isna(value):
                values.append("")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_dir", default=str(DEFAULT_SUMMARY_DIR))
    args = parser.parse_args()
    summary_dir = Path(args.summary_dir)

    by_seed = pd.read_csv(summary_dir / "summary_by_seed.csv")
    mean_std = pd.read_csv(summary_dir / "summary_mean_std.csv")
    metric_check = pd.read_csv(summary_dir / "metric_definition_check.csv")
    convergence = pd.read_csv(summary_dir / "convergence_diagnosis.csv")
    ablation = pd.read_csv(summary_dir / "ablation_diagnosis.csv")
    coverage = pd.read_csv(summary_dir / "behavior_coverage_effect_check.csv")
    episode_label = "200-episode" if "200ep" in summary_dir.name else "100-episode"

    best_rows = []
    for metric in METRICS:
        column = f"{metric}_mean"
        idx = mean_std[column].idxmin() if metric in COST_METRICS else mean_std[column].idxmax()
        best_rows.append(
            {
                "metric": metric,
                "best_method": mean_std.loc[idx, "experiment_name"],
                "best_value": mean_std.loc[idx, column],
            }
        )
    best = pd.DataFrame(best_rows)
    bha_best_count = int((best["best_method"] == "BHA-DDQN").sum())

    behavior_effects = {"behavior_state_effect", "behavior_reward_effect"}
    behavior_support = ablation[
        (ablation["effect"].isin(behavior_effects)) & (ablation["supports_effect"] == True)
    ]
    behavior_partial = ablation[
        (ablation["effect"].isin(behavior_effects))
        & (ablation["mean_improvement_percent"] > 0)
        & (ablation["supports_effect"] == False)
    ]
    not_support = ablation[ablation["supports_effect"] == False]

    coverage_ratio = coverage.loc[coverage["item"] == "coverage_ratio", "value"].iloc[0]
    default_ratio = coverage.loc[coverage["item"] == "default_behavior_ratio", "value"].iloc[0]
    expected_methods = 4 if "200ep" in summary_dir.name else 6
    expected_rows = expected_methods * 3
    complete_ok = (
        len(by_seed) == expected_rows
        and by_seed["experiment_name"].nunique() == expected_methods
        and sorted(by_seed["seed"].dropna().astype(int).unique()) == [42, 43, 44]
    )
    all_stable = bool(convergence["stable_5pct_both"].all())
    recommend_200 = bool(convergence["recommend_extend_to_200"].any())
    recommend_300 = bool(convergence["recommend_extend_to_300"].any())

    lines = [
        "# Stage 5E Result Diagnosis Report",
        "",
        "## 1. Completeness",
        "",
        f"- Current {episode_label} WSL GPU + libsumo formal summary is complete: {complete_ok}.",
        f"- summary_by_seed rows: {len(by_seed)}.",
        f"- Methods: {by_seed['experiment_name'].nunique()}.",
        f"- Seeds: {sorted(by_seed['seed'].dropna().astype(int).unique())}.",
        "",
        "## 2. Is BHA-DDQN Currently Best?",
        "",
        markdown_table(best),
        "",
        f"BHA-DDQN is best on {bha_best_count}/{len(METRICS)} tracked metrics. "
        f"It should not be claimed as clearly superior from the current {episode_label} result.",
        "",
        "## 3. Metric Definition Check",
        "",
        markdown_table(metric_check),
        "",
        "No metric-direction error was detected. `average_reward` is numerically "
        "higher-is-better, but reward scale changes when behavior_reward is enabled. "
        "Queue, delay, travel time, and stops should remain the primary cross-method evidence.",
        "",
        "## 4. Convergence Diagnosis",
        "",
        markdown_table(convergence),
        "",
        f"- All DRL methods satisfy the reward+queue 5% stability rule: {all_stable}.",
        f"- Recommend extending to 200 episodes: {recommend_200 if '200ep' not in summary_dir.name else 'already completed'}.",
        f"- Recommend considering 300 episodes after 200ep if still unstable: {recommend_300}.",
        "",
        "## 5. Ablation Diagnosis",
        "",
        markdown_table(ablation),
        "",
        "The ablation trend is not monotonic. Behavior State, Behavior Reward, and "
        "BHA dual encoding do not improve all metrics consistently across all three seeds.",
        "",
        "## 6. Evidence Supporting Behavior Heterogeneity",
        "",
        "Strict support requires positive mean improvement and improvement in all three seeds:",
        "",
        markdown_table(
            behavior_support[
                ["effect", "metric", "mean_improvement_percent", "improved_seed_count", "n_seeds"]
            ]
        ),
        "",
        "Partial support, where mean improvement is positive but seed consistency is insufficient:",
        "",
        markdown_table(
            behavior_partial[
                ["effect", "metric", "mean_improvement_percent", "improved_seed_count", "n_seeds"]
            ]
        ),
        "",
        "## 7. Evidence Not Supporting or Not Yet Stable",
        "",
        markdown_table(
            not_support[
                [
                    "effect",
                    "metric",
                    "mean_improvement_percent",
                    "improved_seed_count",
                    "n_seeds",
                    "single_seed_drag_risk",
                    "high_std_risk",
                ]
            ]
        ),
        "",
        "## 8. Behavior Coverage Limitation",
        "",
        markdown_table(coverage),
        "",
        f"The formal_main_subset coverage ratio is {coverage_ratio}; the default-behavior "
        f"fallback ratio is {default_ratio}. This can dilute behavior-state and "
        "BHA-DDQN advantages and must be stated as a limitation.",
        "",
        "## 9. Recommended Next Steps",
        "",
        "- Do not finalize strong method-superiority claims unless the best-method and ablation checks support them.",
        "- If this is a 100ep diagnosis, continue the planned 200ep extension with equal budgets for DQN, DQN+BS, DQN+BS+BR, and BHA-DDQN.",
        "- If this is a 200ep diagnosis and convergence is stable but BHA-DDQN is not best, prioritize hyperparameter and behavior-coverage checks over mechanical episode extension.",
        "- If 200ep remains unstable, consider 300ep and hyperparameter checks: learning rate, hidden size, target update interval, behavior fusion, and behavior_reward weights.",
        "",
        "## 10. Safe Paper Wording for Current 100ep Result",
        "",
        "- Safe: the signal-control-only pipeline, behavior-aware state/reward, and "
        "BHA-DDQN implementation run reproducibly on changsha4x4.",
        f"- Safe: current {episode_label} results reveal the observed ablation pattern and motivate cautious follow-up checks.",
        "- Not safe: claiming BHA-DDQN significantly outperforms all baselines or all ablations.",
        "- Not safe: treating reward alone as the decisive metric across behavior_reward and "
        "non-behavior_reward groups.",
    ]
    output_path = summary_dir / "result_diagnosis_report.md"
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] wrote {output_path}")


if __name__ == "__main__":
    main()
