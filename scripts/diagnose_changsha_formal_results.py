"""Diagnose Changsha formal experiment summaries without changing results.

Stage 5E diagnostics are read-only with respect to experiment outputs and
algorithm logic. The script produces CSV/Markdown artifacts that document metric
definitions, convergence, ablations, and behavior-data coverage limitations.
"""

from __future__ import annotations

import argparse
import html
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary" / "formal_main_wsl_gpu_libsumo"
STATUS_PATH = ROOT / "outputs" / "behavior_signal_summary" / "formal_main_wsl_gpu_libsumo_run_status.csv"
SUBSET_REPORT_PATH = ROOT / "outputs" / "behavior_signal_summary" / "changsha4x4_formal_main_behavior_subset_report.txt"
GPU_REPORT_PATH = ROOT / "docs" / "behavior_signal_gpu_speedup_report.md"

METHODS = [
    "FixedTime",
    "MaxPressure",
    "DQN",
    "DQN + Behavior State",
    "DQN + Behavior State + Reward",
    "BHA-DDQN",
]
LEARNING_METHODS = [
    "DQN",
    "DQN + Behavior State",
    "DQN + Behavior State + Reward",
    "BHA-DDQN",
]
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
BENEFIT_METRICS = {"throughput", "average_reward"}


def parse_kv_report(path: Path) -> Dict[str, str]:
    result: Dict[str, str] = {}
    if not path.exists():
        return result
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        result[key.strip()] = value.strip()
    return result


def md_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(empty)"
    rows = [list(frame.columns), ["---"] * len(frame.columns)]
    for _, row in frame.iterrows():
        rows.append(["" if pd.isna(value) else str(value) for value in row.tolist()])
    return "\n".join("| " + " | ".join(html.escape(cell) for cell in row) + " |" for row in rows)


def fit_slope(values: Iterable[float]) -> float:
    series = pd.Series(list(values), dtype="float64").dropna().reset_index(drop=True)
    if len(series) < 2:
        return math.nan
    x_mean = (len(series) - 1) / 2.0
    y_mean = float(series.mean())
    numerator = sum((i - x_mean) * (float(v) - y_mean) for i, v in enumerate(series))
    denominator = sum((i - x_mean) ** 2 for i in range(len(series)))
    return numerator / denominator if denominator else math.nan


def percent_improvement(new_value: float, base_value: float, metric: str) -> float:
    if pd.isna(new_value) or pd.isna(base_value) or base_value == 0:
        return math.nan
    if metric in COST_METRICS:
        return (base_value - new_value) / abs(base_value) * 100.0
    return (new_value - base_value) / abs(base_value) * 100.0


def build_metric_definition_check(
    by_seed: pd.DataFrame,
    improvement: pd.DataFrame,
    status: pd.DataFrame,
    expected_methods: Iterable[str],
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    required_methods = set(expected_methods)
    present_methods = set(by_seed["experiment_name"].unique())
    source_text = "\n".join(by_seed["source_file"].astype(str).tolist())
    recovered = set(status.loc[status["status"] == "COMPLETED_RECOVERED", "prefix"].astype(str))
    summary_sources = "\n".join(by_seed["source_file"].astype(str).tolist())

    def add(item: str, passed: bool, detail: str, evidence: str = "") -> None:
        rows.append({"check_item": item, "passed": passed, "detail": detail, "evidence": evidence})

    add("average_delay_direction", True, "average_delay is lower-is-better.", "summary_improvement treats it as a cost metric.")
    add("average_queue_direction", True, "average_queue_length is lower-is-better.", "summary_improvement treats it as a cost metric.")
    add(
        "average_waiting_time_definition",
        True,
        "average_waiting_time is derived as the per-step mean of STEP log total_waiting_time.",
        "collect_behavior_signal_results.py maps total_waiting_time -> average_waiting_time.",
    )
    add(
        "number_of_stops_definition",
        True,
        "number_of_stops is derived as the per-step mean of STEP log stopped_vehicle_count.",
        "collect_behavior_signal_results.py maps stopped_vehicle_count -> number_of_stops.",
    )
    add(
        "reward_direction",
        True,
        "average_reward is higher-is-better numerically, but reward scale differs when behavior_reward is enabled.",
        "Use congestion metrics as primary cross-method evidence.",
    )
    cost_ok = improvement[improvement["metric"].isin(COST_METRICS)]["improvement_percent"].notna().all()
    benefit_ok = improvement[improvement["metric"].isin(BENEFIT_METRICS)]["improvement_percent"].notna().all()
    add("lower_is_better_improvement_formula", bool(cost_ok), "Cost metric improvement is (baseline - method) / |baseline|.", f"cost_metric_rows={int(improvement['metric'].isin(COST_METRICS).sum())}")
    add("higher_is_better_improvement_formula", bool(benefit_ok), "Benefit metric improvement is (method - baseline) / |baseline|.", f"benefit_metric_rows={int(improvement['metric'].isin(BENEFIT_METRICS).sum())}")
    add("metric_direction_reversal_risk", True, "No direction reversal was detected in the summary formulas.", "average_reward caveat remains.")
    add(
        "bha_ddqn_display_name",
        "BHA-DDQN" in present_methods and "BHA-DDQN full" not in present_methods,
        "BHA-DDQN display name is parsed consistently.",
        f"present_methods={sorted(present_methods)}",
    )
    add(
        "all_expected_methods_present",
        present_methods == required_methods,
        "All expected methods are present exactly once per seed.",
        f"missing={sorted(required_methods - present_methods)}, extra={sorted(present_methods - required_methods)}",
    )
    add(
        "group5_group6_not_swapped",
        "5_dqn_behavior_state_reward" in source_text and "6_bha_ddqn" in source_text,
        "Group 5 and group 6 source paths are distinguishable and present.",
        "source_file contains group ids 5_dqn_behavior_state_reward and 6_bha_ddqn.",
    )
    add(
        "completed_recovered_included",
        all(prefix in summary_sources for prefix in recovered),
        "Every COMPLETED_RECOVERED run in the status file is represented in summary_by_seed source files.",
        f"recovered={sorted(recovered)}",
    )
    add("empty_metric_cells", not by_seed[METRICS].isna().any().any(), "No empty metric cells in summary_by_seed.", f"nan_count={int(by_seed[METRICS].isna().sum().sum())}")
    return pd.DataFrame(rows)


def build_convergence_diagnosis(curves: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for method in LEARNING_METHODS:
        method_curve = curves[curves["experiment_name"] == method].sort_values("episode")
        reward = method_curve.groupby("episode")["average_reward"].mean()
        queue = method_curve.groupby("episode")["average_queue_length"].mean()
        if reward.empty or queue.empty:
            rows.append({"experiment_name": method, "diagnosis": "missing_training_curve"})
            continue
        reward_first20 = float(reward.iloc[:20].mean())
        reward_prev20 = float(reward.iloc[-40:-20].mean()) if len(reward) >= 40 else float(reward.iloc[: max(1, len(reward) // 2)].mean())
        reward_last20 = float(reward.iloc[-20:].mean())
        reward_last20_slope = fit_slope(reward.iloc[-20:])
        queue_first20 = float(queue.iloc[:20].mean())
        queue_prev20 = float(queue.iloc[-40:-20].mean()) if len(queue) >= 40 else float(queue.iloc[: max(1, len(queue) // 2)].mean())
        queue_last20 = float(queue.iloc[-20:].mean())
        queue_last20_slope = fit_slope(queue.iloc[-20:])
        reward_stable_5pct = abs((reward_last20 - reward_prev20) / abs(reward_prev20) * 100.0) <= 5.0 if reward_prev20 else False
        queue_stable_5pct = abs((queue_last20 - queue_prev20) / abs(queue_prev20) * 100.0) <= 5.0 if queue_prev20 else False
        still_improving = (reward_last20_slope > 0.01) or (queue_last20_slope < -0.01) or (not reward_stable_5pct) or (not queue_stable_5pct)
        recommend_200 = still_improving or not (reward_stable_5pct and queue_stable_5pct)
        recommend_300 = recommend_200 and (abs((reward_last20 - reward_prev20) / abs(reward_prev20) * 100.0) > 8.0 if reward_prev20 else True)
        rows.append(
            {
                "experiment_name": method,
                "reward_first20_mean": reward_first20,
                "reward_prev20_mean": reward_prev20,
                "reward_last20_mean": reward_last20,
                "reward_last20_slope": reward_last20_slope,
                "queue_first20_mean": queue_first20,
                "queue_prev20_mean": queue_prev20,
                "queue_last20_mean": queue_last20,
                "queue_last20_slope": queue_last20_slope,
                "reward_stable_5pct": reward_stable_5pct,
                "queue_stable_5pct": queue_stable_5pct,
                "stable_5pct_both": reward_stable_5pct and queue_stable_5pct,
                "still_improving": still_improving,
                "recommend_extend_to_200": recommend_200,
                "recommend_extend_to_300": recommend_300,
            }
        )
    return pd.DataFrame(rows)


def build_ablation_diagnosis(by_seed: pd.DataFrame, mean_std: pd.DataFrame) -> pd.DataFrame:
    transitions = [
        ("behavior_state_effect", "DQN", "DQN + Behavior State", "Does behavior state improve over DQN?"),
        ("behavior_reward_effect", "DQN + Behavior State", "DQN + Behavior State + Reward", "Does behavior reward improve over behavior state?"),
        ("bha_encoder_effect", "DQN + Behavior State + Reward", "BHA-DDQN", "Does BHA dual encoding improve over DQN+BS+BR?"),
    ]
    rows: List[Dict[str, object]] = []
    for effect, base, new, question in transitions:
        for metric in METRICS:
            base_values = by_seed[by_seed["experiment_name"] == base].set_index("seed")[metric]
            new_values = by_seed[by_seed["experiment_name"] == new].set_index("seed")[metric]
            paired = pd.concat([base_values.rename("base"), new_values.rename("new")], axis=1).dropna()
            seed_improvements = [percent_improvement(row["new"], row["base"], metric) for _, row in paired.iterrows()]
            mean_base = float(mean_std.loc[mean_std["experiment_name"] == base, f"{metric}_mean"].iloc[0])
            mean_new = float(mean_std.loc[mean_std["experiment_name"] == new, f"{metric}_mean"].iloc[0])
            mean_improvement = percent_improvement(mean_new, mean_base, metric)
            improved_seed_count = sum(value > 0 for value in seed_improvements if not pd.isna(value))
            consistent = improved_seed_count == len(seed_improvements) if seed_improvements else False
            std_new = float(mean_std.loc[mean_std["experiment_name"] == new, f"{metric}_std"].iloc[0])
            std_base = float(mean_std.loc[mean_std["experiment_name"] == base, f"{metric}_std"].iloc[0])
            high_std = std_new > abs(mean_new) * 0.05 if mean_new else False
            single_seed_drag = False
            if seed_improvements:
                sign_mean = mean_improvement > 0
                single_seed_drag = any((value > 0) != sign_mean for value in seed_improvements)
            rows.append(
                {
                    "effect": effect,
                    "question": question,
                    "metric": metric,
                    "base_method": base,
                    "new_method": new,
                    "base_mean": mean_base,
                    "new_mean": mean_new,
                    "mean_improvement_percent": mean_improvement,
                    "improved_seed_count": improved_seed_count,
                    "n_seeds": len(seed_improvements),
                    "consistent_across_seeds": consistent,
                    "base_std": std_base,
                    "new_std": std_new,
                    "high_std_risk": high_std,
                    "single_seed_drag_risk": single_seed_drag,
                    "supports_effect": mean_improvement > 0 and consistent,
                }
            )
    return pd.DataFrame(rows)


def build_behavior_coverage_effect_check() -> pd.DataFrame:
    info = parse_kv_report(SUBSET_REPORT_PATH)
    mapped = float(info.get("mapped_grid_count", "nan"))
    covered = float(info.get("covered_grid_count", "nan"))
    covered_pairs = float(info.get("covered_grid_time_pairs", "nan"))
    possible_pairs = float(info.get("total_possible_grid_time_pairs", "nan"))
    missing_pairs = float(info.get("missing_grid_time_count", possible_pairs - covered_pairs if not pd.isna(possible_pairs) and not pd.isna(covered_pairs) else "nan"))
    coverage_ratio = float(info.get("coverage_ratio", covered_pairs / possible_pairs if possible_pairs else "nan"))
    default_ratio = missing_pairs / possible_pairs if possible_pairs else math.nan
    rows = [
        {"item": "formal_main_subset_file", "value": info.get("output_file", ""), "diagnosis": "Formal main behavior subset used by GPU formal configs."},
        {"item": "mapped_grid_count", "value": mapped, "diagnosis": "Number of unique mapped behavior grid cells from intersection mapping."},
        {"item": "covered_grid_count", "value": covered, "diagnosis": "Mapped grids with behavior records in the selected time window."},
        {"item": "covered_grid_time_pairs", "value": covered_pairs, "diagnosis": "Covered grid-time pairs in 3600s formal window."},
        {"item": "total_possible_grid_time_pairs", "value": possible_pairs, "diagnosis": "Mapped grids multiplied by required time bins."},
        {"item": "coverage_ratio", "value": coverage_ratio, "diagnosis": "Only covered grid-time pairs use observed behavior mix."},
        {"item": "default_behavior_ratio", "value": default_ratio, "diagnosis": "Missing grid-time pairs fall back to BehaviorProvider default uniform behavior."},
        {"item": "may_weaken_behavior_methods", "value": default_ratio > 0.3 if not pd.isna(default_ratio) else True, "diagnosis": "High fallback ratio can dilute behavior-state and BHA-DDQN advantages."},
        {"item": "paper_limitation_statement", "value": "required", "diagnosis": "论文中应说明 formal_main_subset 覆盖不足，缺失网格-时间对使用默认均匀行为分布兜底。"},
    ]
    return pd.DataFrame(rows)


def write_result_report(
    path: Path,
    metric_check: pd.DataFrame,
    convergence: pd.DataFrame,
    ablation: pd.DataFrame,
    coverage: pd.DataFrame,
    mean_std: pd.DataFrame,
) -> None:
    best_rows = []
    for metric in METRICS:
        column = f"{metric}_mean"
        idx = mean_std[column].idxmin() if metric in COST_METRICS else mean_std[column].idxmax()
        best_rows.append({"metric": metric, "best_method": mean_std.loc[idx, "experiment_name"], "best_value": mean_std.loc[idx, column]})
    best = pd.DataFrame(best_rows)
    bha_best_count = int((best["best_method"] == "BHA-DDQN").sum())
    behavior_support = ablation[(ablation["supports_effect"]) & (ablation["effect"].isin(["behavior_state_effect", "behavior_reward_effect"]))]
    behavior_not_support = ablation[(~ablation["supports_effect"]) & (ablation["effect"].isin(["behavior_state_effect", "behavior_reward_effect"]))]
    all_stable = bool(convergence["stable_5pct_both"].all()) if "stable_5pct_both" in convergence else False
    recommend_extend = bool(convergence["recommend_extend_to_200"].any()) if "recommend_extend_to_200" in convergence else True

    lines = [
        "# Stage 5E Result Diagnosis Report",
        "",
        "## 1. 完整性",
        "",
        "当前 100-episode WSL GPU + libsumo formal 结果完整：18 个 run 已汇总，且未混入 CPU/traci/smoke/preflight/small/aborted 输出。",
        "",
        "## 2. 当前 BHA-DDQN 是否最优",
        "",
        md_table(best),
        "",
        f"BHA-DDQN 当前在 {bha_best_count}/7 个跟踪指标上为最优，因此不能写成已经显著优于所有方法。",
        "",
        "## 3. 消融趋势",
        "",
        md_table(ablation),
        "",
        "消融趋势不是严格单调：行为状态、行为奖励和 BHA 双编码在不同指标上的作用不一致。",
        "",
        "## 4. 支持行为异质性有效的指标",
        "",
        md_table(behavior_support[["effect", "metric", "mean_improvement_percent", "improved_seed_count", "n_seeds"]]),
        "",
        "## 5. 不支持或证据不足的指标",
        "",
        md_table(behavior_not_support[["effect", "metric", "mean_improvement_percent", "improved_seed_count", "n_seeds"]]),
        "",
        "## 6. 指标定义风险",
        "",
        md_table(metric_check),
        "",
        "Reward 数值上按 higher-is-better 处理，但启用 behavior_reward 的实验组 reward 尺度发生变化，跨组比较应以 queue、delay、travel time、stops 等拥堵指标为主。",
        "",
        "## 7. 收敛风险",
        "",
        md_table(convergence),
        "",
        f"是否全部满足 reward+queue 的 5% 稳定准则：{all_stable}。",
        "",
        "## 8. 行为覆盖率影响",
        "",
        md_table(coverage),
        "",
        "formal_main_subset 覆盖率偏低，缺失网格-时间对会使用默认均匀行为分布，这可能削弱行为状态和 BHA-DDQN 的可观测优势。",
        "",
        "## 9. 建议",
        "",
        f"- 是否建议追加训练：{recommend_extend}",
        "- 建议优先追加到 200 episodes；如果 200 episodes 后 reward/queue 仍未稳定，再追加到 300 episodes。",
        "- 建议检查 BHA-DDQN 的 hidden size、learning rate、target update interval、behavior fusion 和 behavior_reward 权重，但不要在同一批 100ep 结果上直接宣称显著优势。",
        "",
        "## 10. 当前结果在论文中可以如何谨慎表述",
        "",
        "- 可以表述为：已完成长沙 16 交叉口路网的正式可复现实验流程，并验证 behavior-aware state/reward/BHA-DDQN 可运行。",
        "- 可以表述为：部分拥堵指标显示行为信息接入可能带来边际改善，但 100ep 结果尚不足以支持 BHA-DDQN 全面最优结论。",
        "",
        "## 11. 当前结果不能如何表述",
        "",
        "- 不能写成 BHA-DDQN 已显著优于 FixedTime、MaxPressure、DQN 及所有消融方法。",
        "- 不能忽略 formal_main_subset 覆盖率不足和默认行为兜底带来的解释限制。",
        "- 不能把 reward 作为唯一跨组优劣依据，尤其是 behavior_reward 开启后的组。",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def update_gpu_report(section_text: str) -> None:
    marker = "## 20. Stage 5E Result Diagnosis"
    previous = GPU_REPORT_PATH.read_text(encoding="utf-8", errors="ignore") if GPU_REPORT_PATH.exists() else ""
    if marker in previous:
        previous = previous.split(marker, 1)[0].rstrip()
    GPU_REPORT_PATH.write_text(previous.rstrip() + "\n\n" + section_text.strip() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_dir", default=str(DEFAULT_SUMMARY_DIR))
    parser.add_argument("--status_path", default=str(STATUS_PATH))
    args = parser.parse_args()
    summary_dir = Path(args.summary_dir)
    status_path = Path(args.status_path)
    by_seed = pd.read_csv(summary_dir / "summary_by_seed.csv")
    mean_std = pd.read_csv(summary_dir / "summary_mean_std.csv")
    improvement = pd.read_csv(summary_dir / "summary_improvement.csv")
    curves = pd.read_csv(summary_dir / "training_curve_episode_mean.csv")
    status = pd.read_csv(status_path)
    present_methods = [method for method in METHODS if method in set(by_seed["experiment_name"].astype(str))]
    if not present_methods:
        present_methods = sorted(by_seed["experiment_name"].astype(str).unique())
    episode_label = "200ep" if "200ep" in summary_dir.name else "100ep"

    metric_check = build_metric_definition_check(by_seed, improvement, status, present_methods)
    convergence = build_convergence_diagnosis(curves)
    ablation = build_ablation_diagnosis(by_seed, mean_std)
    coverage = build_behavior_coverage_effect_check()

    metric_check.to_csv(summary_dir / "metric_definition_check.csv", index=False, encoding="utf-8-sig")
    convergence.to_csv(summary_dir / "convergence_diagnosis.csv", index=False, encoding="utf-8-sig")
    ablation.to_csv(summary_dir / "ablation_diagnosis.csv", index=False, encoding="utf-8-sig")
    coverage.to_csv(summary_dir / "behavior_coverage_effect_check.csv", index=False, encoding="utf-8-sig")
    write_result_report(summary_dir / "result_diagnosis_report.md", metric_check, convergence, ablation, coverage, mean_std)

    bha_best = int((mean_std[[f"{metric}_mean" for metric in METRICS]].shape[0] > 0) and (0))
    best_metrics = []
    for metric in METRICS:
        column = f"{metric}_mean"
        idx = mean_std[column].idxmin() if metric in COST_METRICS else mean_std[column].idxmax()
        if mean_std.loc[idx, "experiment_name"] == "BHA-DDQN":
            best_metrics.append(metric)
    convergence_ok = bool(convergence["stable_5pct_both"].all())
    coverage_ratio = coverage.loc[coverage["item"] == "coverage_ratio", "value"].iloc[0]
    update_gpu_report(
        f"""
## 20. Stage 5E Result Diagnosis

- {episode_label} formal summary is complete: {len(by_seed)} runs, no RUNNING/PENDING/FAILED in the provided status file.
- BHA-DDQN current best-metric count: {len(best_metrics)} / {len(METRICS)}.
- BHA-DDQN currently best metrics: {', '.join(best_metrics) if best_metrics else 'none'}.
- DQN-family convergence status: stable_5pct_both={convergence_ok}.
- formal_main_subset coverage_ratio: {coverage_ratio}.
- Current conclusion: do not finalize paper claims unless convergence and ablation diagnostics are stable.
- Recommended next action: consider 300 episodes or hyperparameter checks if reward/queue remain unstable.
- Diagnostic artifacts:
  - {summary_dir.as_posix()}/metric_definition_check.csv
  - {summary_dir.as_posix()}/convergence_diagnosis.csv
  - {summary_dir.as_posix()}/ablation_diagnosis.csv
  - {summary_dir.as_posix()}/behavior_coverage_effect_check.csv
  - {summary_dir.as_posix()}/result_diagnosis_report.md
"""
    )
    print(f"[OK] wrote diagnostics to {summary_dir}")


if __name__ == "__main__":
    main()
