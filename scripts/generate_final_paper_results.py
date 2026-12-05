from __future__ import annotations

import math
import statistics
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TOP_DIR = ROOT / "outputs" / "behavior_signal_summary" / "top_algorithm_200ep"
PPO_BASE_DIR = ROOT / "outputs" / "behavior_signal_summary" / "ppo_base_200ep"
OUT_DIR = ROOT / "outputs" / "behavior_signal_summary" / "final_paper_results"
FIG_DIR = OUT_DIR / "figures"
DOC_FILE = ROOT / "docs" / "behavior_signal_gpu_speedup_report.md"

METHOD_ORDER = ["PPO/IPPO", "PPO/IPPO+BS", "DQN+BS", "PressLight", "PressLight+BS"]
DISPLAY = {
    "PPO/IPPO": "PPO/IPPO",
    "PPO/IPPO+BS": "PPO/IPPO+BS",
    "DQN+BS": "DQN+BS",
    "PressLight": "PressLight",
    "PressLight+BS": "PressLight+BS",
}
BEHAVIOR_STATE = {
    "PPO/IPPO": "No",
    "PPO/IPPO+BS": "Yes",
    "DQN+BS": "Yes",
    "PressLight": "No",
    "PressLight+BS": "Yes",
}
MAIN_METRICS = ["average_travel_time", "average_queue_length", "average_delay", "throughput"]
AUX_METRICS = ["average_reward", "average_waiting_time", "number_of_stops"]
ALL_METRICS = MAIN_METRICS + ["average_reward"]
LOWER_IS_BETTER = {
    "average_travel_time": True,
    "average_queue_length": True,
    "average_delay": True,
    "throughput": False,
    "average_reward": False,
}
METRIC_LABELS = {
    "average_travel_time": "Travel Time",
    "average_queue_length": "Queue Length",
    "average_delay": "Delay",
    "throughput": "Throughput",
    "average_reward": "Reward",
}
UNAVAILABLE = "UNAVAILABLE"


def as_float(value) -> float:
    try:
        return float(value)
    except Exception:
        return math.nan


def mean(values: Iterable[float]) -> float:
    xs = [float(v) for v in values if not math.isnan(float(v))]
    return statistics.mean(xs) if xs else math.nan


def std(values: Iterable[float]) -> float:
    xs = [float(v) for v in values if not math.isnan(float(v))]
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def pct_improve(new: float, base: float, lower_is_better: bool) -> float:
    if base == 0 or math.isnan(base) or math.isnan(new):
        return math.nan
    if lower_is_better:
        return (base - new) / abs(base) * 100.0
    return (new - base) / abs(base) * 100.0


def effect_size(values: Iterable[float]) -> float:
    xs = [float(v) for v in values if not math.isnan(float(v))]
    if len(xs) < 2:
        return math.nan
    s = statistics.stdev(xs)
    if s == 0:
        return math.inf if statistics.mean(xs) > 0 else 0.0
    return statistics.mean(xs) / s


def coefficient_of_variation(values: Iterable[float]) -> float:
    xs = [float(v) for v in values if not math.isnan(float(v))]
    if not xs:
        return math.nan
    m = statistics.mean(xs)
    if m == 0:
        return math.inf
    return statistics.stdev(xs) / abs(m) if len(xs) > 1 else 0.0


def sign_test_two_sided(win_count: int, n: int) -> float:
    if n <= 0:
        return math.nan
    tail = sum(math.comb(n, k) for k in range(0, min(win_count, n - win_count) + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def load_final_by_seed() -> pd.DataFrame:
    ppo_base = pd.read_csv(PPO_BASE_DIR / "ppo_base_summary_by_seed.csv", dtype=str).fillna("")
    top = pd.read_csv(TOP_DIR / "summary_by_seed.csv", dtype=str).fillna("")
    top = top[top["experiment_name"].isin(["PPO/IPPO+BS", "DQN+BS", "PressLight", "PressLight+BS"])].copy()
    ppo_base["average_waiting_time"] = UNAVAILABLE
    ppo_base["number_of_stops"] = UNAVAILABLE
    top["average_waiting_time"] = top.get("average_waiting_time", UNAVAILABLE).replace("", UNAVAILABLE)
    top["number_of_stops"] = top.get("number_of_stops", UNAVAILABLE).replace("", UNAVAILABLE)
    combined = pd.concat([ppo_base, top], ignore_index=True, sort=False)
    combined = combined[combined["experiment_name"].isin(METHOD_ORDER)].copy()
    combined["method_order"] = combined["experiment_name"].map({m: i for i, m in enumerate(METHOD_ORDER)})
    combined["seed"] = combined["seed"].astype(str)
    for metric in ALL_METRICS:
        combined[metric] = combined[metric].map(as_float)
    combined["Behavior State"] = combined["experiment_name"].map(BEHAVIOR_STATE)
    combined = combined.sort_values(["method_order", "seed"]).drop(columns=["method_order"])
    return combined


def build_mean_std(by_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in METHOD_ORDER:
        part = by_seed[by_seed["experiment_name"] == method]
        row = {"Method": method, "Behavior State": BEHAVIOR_STATE[method], "n_seeds": len(part)}
        for metric in ALL_METRICS:
            xs = [as_float(v) for v in part[metric]]
            row[f"{metric}_mean"] = mean(xs)
            row[f"{metric}_std"] = std(xs)
            row[f"{metric}_min"] = min(xs) if xs else math.nan
            row[f"{metric}_max"] = max(xs) if xs else math.nan
        row["average_waiting_time_mean"] = UNAVAILABLE
        row["number_of_stops_mean"] = UNAVAILABLE
        rows.append(row)
    return pd.DataFrame(rows)


def build_ranking(mean_std: pd.DataFrame) -> pd.DataFrame:
    df = mean_std.copy()
    rank_cols = []
    for metric in MAIN_METRICS:
        col = f"{metric}_mean"
        rank_col = f"rank_{metric}"
        df[rank_col] = df[col].rank(method="min", ascending=LOWER_IS_BETTER[metric]).astype(int)
        rank_cols.append(rank_col)
    scores = []
    for _, row in df.iterrows():
        parts = []
        for metric in MAIN_METRICS:
            vals = df[f"{metric}_mean"].astype(float)
            val = float(row[f"{metric}_mean"])
            if vals.max() == vals.min():
                score = 0.5
            elif LOWER_IS_BETTER[metric]:
                score = (vals.max() - val) / (vals.max() - vals.min())
            else:
                score = (val - vals.min()) / (vals.max() - vals.min())
            parts.append(score)
        scores.append(mean(parts))
    df["main_metric_score"] = scores
    df["Main Rank"] = df["main_metric_score"].rank(method="min", ascending=False).astype(int)
    df["win_count_main_metrics"] = df[rank_cols].eq(1).sum(axis=1).astype(int)
    remarks = {
        "PPO/IPPO": "PPO base without behavior state",
        "PPO/IPPO+BS": "Best overall among candidate methods",
        "DQN+BS": "Strong baseline, close performance",
        "PressLight": "Stable pressure-based baseline",
        "PressLight+BS": "Seed-sensitive in current experiment",
    }
    df["Remark"] = df["Method"].map(remarks)
    return df[
        [
            "Method",
            "Behavior State",
            "rank_average_travel_time",
            "rank_average_queue_length",
            "rank_average_delay",
            "rank_throughput",
            "main_metric_score",
            "Main Rank",
            "win_count_main_metrics",
            "Remark",
        ]
    ].sort_values("Main Rank")


def paired_comparison(by_seed: pd.DataFrame, base_method: str, new_method: str, filename: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    base = by_seed[by_seed["experiment_name"] == base_method].set_index("seed")
    new = by_seed[by_seed["experiment_name"] == new_method].set_index("seed")
    for seed in sorted(set(base.index) & set(new.index)):
        for metric in MAIN_METRICS:
            base_value = as_float(base.loc[seed, metric])
            new_value = as_float(new.loc[seed, metric])
            improvement = pct_improve(new_value, base_value, LOWER_IS_BETTER[metric])
            raw_diff = new_value - base_value
            rows.append(
                {
                    "comparison": f"{new_method} vs {base_method}",
                    "seed": seed,
                    "metric": metric,
                    "lower_is_better": LOWER_IS_BETTER[metric],
                    f"{base_method}_value": base_value,
                    f"{new_method}_value": new_value,
                    "raw_difference_new_minus_base": raw_diff,
                    "improvement_percent": improvement,
                    "new_method_wins": improvement > 0 if not math.isnan(improvement) else False,
                }
            )
    detail = pd.DataFrame(rows)
    summaries = []
    for metric in MAIN_METRICS:
        part = detail[detail["metric"] == metric]
        vals = [as_float(v) for v in part["improvement_percent"]]
        win_count = int(part["new_method_wins"].sum())
        n = len(part)
        mean_imp = mean(vals)
        summaries.append(
            {
                "comparison": f"{new_method} vs {base_method}",
                "metric": metric,
                "win_count": win_count,
                "n_seeds": n,
                "mean_improvement_percent": mean_imp,
                "std_improvement_percent": std(vals),
                "coefficient_of_variation": coefficient_of_variation(vals),
                "effect_size_cohens_dz": effect_size(vals),
                "sign_test_p_two_sided_n3_auxiliary": sign_test_two_sided(win_count, n),
                "stable_advantage": win_count >= 2 and mean_imp > 0,
                "difference_large_enough_0p5pct_rule": abs(mean_imp) >= 0.5 if not math.isnan(mean_imp) else False,
            }
        )
    summary = pd.DataFrame(summaries)
    detail.to_csv(OUT_DIR / filename, index=False)
    return detail, summary


def build_final_behavior_state_gain(by_seed: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for base, new in [("PPO/IPPO", "PPO/IPPO+BS"), ("PressLight", "PressLight+BS")]:
        safe_base = base.replace("/", "_").replace("+", "plus").replace(" ", "_")
        detail, summary = paired_comparison(by_seed, base, new, f"_{safe_base}_tmp.csv")
        detail["comparison_type"] = "behavior_state_gain"
        summary["comparison_type"] = "behavior_state_gain_summary"
        parts.extend([detail, summary])
        tmp = OUT_DIR / f"_{safe_base}_tmp.csv"
        if tmp.exists():
            tmp.unlink()
    return pd.concat(parts, ignore_index=True, sort=False)


def build_pairwise_final(by_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    target = "PPO/IPPO+BS"
    for base in ["PPO/IPPO", "DQN+BS", "PressLight", "PressLight+BS"]:
        safe_base = base.replace("/", "_").replace("+", "plus").replace(" ", "_")
        detail, summary = paired_comparison(by_seed, base, target, f"_{safe_base}_pair_tmp.csv")
        summary["can_write_as_superior"] = summary["difference_large_enough_0p5pct_rule"] & summary["stable_advantage"]
        summary["preferred_wording"] = summary.apply(
            lambda r: "superior on this metric" if r["can_write_as_superior"] else "close or partial advantage",
            axis=1,
        )
        rows.extend([detail, summary])
        tmp = OUT_DIR / f"_{safe_base}_pair_tmp.csv"
        if tmp.exists():
            tmp.unlink()
    return pd.concat(rows, ignore_index=True, sort=False)


def format_mean_std(mean_std: pd.DataFrame, ranking: pd.DataFrame) -> pd.DataFrame:
    rank_map = ranking.set_index("Method")["Main Rank"].to_dict()
    remark_map = ranking.set_index("Method")["Remark"].to_dict()

    def fmt(row, metric):
        return f"{float(row[f'{metric}_mean']):.4f} ± {float(row[f'{metric}_std']):.4f}"

    rows = []
    for method in METHOD_ORDER:
        row = mean_std[mean_std["Method"] == method].iloc[0]
        rows.append(
            {
                "Method": method,
                "Behavior State": BEHAVIOR_STATE[method],
                "Travel Time mean ± std": fmt(row, "average_travel_time"),
                "Queue Length mean ± std": fmt(row, "average_queue_length"),
                "Delay mean ± std": fmt(row, "average_delay"),
                "Throughput mean ± std": fmt(row, "throughput"),
                "Main Rank": int(rank_map[method]),
                "Remark": remark_map[method],
            }
        )
    return pd.DataFrame(rows)


def make_figures(mean_std: pd.DataFrame, ranking: pd.DataFrame, ppo_effect_summary: pd.DataFrame, ppo_vs_dqn: pd.DataFrame, by_seed: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    colors = {
        "PPO/IPPO": "#8C8C8C",
        "PPO/IPPO+BS": "#0072B2",
        "DQN+BS": "#009E73",
        "PressLight": "#E69F00",
        "PressLight+BS": "#D55E00",
    }

    # 1. Main metrics.
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=160, facecolor="white")
    axes = axes.ravel()
    for ax, metric in zip(axes, MAIN_METRICS):
        y = mean_std[f"{metric}_mean"].astype(float)
        e = mean_std[f"{metric}_std"].astype(float)
        methods = mean_std["Method"].tolist()
        ax.bar(range(len(methods)), y, yerr=e, capsize=3, color=[colors[m] for m in methods])
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(["PPO", "PPO+BS", "DQN+BS", "Press", "Press+BS"], rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Final Main Traffic Metrics (mean ± std)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_final_main_metrics_bar.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_final_main_metrics_bar.pdf")
    plt.close(fig)

    # 2. PPO behavior-state gain.
    ppo_gain = ppo_effect_summary[ppo_effect_summary["metric"].isin(MAIN_METRICS)].copy()
    ppo_gain["label"] = ppo_gain["metric"].map(METRIC_LABELS)
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=160, facecolor="white")
    ax.bar(ppo_gain["label"], ppo_gain["mean_improvement_percent"], color="#0072B2")
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_ylabel("Improvement over PPO/IPPO (%)")
    ax.set_title("Behavior State Gain for PPO/IPPO")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ppo_behavior_state_gain.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_ppo_behavior_state_gain.pdf")
    plt.close(fig)

    # 3. PPO+BS vs DQN+BS seed-level comparison.
    pvd = ppo_vs_dqn[ppo_vs_dqn["metric"].isin(MAIN_METRICS) & ppo_vs_dqn["seed"].notna()].copy()
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=160, facecolor="white")
    for metric in MAIN_METRICS:
        part = pvd[pvd["metric"] == metric]
        ax.plot(part["seed"], part["improvement_percent"], marker="o", label=METRIC_LABELS[metric])
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_ylabel("PPO+BS improvement over DQN+BS (%)")
    ax.set_title("PPO/IPPO+BS vs DQN+BS by Seed")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ppo_bs_vs_dqn_bs.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_ppo_bs_vs_dqn_bs.pdf")
    plt.close(fig)

    # 4. Ranking score.
    rank = ranking.sort_values("Main Rank")
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=160, facecolor="white")
    ax.barh(rank["Method"], rank["main_metric_score"], color=[colors[m] for m in rank["Method"]])
    ax.invert_yaxis()
    ax.set_xlabel("Normalized main-metric score")
    ax.set_title("Final Algorithm Ranking")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_final_algorithm_ranking.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_final_algorithm_ranking.pdf")
    plt.close(fig)

    # 5. PressLight+BS seed sensitivity.
    press = by_seed[by_seed["experiment_name"].isin(["PressLight", "PressLight+BS"])].copy()
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.7), dpi=160, facecolor="white")
    for ax, metric in zip(axes, ["average_travel_time", "average_queue_length", "throughput"]):
        for method in ["PressLight", "PressLight+BS"]:
            part = press[press["experiment_name"] == method].sort_values("seed")
            ax.plot(part["seed"], part[metric], marker="o", label=method, color=colors[method])
        ax.set_title(METRIC_LABELS[metric])
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("PressLight+BS Seed Sensitivity")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_presslight_bs_seed_sensitivity.png", dpi=300)
    fig.savefig(FIG_DIR / "fig_presslight_bs_seed_sensitivity.pdf")
    plt.close(fig)

    return {
        "figure_data_main_metrics": mean_std,
        "figure_data_behavior_state_gain": ppo_gain,
        "figure_data_pairwise": pvd,
    }


def write_xlsx(path: Path, sheets: Dict[str, pd.DataFrame]) -> None:
    try:
        with pd.ExcelWriter(path) as writer:
            for name, df in sheets.items():
                df.to_excel(writer, sheet_name=name[:31], index=False)
        return
    except Exception:
        pass
    sheet_names = list(sheets.keys())
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            + "".join(
                f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                for i in range(1, len(sheet_names) + 1)
            )
            + "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(
                f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
                for i in range(1, len(sheet_names) + 1)
            )
            + "</Relationships>",
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
            + "".join(
                f'<sheet name="{escape(name[:31])}" sheetId="{i}" r:id="rId{i}"/>'
                for i, name in enumerate(sheet_names, 1)
            )
            + "</sheets></workbook>",
        )
        for i, name in enumerate(sheet_names, 1):
            df = sheets[name].copy().fillna("")
            rows = [list(df.columns)] + df.astype(str).values.tolist()
            xml_rows = []
            for r_idx, row in enumerate(rows, 1):
                cells = []
                for c_idx, value in enumerate(row, 1):
                    col = ""
                    n = c_idx
                    while n:
                        n, rem = divmod(n - 1, 26)
                        col = chr(65 + rem) + col
                    cells.append(f'<c r="{col}{r_idx}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>')
                xml_rows.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
            zf.writestr(
                f"xl/worksheets/sheet{i}.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                + "".join(xml_rows)
                + "</sheetData></worksheet>",
            )


def write_notes(ranking: pd.DataFrame, ppo_effect: pd.DataFrame, ppo_vs_dqn_summary: pd.DataFrame) -> None:
    press_note = [
        "# PressLight+BS seed44 final note",
        "",
        "- PressLight+BS seed44 is retained in all-seed formal reporting.",
        "- We do not delete seed44 or recompute a best-case PressLight+BS claim.",
        "- The all-seed mean shows that PressLight+BS is seed-sensitive under the current setting.",
        "- Mechanism-level explanation would require additional logs: action distribution, phase switching frequency, and per-intersection queue.",
        "- The formal paper table uses all seeds mean and standard deviation.",
    ]
    (OUT_DIR / "presslight_bs_seed44_final_note.md").write_text("\n".join(press_note) + "\n", encoding="utf-8")

    wording = [
        "# Paper Result Wording Recommendation",
        "",
        "## Recommended wording",
        "",
        "PPO/IPPO+BS achieves the best overall performance among the current candidate methods. In particular, it improves average travel time, average queue length, and throughput compared with the other candidates. Compared with PPO/IPPO without behavior-state input, PPO/IPPO+BS reduces average travel time, queue length, and delay under all three random seeds, indicating a stable practical gain from behavior heterogeneity state input in the current Changsha setting. Meanwhile, DQN+BS remains a strong baseline with close performance, suggesting that behavior-state enhancement is not tied to a single reinforcement learning framework.",
        "",
        "## Not recommended wording",
        "",
        "- Do not claim that PPO/IPPO+BS is statistically significantly superior to all methods.",
        "- Do not claim that PPO/IPPO+BS comprehensively dominates DQN+BS.",
        "- Do not claim that behavior state is stable and effective for every algorithm.",
        "- Do not call PressLight+BS a failure; describe it as seed-sensitive in the current experiment.",
        "- Do not remove seed44 and then claim PressLight+BS is best.",
        "",
        "## Likely reviewer questions and responses",
        "",
        "- Q: Only three seeds are used. A: We report paired improvements, win counts, effect sizes, and mean ± std; significance claims are deliberately avoided.",
        "- Q: Why is reward not used for ranking? A: reward scales differ across algorithm families, so traffic-efficiency metrics are used for cross-algorithm ranking.",
        "- Q: Why keep PressLight+BS seed44? A: removing it would overstate robustness; all-seed reporting is more conservative.",
        "- Q: Does behavior state help PPO? A: PPO/IPPO+BS wins over PPO/IPPO in travel time, queue, and delay for all three seeds, with positive mean improvements.",
    ]
    (OUT_DIR / "paper_result_wording_recommendation.md").write_text("\n".join(wording) + "\n", encoding="utf-8")

    best = ranking.sort_values("Main Rank").iloc[0]["Method"]
    dqn_rank = int(ranking[ranking["Method"] == "DQN+BS"].iloc[0]["Main Rank"])
    method_report = [
        "# Final Method Selection Report",
        "",
        f"1. Main candidate: {best}.",
        f"2. DQN+BS positioning: strong baseline and robustness reference; current rank={dqn_rank}.",
        "3. PressLight / PressLight+BS positioning: pressure-based signal-control comparison. PressLight is stable; PressLight+BS is seed-sensitive.",
        "4. Continue 300ep: not recommended now. Current evidence is sufficient for result writing with cautious wording.",
        "5. Continue tuning BHA-DDQN: not recommended as the main path in this stage.",
        "6. Add CoLight: optional future work or extension, not required for the current main storyline.",
        "7. Enter paper result writing: yes, with cautious wording and all-seed reporting.",
        "8. Suggested storyline: behavior-heterogeneity-state-enhanced reinforcement learning framework for signal control.",
    ]
    (OUT_DIR / "final_method_selection_report.md").write_text("\n".join(method_report) + "\n", encoding="utf-8")

    appendix = [
        "",
        "## Stage 5J Statistical Robustness and Paper Figure Freeze",
        "",
        f"- Final paper result directory: `{OUT_DIR.relative_to(ROOT)}`",
        "- PPO/IPPO base 200ep has completed 3/3 seeds.",
        "- PPO/IPPO+BS shows stable behavior-state gain over PPO/IPPO base in travel time, queue, and delay for 3/3 seeds.",
        "- PPO/IPPO+BS is selected as the current main candidate method.",
        "- DQN+BS is retained as a strong baseline with close performance.",
        "- PressLight and PressLight+BS are retained as pressure-based comparisons; PressLight+BS seed44 is retained and noted as seed-sensitive.",
        "- Reward is not used for cross-algorithm main ranking.",
        "- Continuing to 300ep is not recommended at this point.",
        "- The project can move into paper result writing with cautious wording.",
    ]
    with DOC_FILE.open("a", encoding="utf-8") as f:
        f.write("\n".join(appendix) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    by_seed = load_final_by_seed()
    mean_std = build_mean_std(by_seed)
    ranking = build_ranking(mean_std)
    table = format_mean_std(mean_std, ranking)
    ppo_effect, ppo_effect_summary = paired_comparison(by_seed, "PPO/IPPO", "PPO/IPPO+BS", "ppo_behavior_state_effect_detail.csv")
    ppo_effect_out = pd.concat([ppo_effect, ppo_effect_summary], ignore_index=True, sort=False)
    ppo_vs_dqn, ppo_vs_dqn_summary = paired_comparison(by_seed, "DQN+BS", "PPO/IPPO+BS", "ppo_bs_vs_dqn_bs_final_comparison_detail.csv")
    ppo_vs_dqn_out = pd.concat([ppo_vs_dqn, ppo_vs_dqn_summary], ignore_index=True, sort=False)
    behavior_gain = build_final_behavior_state_gain(by_seed)
    pairwise = build_pairwise_final(by_seed)

    by_seed.to_csv(OUT_DIR / "final_summary_by_seed.csv", index=False)
    mean_std.to_csv(OUT_DIR / "final_summary_mean_std.csv", index=False)
    ranking.to_csv(OUT_DIR / "final_main_metric_ranking.csv", index=False)
    behavior_gain.to_csv(OUT_DIR / "final_behavior_state_gain.csv", index=False)
    pairwise.to_csv(OUT_DIR / "final_pairwise_comparison.csv", index=False)
    ppo_effect_out.to_csv(OUT_DIR / "ppo_behavior_state_effect.csv", index=False)
    ppo_vs_dqn_out.to_csv(OUT_DIR / "ppo_bs_vs_dqn_bs_final_comparison.csv", index=False)
    table.to_csv(OUT_DIR / "table_main_results.csv", index=False)

    fig_data = make_figures(mean_std, ranking, ppo_effect_summary, ppo_vs_dqn, by_seed)
    write_xlsx(OUT_DIR / "table_main_results.xlsx", {"table_main_results": table})
    write_notes(ranking, ppo_effect_summary, ppo_vs_dqn_summary)
    sheets = {
        "final_summary_by_seed": by_seed,
        "final_summary_mean_std": mean_std,
        "final_main_metric_ranking": ranking,
        "ppo_behavior_state_effect": ppo_effect_out,
        "ppo_bs_vs_dqn_bs": ppo_vs_dqn_out,
        "presslight_seed44_note": pd.DataFrame({"note": (OUT_DIR / "presslight_bs_seed44_final_note.md").read_text(encoding="utf-8").splitlines()}),
        "table_main_results": table,
        "figure_data_main_metrics": fig_data["figure_data_main_metrics"],
        "figure_data_behavior_state_gain": fig_data["figure_data_behavior_state_gain"],
        "figure_data_pairwise": fig_data["figure_data_pairwise"],
    }
    write_xlsx(OUT_DIR / "final_paper_results_overview.xlsx", sheets)

    print(
        {
            "final_summary_by_seed_rows": len(by_seed),
            "final_summary_mean_std_rows": len(mean_std),
            "best_method": ranking.sort_values("Main Rank").iloc[0]["Method"],
            "output_dir": str(OUT_DIR),
        }
    )


if __name__ == "__main__":
    main()
