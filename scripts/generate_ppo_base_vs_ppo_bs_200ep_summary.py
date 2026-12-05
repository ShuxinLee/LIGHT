from __future__ import annotations

import csv
import math
import re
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
STATUS_FILE = ROOT / "outputs" / "behavior_signal_summary" / "ppo_base_200ep_run_status.csv"
TOP_BY_SEED = ROOT / "outputs" / "behavior_signal_summary" / "top_algorithm_200ep" / "summary_by_seed.csv"
OUT_DIR = ROOT / "outputs" / "behavior_signal_summary" / "ppo_base_200ep"
FIG_DIR = OUT_DIR / "figures"
DOC_FILE = ROOT / "docs" / "behavior_signal_gpu_speedup_report.md"

SEEDS = ["42", "43", "44"]
MAIN_METRICS = ["average_travel_time", "average_queue_length", "average_delay", "throughput"]
ALL_METRICS = MAIN_METRICS + ["average_reward"]
LOWER_IS_BETTER = {
    "average_travel_time": True,
    "average_queue_length": True,
    "average_delay": True,
    "throughput": False,
    "average_reward": False,
}
METRIC_LABELS = {
    "average_travel_time": "Travel time",
    "average_queue_length": "Queue length",
    "average_delay": "Delay",
    "throughput": "Throughput",
    "average_reward": "Reward",
}

FINAL_RE = re.compile(
    r"Final Travel Time is\s+([-+0-9.]+),\s+mean rewards:\s+([-+0-9.]+),\s+queue:\s+([-+0-9.]+),\s+delay:\s+([-+0-9.]+),\s+throughput:\s+([-+0-9.]+)"
)
STEP_RE = re.compile(
    r"step:3600/3600,\s+(?:q_loss|loss|actor_loss|critic_loss):?[-+0-9.eE]*,?\s*"
    r"rewards:([-+0-9.]+),\s+queue:([-+0-9.]+),\s+delay:([-+0-9.]+),\s+throughput:([-+0-9.]+)"
)
EPISODE_RE = re.compile(r"episode:(\d+)/(\d+),\s+real avg travel time:([-+0-9.]+)")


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


def parse_log(log_path: Path) -> tuple[Dict[str, float], pd.DataFrame, Dict[str, bool]]:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    final = None
    for match in FINAL_RE.finditer(text):
        final = match
    if final is None:
        metrics = {metric: math.nan for metric in ALL_METRICS}
    else:
        metrics = {
            "average_travel_time": float(final.group(1)),
            "average_reward": float(final.group(2)),
            "average_queue_length": float(final.group(3)),
            "average_delay": float(final.group(4)),
            "throughput": float(final.group(5)),
        }

    rows: List[Dict[str, float]] = []
    pending_step = None
    for line in text.splitlines():
        sm = STEP_RE.search(line)
        if sm:
            pending_step = {
                "average_reward": float(sm.group(1)),
                "average_queue_length": float(sm.group(2)),
                "average_delay": float(sm.group(3)),
                "throughput": float(sm.group(4)),
            }
            continue
        em = EPISODE_RE.search(line)
        if em:
            row = {
                "episode": int(em.group(1)),
                "episode_total": int(em.group(2)),
                "average_travel_time": float(em.group(3)),
            }
            if pending_step:
                row.update(pending_step)
                pending_step = None
            rows.append(row)
    low = text.lower()
    flags = {
        "traceback_found": "traceback" in low,
        "cuda_error_found": "cuda error" in low or "out of memory" in low,
        "phase_error_found": "phase index" in low,
        "shape_error_found": "observation shape" in low or "reward shape" in low,
        "action_error_found": "action space" in low,
        "behavior_error_found": "behavior_data error" in low,
        "episode_200_seen": "episode:200/200" in text,
        "final_metrics_seen": final is not None,
    }
    return metrics, pd.DataFrame(rows), flags


def load_base_results() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    status = pd.read_csv(STATUS_FILE, dtype=str).fillna("")
    status["seed"] = status["seed"].astype(str)
    rows = []
    episode_parts = []
    flag_rows = []
    for _, row in status.iterrows():
        log_path = Path(row["log_path"])
        metrics, episodes, flags = parse_log(log_path)
        rec = row.to_dict()
        rec.update(metrics)
        rec["experiment_name"] = "PPO/IPPO"
        rec["behavior_state_enabled"] = False
        rec["behavior_reward_enabled"] = False
        rows.append(rec)
        if not episodes.empty:
            episodes.insert(0, "algorithm_name", "PPO/IPPO")
            episodes.insert(1, "seed", row["seed"])
            episodes.insert(2, "prefix", row["prefix"])
            episode_parts.append(episodes)
        flag_rows.append({"prefix": row["prefix"], "seed": row["seed"], **flags})
    base = pd.DataFrame(rows)
    ep = pd.concat(episode_parts, ignore_index=True) if episode_parts else pd.DataFrame()
    flags = pd.DataFrame(flag_rows)
    return base, ep, flags


def load_ppo_bs_results() -> pd.DataFrame:
    top = pd.read_csv(TOP_BY_SEED, dtype=str).fillna("")
    part = top[top["experiment_name"] == "PPO/IPPO+BS"].copy()
    part["seed"] = part["seed"].astype(str)
    for metric in ALL_METRICS:
        part[metric] = part[metric].map(as_float)
    part["behavior_state_enabled"] = True
    part["behavior_reward_enabled"] = False
    return part


def mean_std_table(combined: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for alg in ["PPO/IPPO", "PPO/IPPO+BS"]:
        part = combined[combined["experiment_name"] == alg]
        rec = {"algorithm_name": alg, "n_seeds": len(part)}
        for metric in ALL_METRICS:
            xs = [as_float(v) for v in part[metric]]
            rec[f"{metric}_mean"] = mean(xs)
            rec[f"{metric}_std"] = std(xs)
            rec[f"{metric}_min"] = min(xs)
            rec[f"{metric}_max"] = max(xs)
        rows.append(rec)
    return pd.DataFrame(rows)


def pairwise_table(base: pd.DataFrame, bs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        b0 = base[base["seed"] == seed]
        b1 = bs[bs["seed"] == seed]
        if b0.empty or b1.empty:
            continue
        b0 = b0.iloc[0]
        b1 = b1.iloc[0]
        for metric in ALL_METRICS:
            base_value = as_float(b0[metric])
            bs_value = as_float(b1[metric])
            improvement = pct_improve(bs_value, base_value, LOWER_IS_BETTER[metric])
            rows.append(
                {
                    "seed": seed,
                    "metric": metric,
                    "lower_is_better": LOWER_IS_BETTER[metric],
                    "ppo_base": base_value,
                    "ppo_bs": bs_value,
                    "bs_improvement_percent": improvement,
                    "ppo_bs_wins": improvement > 0 if not math.isnan(improvement) else False,
                }
            )
    return pd.DataFrame(rows)


def pairwise_summary(pairwise: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ALL_METRICS:
        part = pairwise[pairwise["metric"] == metric]
        vals = [as_float(v) for v in part["bs_improvement_percent"]]
        rows.append(
            {
                "metric": metric,
                "win_count": int(part["ppo_bs_wins"].sum()),
                "n_seeds": len(part),
                "mean_improvement_percent": mean(vals),
                "std_improvement_percent": std(vals),
                "stable_advantage": int(part["ppo_bs_wins"].sum()) >= 2,
            }
        )
    return pd.DataFrame(rows)


def integrity_table(base: pd.DataFrame, flags: pd.DataFrame, pairwise: pd.DataFrame) -> pd.DataFrame:
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check_name": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    counts = base["status"].value_counts().to_dict()
    add("ppo_base_completed_count", counts.get("COMPLETED", 0) == 3, str(counts))
    add("no_running", counts.get("RUNNING", 0) == 0, str(counts))
    add("no_pending", counts.get("PENDING", 0) == 0 and counts.get("PENDING_RETRY", 0) == 0, str(counts))
    add("no_failed", counts.get("FAILED", 0) == 0, str(counts))
    add("seeds_complete", sorted(base["seed"].astype(str).tolist()) == SEEDS, ",".join(base["seed"].astype(str).tolist()))
    add("base_behavior_state_false", not bool(base["behavior_state_enabled"].any()), "behavior_state=false")
    add("base_behavior_reward_false", not bool(base["behavior_reward_enabled"].any()), "behavior_reward=false")
    add("pairwise_rows", len(pairwise) == len(SEEDS) * len(ALL_METRICS), f"rows={len(pairwise)}")
    if not flags.empty:
        for col in ["traceback_found", "cuda_error_found", "phase_error_found", "shape_error_found", "action_error_found", "behavior_error_found"]:
            add(f"no_{col}", not bool(flags[col].any()), f"{col}={int(flags[col].sum())}")
        add("episode_200_seen_all", bool(flags["episode_200_seen"].all()), str(flags[["seed", "episode_200_seen"]].to_dict("records")))
        add("final_metrics_seen_all", bool(flags["final_metrics_seen"].all()), str(flags[["seed", "final_metrics_seen"]].to_dict("records")))
    return pd.DataFrame(checks)


def make_figures(mean_std: pd.DataFrame, pairwise_summary_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    label_map = {"PPO/IPPO": "PPO", "PPO/IPPO+BS": "PPO+BS"}
    for metric in MAIN_METRICS:
        vals = mean_std[["algorithm_name", f"{metric}_mean", f"{metric}_std"]].copy()
        vals["label"] = vals["algorithm_name"].map(label_map)
        fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=160)
        ax.bar(vals["label"], vals[f"{metric}_mean"], yerr=vals[f"{metric}_std"], capsize=4, color=["#6f7f8f", "#2f6f8f"])
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(f"PPO base vs PPO+BS: {METRIC_LABELS[metric]}")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        stem = FIG_DIR / f"fig_ppo_base_vs_bs_{metric}"
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        fig.savefig(stem.with_suffix(".pdf"))
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=160)
    part = pairwise_summary_df[pairwise_summary_df["metric"].isin(MAIN_METRICS)].copy()
    part["label"] = part["metric"].map(METRIC_LABELS)
    colors = ["#2f6f8f" if v >= 0 else "#b75d5d" for v in part["mean_improvement_percent"]]
    ax.bar(part["label"], part["mean_improvement_percent"], color=colors)
    ax.axhline(0, color="#444", linewidth=0.8)
    ax.set_ylabel("PPO+BS improvement over PPO (%)")
    ax.set_title("Behavior State gain for PPO/IPPO")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    stem = FIG_DIR / "fig_ppo_bs_behavior_state_gain"
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def write_minimal_xlsx(path: Path, sheets: Dict[str, pd.DataFrame]) -> None:
    try:
        with pd.ExcelWriter(path) as writer:
            for name, df in sheets.items():
                df.to_excel(writer, sheet_name=name[:31], index=False)
        return
    except Exception:
        pass
    # Minimal OOXML fallback, enough for Excel/WPS to open multiple sheets.
    path.parent.mkdir(parents=True, exist_ok=True)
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
                    cells.append(
                        f'<c r="{col}{r_idx}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'
                    )
                xml_rows.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
            zf.writestr(
                f"xl/worksheets/sheet{i}.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                + "".join(xml_rows)
                + "</sheetData></worksheet>",
            )


def write_report(
    mean_std: pd.DataFrame,
    pairwise_summary_df: pd.DataFrame,
    integrity: pd.DataFrame,
) -> None:
    ranking_metric = "average_travel_time"
    base_tt = float(mean_std.loc[mean_std["algorithm_name"] == "PPO/IPPO", f"{ranking_metric}_mean"].iloc[0])
    bs_tt = float(mean_std.loc[mean_std["algorithm_name"] == "PPO/IPPO+BS", f"{ranking_metric}_mean"].iloc[0])
    main_gain = pairwise_summary_df[pairwise_summary_df["metric"].isin(MAIN_METRICS)].copy()
    all_stable = bool(main_gain["stable_advantage"].all())
    wins = {row["metric"]: int(row["win_count"]) for _, row in main_gain.iterrows()}
    lines = [
        "# PPO Base vs PPO+BS 200ep Summary Diagnosis",
        "",
        "## Integrity",
        f"- PPO base completed runs: {int((integrity['check_name'].eq('ppo_base_completed_count') & integrity['status'].eq('PASS')).sum()) > 0}",
        f"- Integrity failures: {int((integrity['status'] == 'FAIL').sum())}",
        "",
        "## Main Findings",
        f"- PPO/IPPO base mean travel time: {base_tt:.4f}",
        f"- PPO/IPPO+BS mean travel time: {bs_tt:.4f}",
        "- PPO/IPPO+BS seed-level wins over PPO base:",
    ]
    for metric in MAIN_METRICS:
        row = pairwise_summary_df[pairwise_summary_df["metric"] == metric].iloc[0]
        lines.append(
            f"  - {metric}: {int(row['win_count'])}/{int(row['n_seeds'])}, "
            f"mean improvement={float(row['mean_improvement_percent']):.4f}%"
        )
    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "- This diagnosis only tests whether Behavior State helps PPO/IPPO under the current 200ep Changsha setting.",
            "- Do not treat this as a final paper conclusion without checking statistical uncertainty and cross-scenario robustness.",
            f"- Stable advantage across all main metrics: {all_stable}",
            "",
            "## Recommendation",
            "- If PPO/IPPO+BS wins at least 2/3 seeds on most main metrics, it can remain the current main candidate.",
            "- If improvements are tiny, describe them as marginal and keep DQN+BS as a strong baseline.",
        ]
    )
    (OUT_DIR / "ppo_base_vs_ppo_bs_200ep_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    appendix = [
        "",
        "## Stage 5I PPO Base vs PPO+BS 200ep",
        "",
        f"- PPO base status file: `{STATUS_FILE.relative_to(ROOT)}`",
        f"- Summary directory: `{OUT_DIR.relative_to(ROOT)}`",
        f"- PPO+BS vs PPO base travel time wins: {wins.get('average_travel_time', 0)}/3",
        f"- PPO+BS vs PPO base queue wins: {wins.get('average_queue_length', 0)}/3",
        f"- PPO+BS vs PPO base delay wins: {wins.get('average_delay', 0)}/3",
        f"- PPO+BS vs PPO base throughput wins: {wins.get('throughput', 0)}/3",
        "- Reward is not used as the main cross-method ranking criterion.",
    ]
    with DOC_FILE.open("a", encoding="utf-8") as f:
        f.write("\n".join(appendix) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base, base_episodes, flags = load_base_results()
    bs = load_ppo_bs_results()
    combined = pd.concat([base, bs], ignore_index=True, sort=False)
    mean_std = mean_std_table(combined)
    pairwise = pairwise_table(base, bs)
    pair_sum = pairwise_summary(pairwise)
    integrity = integrity_table(base, flags, pairwise)

    base.to_csv(OUT_DIR / "ppo_base_summary_by_seed.csv", index=False)
    combined.to_csv(OUT_DIR / "ppo_base_vs_ppo_bs_by_seed.csv", index=False)
    mean_std.to_csv(OUT_DIR / "ppo_base_vs_ppo_bs_mean_std.csv", index=False)
    pairwise.to_csv(OUT_DIR / "ppo_base_vs_ppo_bs_pairwise.csv", index=False)
    pair_sum.to_csv(OUT_DIR / "ppo_base_vs_ppo_bs_pairwise_summary.csv", index=False)
    integrity.to_csv(OUT_DIR / "ppo_base_vs_ppo_bs_integrity_check.csv", index=False)
    flags.to_csv(OUT_DIR / "ppo_base_log_error_flags.csv", index=False)
    if not base_episodes.empty:
        base_episodes.to_csv(OUT_DIR / "ppo_base_episode_metrics.csv", index=False)
    make_figures(mean_std, pair_sum)
    write_minimal_xlsx(
        OUT_DIR / "ppo_base_vs_ppo_bs_200ep_overview.xlsx",
        {
            "integrity": integrity,
            "by_seed": combined,
            "mean_std": mean_std,
            "pairwise": pairwise,
            "pairwise_summary": pair_sum,
            "error_flags": flags,
        },
    )
    write_report(mean_std, pair_sum, integrity)
    print(
        {
            "ppo_base_runs": len(base),
            "combined_rows": len(combined),
            "integrity_failures": int((integrity["status"] == "FAIL").sum()),
            "output_dir": str(OUT_DIR),
        }
    )


if __name__ == "__main__":
    main()
