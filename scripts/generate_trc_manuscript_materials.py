# -*- coding: utf-8 -*-
"""Generate TR-C-oriented manuscript materials for the behavior-state paper.

This script only reads frozen experiment summaries and drafts paper-support
materials. It does not modify algorithms, rewards, actions, observations, or
experimental outputs.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper_behavior_state_signal_control"
MANUSCRIPT_DIR = PAPER_DIR / "manuscript"
NOTES_DIR = PAPER_DIR / "notes"
TABLES_DIR = PAPER_DIR / "tables"
REF_DIR = PAPER_DIR / "references"
LOG_DIR = PAPER_DIR / "logs"
RESULT_DIR = ROOT / "outputs" / "behavior_signal_summary" / "final_paper_results"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def safe_float(value: str) -> float | None:
    try:
        if value is None:
            return None
        text = str(value).strip()
        if not text or text.upper() == "UNAVAILABLE":
            return None
        return float(text)
    except ValueError:
        return None


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    return f"{value:.{digits}f}"


def metric_label(metric: str) -> str:
    labels = {
        "average_travel_time": "Travel time (↓)",
        "average_queue_length": "Queue length (↓)",
        "average_delay": "Delay (↓)",
        "throughput": "Throughput (↑)",
    }
    return labels.get(metric, metric)


def method_short(method: str) -> str:
    return {
        "PPO/IPPO+BS": "PPO/IPPO+BS",
        "PPO/IPPO": "PPO/IPPO",
        "DQN+BS": "DQN+BS",
        "PressLight": "PressLight",
        "PressLight+BS": "PressLight+BS",
    }.get(method, method)


def md_table(headers: list[str], rows: list[list[str]], note: str | None = None) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    if note:
        lines.append("")
        lines.append(f"注：{note}")
    return "\n".join(lines)


def latex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("{", "\\{")
        .replace("}", "\\}")
    )


def latex_table(
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[str]],
    note: str,
) -> str:
    align = "l" + "c" * (len(headers) - 1)
    header_line = " & ".join(latex_escape(h) for h in headers) + r" \\"
    body = "\n".join(" & ".join(latex_escape(c) for c in row) + r" \\" for row in rows)
    return f"""
\\begin{{table}}[htbp]
\\centering
\\caption{{{latex_escape(caption)}}}
\\label{{{label}}}
\\begin{{tabular}}{{{align}}}
\\toprule
{header_line}
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\begin{{tablenotes}}
\\small
\\item {latex_escape(note)}
\\end{{tablenotes}}
\\end{{table}}
""".strip()


def mean_std(row: dict[str, str], metric: str, digits: int = 3) -> str:
    mean = safe_float(row.get(f"{metric}_mean", ""))
    std = safe_float(row.get(f"{metric}_std", ""))
    if mean is None:
        return "N/A"
    if std is None:
        return fmt(mean, digits)
    return f"{fmt(mean, digits)} ± {fmt(std, digits)}"


def generate_scope_alignment() -> None:
    text = """
# TR-C Scope Alignment

## 1. 与 Transportation Research Part C 的契合点

Transportation Research Part C: Emerging Technologies 关注新兴信息技术、智能交通系统、仿真与决策方法在交通系统中的应用。本文的核心不是提出一个单一强化学习算法，而是将外部驾驶行为识别结果转化为可进入信号控制状态空间的行为状态，并在城市路网信号控制任务中验证该信息通道的作用。该定位与 TR-C 对 emerging technologies、data-driven traffic management 和 intelligent transportation systems 的关注一致。

本文的技术主线可以概括为：驾驶行为异质性数据 → 交叉口-时间行为状态 → 仅信号控制的强化学习环境 → 多类控制算法 benchmark → 城市路网运行指标评估。该链条强调交通系统状态感知能力，而不是车辆路径诱导或交通分配。

## 2. 为什么不应写成纯算法论文

实验结果表明，PPO/IPPO+BS 在最终候选方法中综合主指标排名第 1，但 DQN+BS 与其差距很小，PressLight 类方法也提供了重要的压力控制参照。因此，论文贡献不宜表述为某个算法取得压倒性优势，而应强调行为状态增强框架的可迁移接口、benchmarking 过程和算法适配性分析。

纯算法论文通常需要突出网络结构或优化目标的理论新颖性。本文更适合 TR-C 的原因在于：行为异质性作为交通系统新型感知信息进入控制闭环，且所有方法在固定 OD、固定 route 和仅信号相位动作空间下进行比较，能够更清晰地识别行为状态输入对控制系统的影响。

## 3. 需要强调的交通系统意义

- 行为状态增强提供了一种将微观驾驶风格信息接入路网信号控制的工程化路径。
- 仅信号控制设定避免将驾驶风格误解释为路径选择概率，保持需求输入和 route 文件一致。
- 评价重点应放在 average travel time、average queue length、average delay 和 throughput 等交通运行指标上。
- PPO/IPPO+BS 相对 PPO/IPPO base 的增益支持行为状态对策略学习有帮助，但该结论仍受单一路网、3 个 seeds 和行为覆盖率限制。
- DQN+BS 与 PPO/IPPO+BS 表现接近，说明行为状态增强并不依赖单一强化学习框架。

## 4. 需要弱化的内容

- 弱化 BHA-DDQN 作为当前主方法的叙事，因为冻结结果并不支持其作为最终主线。
- 弱化 reward 的跨算法排序作用，reward 可作为训练过程参考，而非主交通绩效排名依据。
- 弱化对所有城市路网、所有需求水平或所有算法类别的泛化表述。
- 弱化行为奖励项，因为最终主线未启用 behavior reward，且前期诊断显示其稳定性不足。

## 5. 摘要、引言和结论中的 TR-C 表述建议

摘要中应突出“data-driven behavior-state interface for urban traffic signal control”。引言中应说明现有 RL 信号控制主要依赖流量、队列、压力等交通状态，而对驾驶行为结构进入控制系统的讨论不足。结论中应谨慎表述：在 Changsha 4x4 案例与当前数据覆盖条件下，行为状态增强对 PPO/IPPO 表现出稳定增益，并在 DQN 框架下也形成强基线。

## 6. 审稿人可能关注的问题

- **Benchmarking**：为什么选择 PPO/IPPO、DQN、PressLight；如何保证训练预算一致；为什么 CoLight 未进入最终主表。
- **Transferability**：单一 Changsha 4x4 路网是否足够；未来是否需要更多城市、更多需求水平和更高覆盖率行为数据。
- **Open science**：是否能提供配置、脚本、行为状态构建流程和随机种子。
- **Data availability**：驾驶行为数据是否受隐私或授权限制；是否提供处理后聚合行为分布。
- **Simulation validity**：SUMO/libsumo 设置、固定 route 设定和仅信号控制边界是否清晰。
"""
    write_text(NOTES_DIR / "trc_scope_alignment.md", text)


def generate_titles_highlights() -> None:
    text = """
# TR-C Title, Highlights, and Graphical Abstract Draft

## English Title Options

1. Behavior-State-Aware Reinforcement Learning for Urban Traffic Signal Control under Driving Behavior Heterogeneity
2. A Behavior-State-Augmented Reinforcement Learning Framework for Urban Traffic Signal Control under Driving Behavior Heterogeneity
3. Integrating Driving Behavior Heterogeneity into Reinforcement-Learning-Based Urban Traffic Signal Control

## 中文题目建议

1. 驾驶行为异质性状态增强的城市路网强化学习信号控制方法
2. 面向城市路网信号控制的驾驶行为异质性状态增强强化学习框架
3. 融合驾驶行为异质性的城市交通信号控制强化学习方法

## Highlights

- Driving behavior heterogeneity is encoded as signal-control states.
- A signal-control-only setting keeps OD and routes fixed.
- PPO/IPPO+BS improves traffic metrics over PPO/IPPO across seeds.
- DQN, PPO/IPPO, and PressLight are benchmarked on Changsha 4x4.
- Behavior-state augmentation is evaluated for urban network control.

## Graphical Abstract 文案

图示可采用从左到右的流程：外部驾驶行为识别模块将车辆出行划分为 Calm、Neutral 和 Aggressive 三类；行为分布按网格和时间片聚合，并通过交叉口-网格映射转化为交叉口行为状态；在固定 OD 和固定 route 的仅信号控制环境中，行为状态与交通状态共同输入强化学习信号控制智能体；最后用 average travel time、queue length、delay 和 throughput 对 PPO/IPPO、DQN 与 PressLight 类方法进行 benchmark。图中应明确标注：车辆路径不由智能体修改，动作空间仅为信号相位控制。

## Cover Letter Scope Fit Paragraph

This manuscript fits the scope of Transportation Research Part C: Emerging Technologies by studying how data-driven driving behavior heterogeneity can be integrated into urban traffic signal control. Rather than proposing a route guidance or dynamic traffic assignment method, the paper develops a signal-control-only framework in which OD demand and vehicle routes remain fixed while behavior-state information is incorporated into reinforcement-learning-based controllers. Using a Changsha 4x4 urban network, the study benchmarks PPO/IPPO, DQN, and PressLight variants to examine algorithm suitability and network-level operational impacts. The results highlight the potential of behavior-state augmentation for intelligent transportation systems while also reporting limitations related to behavior-data coverage and scenario transferability.
"""
    write_text(MANUSCRIPT_DIR / "trc_title_highlights_graphical_abstract.md", text)


def generate_endnote_files() -> None:
    rows = [
        {
            "section": "Introduction",
            "paragraph_id": "INT-01",
            "claim_to_support": "Deep reinforcement learning has been widely studied for adaptive traffic signal control.",
            "suggested_reference_type": "review or survey",
            "suggested_keywords": "deep reinforcement learning traffic signal control review urban network",
            "must_be_verified": "yes",
            "endnote_insert_status": "pending",
            "notes": "Prefer recent survey plus one classic RL-TSC paper.",
        },
        {
            "section": "Introduction",
            "paragraph_id": "INT-02",
            "claim_to_support": "Driving behavior heterogeneity affects traffic flow, queue discharge, delay, safety, or emissions.",
            "suggested_reference_type": "empirical traffic behavior study",
            "suggested_keywords": "driving behavior heterogeneity traffic flow queue discharge delay safety emissions",
            "must_be_verified": "yes",
            "endnote_insert_status": "pending",
            "notes": "Use verified transportation journals; do not cite from memory.",
        },
        {
            "section": "Related Work",
            "paragraph_id": "RW-01",
            "claim_to_support": "DQN/DDQN variants have been applied to signal phase selection.",
            "suggested_reference_type": "method paper",
            "suggested_keywords": "DQN traffic signal control phase selection",
            "must_be_verified": "yes",
            "endnote_insert_status": "pending",
            "notes": "Insert once exact paper metadata is checked in EndNote.",
        },
        {
            "section": "Related Work",
            "paragraph_id": "RW-02",
            "claim_to_support": "PPO and independent PPO can be used for multi-intersection control with discrete signal actions.",
            "suggested_reference_type": "original PPO and traffic-control application",
            "suggested_keywords": "PPO original paper IPPO traffic signal control multi-agent",
            "must_be_verified": "yes",
            "endnote_insert_status": "pending",
            "notes": "Original PPO paper must be verified before submission.",
        },
        {
            "section": "Related Work",
            "paragraph_id": "RW-03",
            "claim_to_support": "Pressure-based signal control and PressLight are important baselines.",
            "suggested_reference_type": "baseline method paper",
            "suggested_keywords": "MaxPressure PressLight traffic signal control pressure",
            "must_be_verified": "yes",
            "endnote_insert_status": "pending",
            "notes": "Need both classical pressure control and PressLight references.",
        },
        {
            "section": "Related Work",
            "paragraph_id": "RW-04",
            "claim_to_support": "CoLight and graph attention methods model coordination among intersections.",
            "suggested_reference_type": "graph-based signal control paper",
            "suggested_keywords": "CoLight graph attention traffic signal control",
            "must_be_verified": "yes",
            "endnote_insert_status": "pending",
            "notes": "Useful for explaining why graph methods are future work or screening candidates.",
        },
        {
            "section": "Method",
            "paragraph_id": "MTH-01",
            "claim_to_support": "SUMO is a microscopic traffic simulation platform used for signal-control experiments.",
            "suggested_reference_type": "simulation software paper or documentation",
            "suggested_keywords": "SUMO microscopic traffic simulation traffic signal control",
            "must_be_verified": "yes",
            "endnote_insert_status": "pending",
            "notes": "Use official SUMO paper/documentation if verified.",
        },
        {
            "section": "Discussion",
            "paragraph_id": "DIS-01",
            "claim_to_support": "Emerging ITS technologies support data-driven sensing and adaptive traffic management.",
            "suggested_reference_type": "TR-C or ITS review",
            "suggested_keywords": "Transportation Research Part C emerging technologies intelligent transportation systems adaptive traffic management",
            "must_be_verified": "yes",
            "endnote_insert_status": "pending",
            "notes": "Use verified TR-C/Elsevier literature where possible.",
        },
    ]
    fieldnames = [
        "section",
        "paragraph_id",
        "claim_to_support",
        "suggested_reference_type",
        "suggested_keywords",
        "must_be_verified",
        "endnote_insert_status",
        "notes",
    ]
    write_csv(REF_DIR / "endnote_citation_placeholder_map.csv", rows, fieldnames)

    plan = """
# EndNote Literature Search Plan

本清单只定义检索任务，不生成参考文献条目。所有文献必须由 EndNote、数据库或 DOI 检索核验后再插入正文。

| Topic | Recommended keywords | Databases | Must cite? | Best section | EndNote import suggestion |
| --- | --- | --- | --- | --- | --- |
| 深度强化学习交通信号控制综述 | "deep reinforcement learning" "traffic signal control" review | Web of Science; Scopus; ScienceDirect; IEEE Xplore | Yes | Introduction / Related work | 先导入近五年综述，再补经典方法 |
| DQN/DDQN 信号控制应用 | "DQN" "traffic signal control" "phase" | Web of Science; IEEE Xplore; ACM DL | Yes | Related work / Baselines | 优先核验方法名、任务设定和动作空间 |
| PPO/IPPO/MAPPO 交通控制应用 | "PPO" "IPPO" "MAPPO" "traffic signal control" | Web of Science; Scopus; arXiv for preprints only | Yes | Related work / Method | PPO 原始文献与交通应用文献分开导入 |
| PressLight / MaxPressure | "PressLight" "MaxPressure" "traffic signal" | Web of Science; ScienceDirect; IEEE Xplore | Yes | Related work / Baselines | 同时导入 pressure-based 传统基线与 PressLight |
| CoLight / graph attention signal control | "CoLight" "graph attention" "traffic signal control" | Web of Science; ACM DL; IEEE Xplore | Recommended | Related work / Algorithm screening | 用于说明图方法与本文筛选边界 |
| 驾驶行为异质性建模 | "driving behavior heterogeneity" "driving style recognition" | Web of Science; ScienceDirect; TRR | Yes | Introduction / Data interface | 需要真实支持 Calm/Neutral/Aggressive 或驾驶风格分类背景 |
| 驾驶行为对交通运行影响 | "driving style" "traffic flow" "queue discharge" "delay" "emissions" | Web of Science; ScienceDirect; TRR | Yes | Introduction / Discussion | 支撑行为信息进入控制系统的交通意义 |
| 行为信息与交通控制融合 | "driver behavior" "traffic control" "adaptive signal control" | Web of Science; Scopus; ScienceDirect | Recommended | Related work / Discussion | 若文献稀少，可作为研究空白陈述 |
| SUMO / microscopic simulation | "SUMO" "microscopic traffic simulation" | SUMO official docs; IEEE/Elsevier | Yes | Experimental setup | 优先使用可核验的软件论文或官方文档 |
| PPO 原始文献 | "Proximal Policy Optimization Algorithms" | arXiv; Semantic Scholar; CrossRef | Yes | Method | 必须核验作者、年份、版本 |
| TR-C emerging ITS literature | "emerging technologies" "intelligent transportation systems" "traffic management" | ScienceDirect; Transportation Research Part C | Recommended | Introduction / Discussion | 用于增强 TR-C scope fit |
"""
    write_text(REF_DIR / "endnote_literature_search_plan.md", plan)


def compared_methods_rows() -> list[list[str]]:
    return [
        ["PPO/IPPO", "Policy-gradient RL", "No", "No", "Signal phase only", "PPO base for behavior-state ablation"],
        ["PPO/IPPO+BS", "Policy-gradient RL", "Yes", "No", "Signal phase only", "Main candidate method"],
        ["DQN+BS", "Value-based RL", "Yes", "No", "Signal phase only", "Strong behavior-state baseline"],
        ["PressLight", "Pressure-based RL", "No", "No", "Signal phase only", "Pressure-based reference"],
        ["PressLight+BS", "Pressure-based RL", "Yes", "No", "Signal phase only", "Seed-sensitive behavior-state reference"],
    ]


def generate_tables() -> None:
    mean_std_rows = read_csv(RESULT_DIR / "final_summary_mean_std.csv")
    ppo_effect = read_csv(RESULT_DIR / "ppo_behavior_state_effect.csv")
    ppo_vs_dqn = read_csv(RESULT_DIR / "ppo_bs_vs_dqn_bs_final_comparison.csv")

    # Table 1
    t1_headers = ["Method", "Algorithm family", "Behavior state", "Behavior reward", "Action space", "Role"]
    t1_rows = compared_methods_rows()
    note1 = "All methods use fixed OD and route files. The action space contains only signal phase control."
    write_text(TABLES_DIR / "table_1_compared_methods_three_line.md", "# Table 1. Compared methods\n\n" + md_table(t1_headers, t1_rows, note1))
    write_text(TABLES_DIR / "table_1_compared_methods_three_line.tex", latex_table("Compared methods.", "tab:compared_methods", t1_headers, t1_rows, note1))

    # Table 2
    t2_headers = ["Method", "BS", "Travel time (↓)", "Queue (↓)", "Delay (↓)", "Throughput (↑)", "Rank"]
    t2_rows: list[list[str]] = []
    for row in mean_std_rows:
        t2_rows.append([
            method_short(row["Method"]),
            row.get("Behavior State", ""),
            mean_std(row, "average_travel_time", 3),
            mean_std(row, "average_queue_length", 3),
            mean_std(row, "average_delay", 4),
            mean_std(row, "throughput", 1),
            "",
        ])
    rank_rows = read_csv(RESULT_DIR / "final_main_metric_ranking.csv")
    ranks = {
        row.get("Method", ""): row.get(
            "Main Rank", row.get("overall_rank", row.get("rank", ""))
        )
        for row in rank_rows
    }
    for row in t2_rows:
        row[-1] = ranks.get(row[0], "")
    note2 = "Values are mean ± std over n=3 seeds. Reward, average waiting time, and number of stops are not included in the main results table."
    write_text(TABLES_DIR / "table_2_main_results_three_line.md", "# Table 2. Main traffic performance results\n\n" + md_table(t2_headers, t2_rows, note2))
    write_text(TABLES_DIR / "table_2_main_results_three_line.tex", latex_table("Main traffic performance results.", "tab:main_results", t2_headers, t2_rows, note2))

    # Table 3
    summary_effect = [r for r in ppo_effect if not r.get("seed")]
    t3_headers = ["Metric", "Win seeds", "Mean improvement (%)", "Std (%)", "Stable advantage", ">=0.5% rule"]
    t3_rows = []
    for row in summary_effect:
        metric = row.get("metric", "")
        t3_rows.append([
            metric_label(metric),
            f"{row.get('win_count', '')}/{row.get('n_seeds', '')}",
            fmt(safe_float(row.get("mean_improvement_percent", "")), 2),
            fmt(safe_float(row.get("std_improvement_percent", "")), 2),
            row.get("stable_advantage", ""),
            row.get("difference_large_enough_0p5pct_rule", ""),
        ])
    note3 = "Improvement is computed relative to PPO/IPPO. Lower-is-better metrics use (base-new)/|base|; throughput uses (new-base)/|base|."
    write_text(TABLES_DIR / "table_3_ppo_behavior_state_effect_three_line.md", "# Table 3. PPO/IPPO behavior-state effect\n\n" + md_table(t3_headers, t3_rows, note3))
    write_text(TABLES_DIR / "table_3_ppo_behavior_state_effect_three_line.tex", latex_table("Effect of behavior-state input on PPO/IPPO.", "tab:ppo_bs_effect", t3_headers, t3_rows, note3))

    # Table 4
    summary_cmp = [r for r in ppo_vs_dqn if not r.get("seed")]
    t4_headers = ["Metric", "PPO/IPPO+BS win seeds", "Mean gap/improvement (%)", "Std (%)", "Stable advantage", ">=0.5% rule"]
    t4_rows = []
    for row in summary_cmp:
        metric = row.get("metric", "")
        t4_rows.append([
            metric_label(metric),
            f"{row.get('win_count', '')}/{row.get('n_seeds', '')}",
            fmt(safe_float(row.get("mean_improvement_percent", "")), 2),
            fmt(safe_float(row.get("std_improvement_percent", "")), 2),
            row.get("stable_advantage", ""),
            row.get("difference_large_enough_0p5pct_rule", ""),
        ])
    note4 = "Positive values favor PPO/IPPO+BS relative to DQN+BS under the metric direction. This comparison is close and should not be overstated."
    write_text(TABLES_DIR / "table_4_ppo_bs_vs_dqn_bs_three_line.md", "# Table 4. PPO/IPPO+BS versus DQN+BS\n\n" + md_table(t4_headers, t4_rows, note4))
    write_text(TABLES_DIR / "table_4_ppo_bs_vs_dqn_bs_three_line.tex", latex_table("PPO/IPPO+BS versus DQN+BS.", "tab:ppo_vs_dqn_bs", t4_headers, t4_rows, note4))


def generate_word_table_instructions() -> None:
    text = """
# Word 三线表转换说明

1. 在 Word 中插入表格后，先选中整个表格，打开“表格设计”或“边框和底纹”。
2. 删除所有竖线和内部横线，只保留三类横线：表头上方线、表头下方线和表格底线。
3. 表头上方线可略粗，表头下方线和底线保持清晰一致；不要使用彩色边框或网格背景。
4. 表题放在表格上方，格式建议为“Table 1. Compared methods.”。
5. 图题放在图下方，表题和图题不要混用位置。
6. 表注放在表格下方，用较小字号说明 n=3 seeds、指标方向、mean ± std 和未纳入指标。
7. Elsevier 投稿时建议保持表格为可编辑文本表格；若必须转为图片，应保证 300 dpi 以上并避免压缩。
8. 主结果表不纳入 reward、average waiting time 或 number of stops；当前日志未提供后二者的一致可解析统计值。
"""
    write_text(TABLES_DIR / "word_three_line_table_instructions.md", text)


def generate_cn_trc_manuscript() -> None:
    text = """
# 驾驶行为异质性状态增强的城市路网强化学习信号控制方法：面向 Transportation Research Part C 的中文初稿

## 摘要

城市交通信号控制正在从依赖固定配时和局部交通流检测的传统范式，转向融合多源数据、仿真平台和强化学习决策的新兴智能交通技术体系。[CITATION_NEEDED: transportation research part c emerging technology] 然而，现有强化学习信号控制研究多以排队、延误、压力或车道车辆数作为状态输入，对驾驶行为异质性如何进入交通控制闭环关注不足。本文提出一种驾驶行为异质性状态增强的强化学习信号控制框架，将外部驾驶风格识别结果聚合为 Calm、Neutral 和 Aggressive 三类比例及行为熵，并通过交叉口-网格映射形成随时间变化的行为状态。为避免将驾驶风格误解释为路径选择概率，本文采用仅信号控制设定：车辆 OD、route 文件和路径选择在训练前确定，训练过程中保持固定，智能体动作空间仅包含信号相位控制。基于长沙 4×4 城市路网，本文对 PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS 进行统一 benchmark。结果显示，PPO/IPPO+BS 在最终候选方法中综合主指标排名第 1；相对 PPO/IPPO base，PPO/IPPO+BS 在 3 个随机种子下均降低 average travel time、average queue length 和 average delay，平均改善率分别为 1.01%、10.02% 和 1.96%，throughput 在 2/3 个种子下提高。DQN+BS 与 PPO/IPPO+BS 表现接近，说明行为状态增强并不依赖单一强化学习框架。研究结果支持将驾驶行为异质性作为城市路网信号控制的状态增强信息，但相关结论仍受单一路网、3 个随机种子和行为数据覆盖率限制，需在更多城市路网和更高覆盖率数据下进一步验证。

**关键词：** 驾驶行为异质性；交通信号控制；强化学习；PPO/IPPO；行为状态增强；城市路网；智能交通系统

## 1 引言

城市交叉口信号控制直接影响路网运行效率、排队传播、延误累积和通行能力。随着网联车辆、轨迹数据、驾驶行为识别和微观交通仿真技术的发展，交通控制系统可以获得比传统流量检测更丰富的状态信息。[CITATION_NEEDED: traffic signal control reinforcement learning review] 对 Transportation Research Part C 所关注的新兴交通技术而言，一个关键问题是：这些行为和感知数据能否以可解释、可复现的方式进入交通控制决策，而不仅仅停留在离线行为分析层面。

现有强化学习信号控制通常将交叉口控制建模为序贯决策问题，状态多由车道车辆数、队列长度、等待时间、相位和压力等交通运行变量构成。[CITATION_NEEDED: traffic signal control reinforcement learning review] 这类状态能够反映当前交通拥堵程度，但难以刻画同一流量水平下由驾驶风格差异引起的排队消散、速度波动和延误变化。驾驶行为异质性研究表明，不同驾驶风格可能影响跟驰、加减速、停车和轨迹稳定性。[CITATION_NEEDED: traffic signal control behavior heterogeneity] 因此，将驾驶行为结构作为信号控制状态的一部分，有可能提高控制器对路网运行状态的辨识能力。

本文研究的问题不是交通诱导或车辆路径重分配。与 route guidance、reroute、dynamic assignment 或 OD redistribution 不同，本文将车辆 OD、route 文件和路径选择固定在训练前，训练过程中所有智能体只能选择交叉口信号相位。这样的设定能够隔离“行为状态增强”对信号控制的影响，避免将驾驶风格比例错误解释为路径选择概率，也保证不同算法在相同交通需求下进行比较。

本文的主要贡献包括：

1. 提出驾驶行为异质性状态增强的城市路网信号控制框架，将外部驾驶风格识别结果转化为交叉口-时间行为状态，并与传统交通状态拼接。
2. 构建仅信号控制的实验流程，旁路 route guidance、reroute 和 dynamic assignment，使所有候选方法使用相同 OD 与 route 输入。
3. 在长沙 4×4 路网中对 PPO/IPPO、DQN 和 PressLight 类方法进行 benchmark，分析行为状态增强在不同算法族中的适配性。
4. 给出谨慎的实验结论：PPO/IPPO+BS 综合主指标排名第 1，DQN+BS 是接近的强基线；行为状态对 PPO/IPPO 具有稳定增益，但结论仍需更多路网和更高行为覆盖率验证。

## 2 文献综述

交通信号控制方法包括固定配时、感应控制、压力控制和强化学习控制等类型。固定配时方法结构简单，但对需求波动适应有限；压力控制通过上下游压力差选择相位，是城市信号控制中的重要基线。[CITATION_NEEDED: PressLight paper] 强化学习方法进一步将信号控制建模为从状态到相位动作的策略学习问题，常见方法包括 DQN、PPO/IPPO、MAPPO、PressLight 和 graph-based 方法。[CITATION_NEEDED: traffic signal control reinforcement learning review]

驾驶行为异质性建模通常关注驾驶风格识别、风险偏好、加减速模式和轨迹特征。[CITATION_NEEDED: traffic signal control behavior heterogeneity] 这些行为差异可能影响交通流稳定性、排队消散和延误形成。与将行为信息用于路径诱导不同，本文仅将行为结构作为交叉口控制状态，从而保持信号控制任务边界清晰。

现有研究在行为信息与交通控制融合方面仍存在两个不足。第一，行为数据与交叉口控制状态之间的时空对齐机制尚不充分；第二，行为状态输入是否能在不同强化学习算法中带来一致收益仍缺少系统 benchmark。本文围绕这两个问题展开。

## 3 方法

### 3.1 仅信号控制问题定义

考虑由多个信号控制交叉口构成的城市路网。车辆 OD、route 文件和路径选择在训练前确定，训练过程中保持不变。对交叉口 $i$，智能体在决策时刻 $t$ 根据状态选择信号相位动作 $a_i^t$。本文动作空间仅包含信号相位控制，不包含车辆重路由、路径诱导、动态交通分配或 OD 重分配。

### 3.2 驾驶行为状态构建

外部驾驶行为识别模块将车辆出行划分为 Calm、Neutral 和 Aggressive 三类。对给定网格和时间片，三类比例记为 $p_{calm}$、$p_{neutral}$ 和 $p_{aggressive}$。行为状态向量定义为：

$$
b_i^t=[p_{calm},p_{neutral},p_{aggressive},H_i^t],
$$

其中行为熵为：

$$
H_i^t=-\\sum_k p_k\\log(p_k+\\epsilon).
$$

若某一交叉口或时间片缺少行为数据，系统使用默认均匀分布兜底，避免训练因行为数据缺失而中断。

### 3.3 行为状态增强的控制状态

设传统交通状态为 $x_i^t$，行为状态增强后的输入为：

$$
s_i^t=[x_i^t,b_i^t].
$$

当 behavior_state 关闭时，状态退化为原始交通状态 $x_i^t$，用于消融比较。本文不改变奖励定义和动作空间。

### 3.4 PPO/IPPO 与行为状态增强

PPO/IPPO 将各交叉口视为独立策略学习主体，策略网络输出离散相位动作分布，价值网络估计状态价值。[CITATION_NEEDED: PPO original paper] PPO 的 clipped objective 可写为：

$$
L^{CLIP}(\\theta)=\\mathbb{E}\\left[\\min\\left(r_t(\\theta)A_t,\\operatorname{clip}(r_t(\\theta),1-\\epsilon,1+\\epsilon)A_t\\right)\\right].
$$

PPO/IPPO+BS 与 PPO/IPPO 的主要区别在于状态输入中加入行为状态 $b_i^t$。二者使用相同路网、相同 route、相同动作空间和相同评价指标，因此可以用于评估行为状态输入的增益。

## 4 实验设计

实验采用长沙 4×4 城市路网，包含 16 个信号控制交叉口。正式候选算法训练采用 WSL GPU 与 libsumo 接口，训练预算为 200 episodes，每个 episode 包含 3600 个仿真步，测试步长为 3600。随机种子为 42、43 和 44。行为数据使用 formal main subset，仿真起始时间为 2023-09-08 18:30:00。

对比方法包括 PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS，见三线表 1。评价指标包括 average travel time、average queue length、average delay 和 throughput。前三者越低越好，throughput 越高越好。Reward 仅用于训练过程参考，不作为跨算法交通绩效排序依据。当前最终日志未提供可一致解析的 average waiting time 和 number of stops，因此二者不纳入主结果统计。

## 5 实验结果

三线表 2 给出了最终候选方法在 3 个随机种子下的主交通指标均值和标准差。PPO/IPPO+BS 在综合主指标排名中位列第 1；DQN+BS 排名第 2，且与 PPO/IPPO+BS 的差距较小；PressLight 作为压力型基线表现稳定；PressLight+BS 受 seed44 异常影响，均值和标准差均显示更高波动。该 seed 已保留在正式统计中，以反映方法稳定性风险。

三线表 3 比较了 PPO/IPPO+BS 与 PPO/IPPO base。PPO/IPPO+BS 在 3/3 seeds 下改善 average travel time、average queue length 和 average delay，平均改善率分别为 1.01%、10.02% 和 1.96%。Throughput 在 2/3 seeds 下改善，平均改善率为 0.46%。这些结果说明，在当前路网与行为数据覆盖条件下，行为状态输入对 PPO/IPPO 具有稳定正向作用。

三线表 4 比较了 PPO/IPPO+BS 与 DQN+BS。PPO/IPPO+BS 在 throughput 上 3/3 seeds 优于 DQN+BS，在 queue 上 2/3 seeds 更优；但在 delay 上 DQN+BS 平均值更低，travel time 的平均差距也很小。因此，本文不将 PPO/IPPO+BS 表述为对所有指标均占优，而将其定位为综合主指标排序最好的候选方法，同时承认 DQN+BS 是非常接近的强基线。

图 1（后续绘制）将展示驾驶行为数据进入信号控制系统的流程。图 2（后续绘制）将展示主要算法在四个交通指标上的均值与种子稳定性。

## 6 讨论

实验结果支持一个更适合 TR-C 的解释：行为状态增强为城市信号控制提供了新的状态感知通道，并可与不同强化学习算法结合。PPO/IPPO+BS 的稳定增益表明，行为异质性信息能够在策略梯度框架中提供有用补充；DQN+BS 的接近表现则说明该信息并不依赖单一算法实现。

同时，本文存在限制。第一，正式主实验仅覆盖长沙 4×4 路网，尚不能直接外推到所有城市路网。第二，formal main subset 的行为覆盖率有限，缺失交叉口-时间组合由默认行为分布兜底，这可能削弱行为状态优势。第三，本文未将行为奖励作为最终主线，因为前期诊断显示行为奖励稳定性不足。第四，PressLight+BS 的 seed44 异常提示行为状态与压力型方法的耦合仍需进一步分析。

## 7 结论

本文提出并验证了驾驶行为异质性状态增强的城市路网强化学习信号控制框架。该框架在固定 OD 和固定 route 的仅信号控制设定下，将外部驾驶风格识别结果转化为交叉口-时间行为状态，并与交通状态共同输入信号控制智能体。Changsha 4×4 案例表明，PPO/IPPO+BS 在最终候选方法中综合主指标排名第 1，相对 PPO/IPPO base 在 travel time、queue 和 delay 上表现出 3/3 seeds 的一致改善；DQN+BS 作为强基线表现接近。总体而言，本文结果支持将驾驶行为异质性作为交通信号控制状态增强信息，但仍需要更多路网、更高行为覆盖率和更系统的 transferability 分析来进一步验证。
"""
    write_text(MANUSCRIPT_DIR / "full_manuscript_draft_cn_trc_oriented.md", text)


def generate_english_sections() -> None:
    abstract = """
# TR-C-Oriented English Abstract

Urban traffic signal control is increasingly supported by emerging data sources and reinforcement-learning-based decision models. However, most existing controllers mainly use traffic-flow states such as queues, phase information, pressure, or vehicle counts, while the role of driving behavior heterogeneity in the signal-control loop remains underexplored [CITATION_NEEDED: traffic signal control reinforcement learning review]. This study develops a behavior-state-aware reinforcement learning framework for urban traffic signal control. External driving-style recognition results are aggregated into Calm, Neutral, and Aggressive shares, together with behavior entropy, and are mapped to intersection-level behavior states over time. To isolate signal-control effects from route-choice mechanisms, OD demand and route files are fixed before training, and the agents can only select signal phases. Using a Changsha 4×4 urban network, we benchmark PPO/IPPO, PPO/IPPO with behavior states, DQN with behavior states, PressLight, and PressLight with behavior states. The results show that PPO/IPPO+BS ranks first across the main traffic performance indicators among the final candidate methods. Compared with PPO/IPPO without behavior states, PPO/IPPO+BS improves average travel time, queue length, and delay under all three random seeds, with mean improvements of 1.01%, 10.02%, and 1.96%, respectively; throughput improves in two of the three seeds. DQN+BS remains a close strong baseline, indicating that behavior-state augmentation is not tied to a single reinforcement-learning framework. These findings suggest that driving behavior heterogeneity can provide useful state information for intelligent traffic signal control, while further validation is needed on more networks and datasets with higher behavior coverage.

**Keywords:** driving behavior heterogeneity; traffic signal control; reinforcement learning; PPO/IPPO; behavior-state augmentation; urban traffic network
"""
    write_text(MANUSCRIPT_DIR / "abstract_en_trc_oriented.md", abstract)

    intro = """
# TR-C-Oriented English Introduction Draft

Urban signalized intersections are critical control points in road networks. Their operation affects travel time, queue propagation, delay, and network throughput. With the development of connected sensing, trajectory data, driving-style recognition, and microscopic traffic simulation, traffic control systems can access richer information than conventional flow and occupancy measurements [CITATION_NEEDED: transportation research part c emerging technology]. A key question for intelligent transportation systems is how such emerging behavioral information can be incorporated into operational control, rather than being used only for offline traffic analysis.

Reinforcement learning has been widely studied for adaptive traffic signal control [CITATION_NEEDED: traffic signal control reinforcement learning review]. Most reinforcement-learning-based controllers define states using traffic variables such as lane vehicle counts, queue lengths, delays, phases, and pressure. These variables describe congestion and supply-demand imbalance, but they do not explicitly represent the composition of driving behavior around intersections. Driving behavior heterogeneity may influence car-following, acceleration and deceleration patterns, queue discharge, and delay formation [CITATION_NEEDED: traffic signal control behavior heterogeneity]. Therefore, behavior information may provide a complementary state signal for signal-control decisions.

This paper studies behavior-state augmentation under a signal-control-only setting. We do not address route guidance, vehicle rerouting, dynamic traffic assignment, or OD redistribution. OD demand and route files are determined before training and remain fixed throughout the experiments. The action space contains only signal phase control. This design separates the role of behavior-state information from route-choice mechanisms and avoids interpreting driving-style shares as route-choice probabilities.

We propose a behavior-state-aware reinforcement learning framework for urban traffic signal control. External driving-style recognition results are aggregated into Calm, Neutral, and Aggressive shares and behavior entropy. These features are aligned with signalized intersections through a grid mapping and appended to the traffic state when behavior-state augmentation is enabled. The framework can be switched off for ablation without changing the action space or reward definition.

The contributions of this paper are threefold. First, it develops a data interface that converts driving behavior heterogeneity into time-varying intersection-level signal-control states. Second, it evaluates behavior-state augmentation in a signal-control-only environment with fixed OD and route inputs. Third, it benchmarks PPO/IPPO, DQN, and PressLight variants on a Changsha 4×4 network to examine algorithm suitability and robustness. The results indicate that PPO/IPPO+BS ranks first among the final candidate methods on the main traffic indicators, while DQN+BS remains a close strong baseline. The findings support behavior-state augmentation as a promising information channel for urban signal control, subject to limitations in network scope and behavior-data coverage.
"""
    write_text(MANUSCRIPT_DIR / "introduction_en_draft_trc_oriented.md", intro)


def generate_submission_todo() -> None:
    text = """
# TR-C Submission Preparation Todo

## Required before submission

- [ ] Build an EndNote library with verified references only.
- [ ] Replace every `[CITATION_NEEDED: ...]` placeholder after reference verification.
- [ ] Prepare the full English manuscript.
- [ ] Prepare 3-5 Highlights under Elsevier length limits.
- [ ] Design and export the graphical abstract.
- [ ] Draft a Data Availability statement, including whether raw trajectory data can be shared.
- [ ] Draft a Code Availability statement for scripts/configs and any restrictions.
- [ ] Prepare Declaration of Competing Interest.
- [ ] Prepare CRediT authorship contribution statement.
- [ ] Prepare Cover Letter with TR-C scope fit.
- [ ] Prepare supplementary material for configs, additional seeds, behavior coverage, and convergence checks.
- [ ] Check figure resolution: 300 dpi minimum for raster images; vector PDF preferred for plots.
- [ ] Convert all result tables to Word-compatible three-line tables.
- [ ] Confirm that PressLight+BS seed44 is retained and explained, not removed.
- [ ] Confirm reward is not used as the main cross-algorithm ranking metric.
- [ ] Confirm average waiting time and number of stops are not reported as improved unless parsable data are added.
"""
    write_text(NOTES_DIR / "trc_submission_todo.md", text)


def check_prohibited_wording() -> None:
    manuscript_paths = [
        MANUSCRIPT_DIR / "trc_title_highlights_graphical_abstract.md",
        MANUSCRIPT_DIR / "full_manuscript_draft_cn_trc_oriented.md",
        MANUSCRIPT_DIR / "abstract_en_trc_oriented.md",
        MANUSCRIPT_DIR / "introduction_en_draft_trc_oriented.md",
    ]
    patterns = [
        "显著优于所有方法",
        "全面碾压",
        "绝对最优",
        "删除 seed44",
        "reward 作为主排名",
        "waiting_time 已改善",
        "stops 已改善",
        "所有算法均稳定有效",
        "泛化到所有路网",
        r"[A-Z][a-z]+ et al\.,? \d{4}",
        r"[\u4e00-\u9fff]{2,}等，?\d{4}",
    ]
    findings: list[str] = []
    for path in manuscript_paths:
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        lines = text.splitlines()
        for idx, line in enumerate(lines, start=1):
            for pattern in patterns:
                if re.search(pattern, line):
                    findings.append(f"- `{path.relative_to(ROOT)}` line {idx}: `{pattern}` -> {line.strip()}")
    if findings:
        body = "# Prohibited Wording Check\n\n发现需要人工复核的表述：\n\n" + "\n".join(findings)
    else:
        body = "# Prohibited Wording Check\n\n未在本阶段新生成的 manuscript 文件中发现禁止表述或疑似伪造作者-年份引用。"
    write_text(LOG_DIR / "prohibited_wording_check.md", body)


def verify_inputs() -> None:
    required = [
        MANUSCRIPT_DIR / "full_manuscript_draft_cn.md",
        MANUSCRIPT_DIR / "paper_outline_cn.md",
        MANUSCRIPT_DIR / "abstract_keywords_cn_en.md",
        NOTES_DIR / "method_formula_draft.md",
        NOTES_DIR / "table_figure_placement_plan.md",
        NOTES_DIR / "paper_risk_checklist.md",
        NOTES_DIR / "manual_revision_todo.md",
        RESULT_DIR / "final_summary_by_seed.csv",
        RESULT_DIR / "final_summary_mean_std.csv",
        RESULT_DIR / "final_main_metric_ranking.csv",
        RESULT_DIR / "ppo_behavior_state_effect.csv",
        RESULT_DIR / "ppo_bs_vs_dqn_bs_final_comparison.csv",
        RESULT_DIR / "table_main_results.csv",
        RESULT_DIR / "table_main_results.xlsx",
        RESULT_DIR / "paper_result_wording_recommendation.md",
        RESULT_DIR / "final_method_selection_report.md",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))


def main() -> None:
    verify_inputs()
    for directory in [MANUSCRIPT_DIR, NOTES_DIR, TABLES_DIR, REF_DIR, LOG_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    generate_scope_alignment()
    generate_titles_highlights()
    generate_endnote_files()
    generate_tables()
    generate_word_table_instructions()
    generate_cn_trc_manuscript()
    generate_english_sections()
    generate_submission_todo()
    check_prohibited_wording()
    print("TRC_MANUSCRIPT_MATERIALS_GENERATED")


if __name__ == "__main__":
    main()
