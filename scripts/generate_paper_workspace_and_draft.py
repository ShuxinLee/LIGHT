from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROJECT_CONTEXT = ROOT.parent / "behavior_heterogeneity_signal_control_codex_project"
FINAL_DIR = ROOT / "outputs" / "behavior_signal_summary" / "final_paper_results"
WORK_DIR = ROOT / "paper_behavior_state_signal_control"
SUMMARY_INVENTORY = FINAL_DIR / "codex_skills_and_plugins_inventory.md"
INPUT_CHECKLIST = FINAL_DIR / "paper_input_file_checklist.md"

METHOD_ORDER = ["PPO/IPPO", "PPO/IPPO+BS", "DQN+BS", "PressLight", "PressLight+BS"]
MAIN_METRICS = ["average_travel_time", "average_queue_length", "average_delay", "throughput"]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def fmt(value: float, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "NA"


def parse_skill_md(path: Path) -> Dict[str, str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    name = path.parent.name
    description = ""
    for line in text.splitlines()[:40]:
        if line.startswith("name:"):
            name = line.split(":", 1)[1].strip()
        if line.startswith("description:"):
            description = line.split(":", 1)[1].strip()
    return {"name": name, "description": description, "path": str(path)}


def yes_no(value: bool) -> str:
    return "是" if value else "否"


def infer_skill_use(name: str, desc: str) -> Dict[str, str]:
    lower = f"{name} {desc}".lower()
    paper = any(k in lower for k in ["paper", "writing", "polishing", "manuscript", "research", "transport"])
    figure = any(k in lower for k in ["figure", "plot", "chart", "presentation", "ppt", "academic-plotting"])
    word_latex = any(k in lower for k in ["docx", "word", "latex", "documents", "paper", "presentation"])
    citation = any(k in lower for k in ["citation", "reference", "nature-citation", "bibtex"])
    recommended = name in {
        "ml-paper-writing",
        "awesome-ai-research-writing",
        "transport-paper-review",
        "academic-plotting",
        "nature-polishing",
        "spreadsheets:Spreadsheets",
        "documents:documents",
        "pdf",
    }
    avoid = name in {"imagegen", "plugin-creator", "skill-creator", "skill-installer"}
    reason = "适合论文写作/图表整理/结果表生成" if recommended else "与本阶段相关性一般"
    if avoid:
        reason = "本阶段不需要创建插件、安装技能或生成位图插画"
    return {
        "paper_writing": yes_no(paper),
        "figure_layout": yes_no(figure),
        "word_latex_output": yes_no(word_latex),
        "citation_management": yes_no(citation),
        "recommended": yes_no(recommended and not avoid),
        "not_recommended_reason": "" if recommended and not avoid else reason,
    }


def generate_inventory() -> None:
    lines: List[str] = ["# Codex skills / plugins / writing tools inventory", ""]
    check_paths = [
        ROOT / ".codex",
        ROOT / ".codex" / "skills",
        ROOT / "skills",
        ROOT / ".cursor" / "rules",
        ROOT / "AGENTS.md",
        ROOT / "README.md",
        ROOT / "docs",
        ROOT / "paper",
        ROOT / "manuscript",
        ROOT / "latex",
        ROOT / "templates",
        ROOT / "scripts",
        ROOT / "requirements.txt",
        ROOT / "pyproject.toml",
        ROOT / "package.json",
        PROJECT_CONTEXT / "AGENTS.md",
        PROJECT_CONTEXT / "paper",
        PROJECT_CONTEXT / "templates",
        PROJECT_CONTEXT / "docs",
    ]
    lines.extend(["## Project files checked", "", "| Item | Exists | Path |", "|---|---:|---|"])
    for p in check_paths:
        lines.append(f"| {p.name} | {yes_no(p.exists())} | `{p}` |")

    skill_roots = [
        Path("/mnt/c/Users/dell/.codex/skills"),
        Path("C:/Users/dell/.codex/skills"),
    ]
    plugin_roots = [
        Path("/mnt/c/Users/dell/.codex/plugins/cache"),
        Path("C:/Users/dell/.codex/plugins/cache"),
    ]
    skill_files: List[Path] = []
    for root in skill_roots:
        if root.exists():
            skill_files.extend(sorted(root.rglob("SKILL.md")))
            break
    plugin_skill_files: List[Path] = []
    for root in plugin_roots:
        if root.exists():
            plugin_skill_files.extend(sorted(root.rglob("SKILL.md")))
            break
    rows = []
    for path in skill_files + plugin_skill_files:
        info = parse_skill_md(path)
        use = infer_skill_use(info["name"], info["description"])
        rows.append({**info, **use})
    lines.extend(
        [
            "",
            "## Skills and plugin skills found",
            "",
            "| Skill | Purpose | Path | Paper writing | Figure layout | Word/LaTeX output | Citation management | Recommended | Not recommended reason |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['description']} | `{row['path']}` | {row['paper_writing']} | {row['figure_layout']} | {row['word_latex_output']} | {row['citation_management']} | {row['recommended']} | {row['not_recommended_reason']} |"
        )
    lines.extend(
        [
            "",
            "## Tooling assessment",
            "",
            "- Markdown generation: available through Python/scripted file generation and local Markdown files.",
            "- LaTeX generation: no dedicated project LaTeX template found in LibSignal-master; can be added later after target journal is chosen.",
            "- Word/docx generation: Codex Documents plugin and bundled runtime are available, but this stage generates Markdown only.",
            "- Table-to-LaTeX: not found as a dedicated project script; can be generated later from CSV/XLSX.",
            "- Figure collation: final matplotlib figures already exist under `final_paper_results/figures/`.",
            "- RIS/BibTeX management: no verified bibliography file found for this paper; references are marked as manual TODO rather than fabricated.",
            "- Recommended for this paper: ml-paper-writing, transport-paper-review, academic-plotting, nature-polishing, spreadsheets/documents plugins if later exporting.",
            "- Not recommended now: image generation, plugin/skill creation, citation generation without verification.",
        ]
    )
    SUMMARY_INVENTORY.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_input_checklist() -> None:
    final_files = {
        "final_summary_by_seed.csv": "结果章节：seed-level 主结果、稳健性检查",
        "final_summary_mean_std.csv": "结果章节：五组方法均值与标准差",
        "final_main_metric_ranking.csv": "结果章节：主指标综合排名",
        "ppo_behavior_state_effect.csv": "结果章节：PPO/IPPO 行为状态增益",
        "ppo_bs_vs_dqn_bs_final_comparison.csv": "结果章节：PPO/IPPO+BS 与 DQN+BS 稳健性比较",
        "table_main_results.csv": "论文主表",
        "table_main_results.xlsx": "论文主表 Excel",
        "final_paper_results_overview.xlsx": "总表与附录",
        "paper_result_wording_recommendation.md": "论文表述边界",
        "final_method_selection_report.md": "方法选择策略",
        "figures": "论文图 3-6",
    }
    prior_dirs = {
        "algorithm_screening_50ep": ROOT / "outputs" / "behavior_signal_summary" / "algorithm_screening_50ep",
        "top_algorithm_200ep": ROOT / "outputs" / "behavior_signal_summary" / "top_algorithm_200ep",
        "ppo_base_200ep": ROOT / "outputs" / "behavior_signal_summary" / "ppo_base_200ep",
        "algorithm_screening": ROOT / "outputs" / "behavior_signal_summary" / "algorithm_screening",
    }
    lines = ["# Paper input file checklist", "", "## Final paper result files", "", "| File | Exists | Paper usage | Main/appendix |", "|---|---:|---|---|"]
    for name, usage in final_files.items():
        p = FINAL_DIR / name
        main = "主结果" if name in {"final_summary_by_seed.csv", "final_summary_mean_std.csv", "final_main_metric_ranking.csv", "table_main_results.csv", "figures"} else "诊断/附录"
        lines.append(f"| `{name}` | {yes_no(p.exists())} | {usage} | {main} |")
    lines.extend(["", "## Prior-stage reports", "", "| Directory | Exists | Usage |", "|---|---:|---|"])
    for name, p in prior_dirs.items():
        usage = "筛选实验/诊断依据" if name != "top_algorithm_200ep" else "最终候选算法主来源"
        lines.append(f"| `{name}` | {yes_no(p.exists())} | {usage} |")
    lines.extend(
        [
            "",
            "## Metrics that must not be fabricated",
            "",
            "- `average_waiting_time`: 当前最终日志未纳入主结果统计，写作中应标记为未纳入主结果统计。",
            "- `number_of_stops`: 当前最终日志未纳入主结果统计，写作中应标记为未纳入主结果统计。",
            "- `average_reward`: 仅作为训练过程参考，不作为跨算法主排名指标。",
        ]
    )
    INPUT_CHECKLIST.write_text("\n".join(lines) + "\n", encoding="utf-8")


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def setup_workspace() -> None:
    for sub in ["manuscript", "tables", "figures", "references", "notes", "drafts", "logs", "build"]:
        (WORK_DIR / sub).mkdir(parents=True, exist_ok=True)
    for name in [
        "table_main_results.csv",
        "table_main_results.xlsx",
        "final_summary_mean_std.csv",
        "final_summary_by_seed.csv",
        "final_paper_results_overview.xlsx",
    ]:
        copy_if_exists(FINAL_DIR / name, WORK_DIR / "tables" / name)
    for name in [
        "paper_result_wording_recommendation.md",
        "final_method_selection_report.md",
        "presslight_bs_seed44_final_note.md",
    ]:
        copy_if_exists(FINAL_DIR / name, WORK_DIR / "notes" / name)
    copy_if_exists(FINAL_DIR / "figures", WORK_DIR / "figures" / "final_paper_results")
    data_map = f"""# Data source map

## Tables
- `tables/table_main_results.csv` and `tables/table_main_results.xlsx`: copied from `{FINAL_DIR / 'table_main_results.csv'}` and `{FINAL_DIR / 'table_main_results.xlsx'}`; used as Table 2 final main results.
- `tables/final_summary_mean_std.csv`: copied from `{FINAL_DIR / 'final_summary_mean_std.csv'}`; used for numerical statements in Results.
- `tables/final_summary_by_seed.csv`: copied from `{FINAL_DIR / 'final_summary_by_seed.csv'}`; used for seed-level robustness checks.
- `tables/final_paper_results_overview.xlsx`: copied from `{FINAL_DIR / 'final_paper_results_overview.xlsx'}`; used as the consolidated workbook.

## Figures
- `figures/final_paper_results/fig_final_main_metrics_bar.*`: final main metrics comparison.
- `figures/final_paper_results/fig_ppo_behavior_state_gain.*`: PPO/IPPO behavior-state gain.
- `figures/final_paper_results/fig_ppo_bs_vs_dqn_bs.*`: seed-level comparison between PPO/IPPO+BS and DQN+BS.
- `figures/final_paper_results/fig_final_algorithm_ranking.*`: main-metric ranking.
- `figures/final_paper_results/fig_presslight_bs_seed_sensitivity.*`: PressLight+BS seed sensitivity.

## Diagnostic conclusions
- Wording and method selection are copied from `{FINAL_DIR / 'paper_result_wording_recommendation.md'}` and `{FINAL_DIR / 'final_method_selection_report.md'}`.

## Do not overstate
- Do not state statistical significance from n=3 seeds.
- Do not use reward as cross-algorithm ranking evidence.
- Do not invent unavailable waiting-time or stop-count metrics.
- Do not remove PressLight+BS seed44 from formal reporting.
"""
    (WORK_DIR / "notes" / "data_source_map.md").write_text(data_map, encoding="utf-8")


def get_result_values() -> Dict[str, object]:
    mean_std = read_csv(FINAL_DIR / "final_summary_mean_std.csv")
    ranking = read_csv(FINAL_DIR / "final_main_metric_ranking.csv")
    ppo_effect = read_csv(FINAL_DIR / "ppo_behavior_state_effect.csv")
    ppo_dqn = read_csv(FINAL_DIR / "ppo_bs_vs_dqn_bs_final_comparison.csv")
    table = read_csv(FINAL_DIR / "table_main_results.csv")
    return {"mean_std": mean_std, "ranking": ranking, "ppo_effect": ppo_effect, "ppo_dqn": ppo_dqn, "table": table}


def manuscript_numbers(vals: Dict[str, object]) -> Dict[str, str]:
    mean_std: pd.DataFrame = vals["mean_std"]
    ranking: pd.DataFrame = vals["ranking"]
    out: Dict[str, str] = {}
    for method in METHOD_ORDER:
        row = mean_std[mean_std["Method"] == method].iloc[0]
        key = method.replace("/", "_").replace("+", "plus")
        out[f"{key}_tt"] = fmt(row["average_travel_time_mean"])
        out[f"{key}_q"] = fmt(row["average_queue_length_mean"])
        out[f"{key}_delay"] = fmt(row["average_delay_mean"])
        out[f"{key}_th"] = fmt(row["throughput_mean"], 2)
    out["best"] = ranking.sort_values("Main Rank").iloc[0]["Method"]
    return out


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "主表待生成。"
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        rows.append("| " + " | ".join(str(row[c]) for c in df.columns) + " |")
    return "\n".join(rows)


def generate_outline_and_draft() -> None:
    vals = get_result_values()
    nums = manuscript_numbers(vals)
    outline = """# 论文大纲

题目建议：驾驶行为异质性状态增强的城市路网强化学习信号控制方法

英文题目建议：Behavior-State-Aware Reinforcement Learning for Urban Traffic Signal Control under Driving Behavior Heterogeneity

## 摘要
说明研究背景、行为状态构建、信号控制方法、长沙路网实验、谨慎结论。

## 关键词
驾驶行为异质性；交通信号控制；强化学习；PPO/IPPO；行为状态增强；城市路网

## 1 引言
1.1 研究背景  
1.2 现有研究不足  
1.3 本文研究内容与贡献  
1.4 论文结构

## 2 文献综述
2.1 城市交通信号控制方法  
2.2 深度强化学习信号控制  
2.3 驾驶行为异质性建模  
2.4 行为信息与交通控制融合研究  
2.5 小结

## 3 方法
3.1 问题描述与研究框架  
3.2 驾驶行为状态构建  
3.3 行为状态增强的信号控制状态空间  
3.4 PPO/IPPO 信号控制模型  
3.5 行为状态增强 PPO/IPPO  
3.6 对比方法  
3.7 训练与评估流程

## 4 实验设计
4.1 研究区域与仿真环境  
4.2 行为数据与交叉口映射  
4.3 实验设置  
4.4 对比算法  
4.5 评价指标

## 5 实验结果与分析
5.1 算法筛选结果  
5.2 最终候选算法对比  
5.3 行为状态对 PPO/IPPO 的影响  
5.4 PPO/IPPO+BS 与 DQN+BS 的稳健性比较  
5.5 PressLight+BS 的 seed 敏感性分析  
5.6 结果讨论

## 6 结论
6.1 主要结论  
6.2 理论与方法贡献  
6.3 局限性  
6.4 未来研究方向

## 参考文献
待人工补充与核验。

## 附录
实验配置、补充表格和代码可复现说明。
"""
    (WORK_DIR / "manuscript" / "paper_outline_cn.md").write_text(outline, encoding="utf-8")

    abstract_cn = f"""随着城市路网交通需求持续增长，交叉口信号控制需要同时面对交通流时空波动和驾驶行为差异带来的运行不确定性。为在不改变车辆路径选择和需求输入的前提下利用驾驶行为异质性信息，本文构建了驾驶行为状态增强的强化学习信号控制框架。首先，将外部驾驶行为识别结果归并为 Calm、Neutral 和 Aggressive 三类比例，并计算行为熵，形成交叉口—时间粒度的行为状态向量；其次，在固定 OD 与 route 文件的仅信号控制设定下，将行为状态作为可选状态输入接入信号控制智能体；最后，以长沙 4×4 路网为案例，对 PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS 等方法进行比较。实验结果表明，PPO/IPPO+BS 在最终候选方法中取得最优综合主指标表现。与未引入行为状态的 PPO/IPPO 相比，PPO/IPPO+BS 在三个随机种子下均降低了平均行程时间、平均排队长度和平均延误，平均改善率分别为 1.01%、10.02% 和 1.96%。同时，PPO/IPPO+BS 与 DQN+BS 的差距较小，说明行为状态增强并不依赖单一强化学习框架。本文结果支持在信号控制中引入驾驶行为异质性状态信息，但由于实验仅包含三个随机种子和单一路网，相关结论仍需在更多城市路网和更高行为覆盖率数据下进一步验证。"""
    abstract_en = """Urban traffic signal control must cope with both time-varying traffic demand and heterogeneity in driving behavior. This study develops a behavior-state-aware reinforcement learning framework for traffic signal control while keeping vehicle routes, OD demand, and route choice fixed during training. External driving-style recognition results are aggregated into Calm, Neutral, and Aggressive shares, together with behavior entropy, to form intersection-level behavior states over time. These behavior states are optionally appended to the signal-control observation without changing the action space or vehicle routing process. Using the Changsha 4×4 network as a case study, we compare PPO/IPPO, PPO/IPPO+BS, DQN+BS, PressLight, and PressLight+BS. The results show that PPO/IPPO+BS achieves the best overall ranking among the final candidate methods. Compared with PPO/IPPO without behavior-state input, PPO/IPPO+BS reduces average travel time, queue length, and delay under all three random seeds, with mean improvements of 1.01%, 10.02%, and 1.96%, respectively. Meanwhile, its performance remains close to DQN+BS, indicating that behavior-state enhancement is not tied to a single reinforcement learning framework. These findings suggest that driving behavior heterogeneity can provide useful state information for signal control, although the conclusions should be further validated on more networks and datasets with higher behavior coverage."""
    keywords = "关键词：驾驶行为异质性；交通信号控制；强化学习；PPO/IPPO；行为状态增强；城市路网"
    (WORK_DIR / "manuscript" / "abstract_keywords_cn_en.md").write_text(
        f"# 摘要与关键词\n\n## 中文摘要\n{abstract_cn}\n\n## 英文摘要\n{abstract_en}\n\n## 关键词\n{keywords}\n",
        encoding="utf-8",
    )

    table_md = dataframe_to_markdown(vals["table"])
    draft = f"""# 驾驶行为异质性状态增强的城市路网强化学习信号控制方法

## 摘要
{abstract_cn}

## Abstract
{abstract_en}

## 关键词
驾驶行为异质性；交通信号控制；强化学习；PPO/IPPO；行为状态增强；城市路网

## 1 引言
城市道路交叉口是路网运行效率和安全风险累积的重要节点。随着交通需求持续增长，传统固定配时和基于压力的信号控制方法在面对时变交通流、空间不均衡排队以及驾驶行为差异时，往往难以充分刻画路网运行状态。近年来，深度强化学习被广泛用于自适应信号控制，其优势在于可以通过交互学习从状态到相位动作的映射。然而，现有多数研究主要关注流量、排队、延误、压力等交通运行变量，对于驾驶行为异质性在交叉口信号控制中的状态表达和控制价值讨论仍相对不足。

本文关注的问题是：在不进行路径诱导、不改变车辆 route 和 OD 需求的前提下，驾驶行为异质性信息能否作为状态增强信号提升路网交叉口信号控制效果。与交通诱导、动态分配或车辆重路由不同，本文研究对象限定为“仅信号控制”。训练过程中车辆路径选择保持固定，智能体动作空间仅包含交叉口信号相位控制。这样的设定有助于将行为状态输入的作用与路径选择机制区分开，避免把驾驶风格错误解释为路径选择概率。

本文的主要工作包括三点。第一，基于外部驾驶行为分类结果，构建交叉口—时间粒度的行为状态输入，将驾驶风格分为 Calm、Neutral 和 Aggressive，并引入行为熵刻画风格分布离散程度。第二，在 LibSignal 信号控制框架中实现 only-signal-control 实验流程，旁路 route guidance、reroute、dynamic assignment、Logit/DSTA 等路径诱导逻辑，保证所有方法使用相同需求输入。第三，以长沙 4×4 典型城市路网为案例，比较 PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS 等方法，分析行为状态输入对强化学习信号控制的影响。

需要强调的是，本文不将当前结果表述为某一算法显著优于所有方法。最终结果显示 PPO/IPPO+BS 在综合主指标上排名第一，但其与 DQN+BS 的差距较小；因此，本文更谨慎地将贡献概括为驾驶行为异质性状态增强框架及其在 PPO/IPPO 上的稳定增益。

## 2 文献综述
城市交通信号控制方法大体可分为固定配时、感应控制、基于压力或队列的控制，以及近年来发展迅速的强化学习控制。固定配时方法结构简单、工程可解释性强，但对需求波动适应性有限。MaxPressure 及其变体通过刻画上下游压力差实现相位选择，能够在一定条件下保持较好的稳定性，是交通信号控制中的重要基线方法。[参考文献待补：固定配时、MaxPressure 与自适应控制]

深度强化学习信号控制将交叉口信号控制建模为序贯决策问题，常见方法包括 DQN、PressLight、CoLight、PPO、MAPPO 等。价值函数方法通常实现较直接，适用于离散相位动作；策略梯度方法则可以直接优化随机策略，在多智能体信号控制中具有一定灵活性。[参考文献待补：DQN/PressLight/CoLight/PPO/MAPPO 在信号控制中的应用]

驾驶行为异质性研究通常关注驾驶风格识别、风险偏好、加减速特征和车辆轨迹模式。已有研究表明，不同驾驶风格可能影响跟驰、换道、停车、排队消散和通行效率。对于信号控制而言，如果仅使用传统交通流指标，可能无法充分反映不同时间和空间位置的行为结构差异。本文将行为识别结果转化为信号控制状态输入，而不是车辆路径选择概率，从而保持问题边界清晰。[参考文献待补：驾驶行为识别与交通运行影响]

现有融合行为信息与控制方法的研究仍面临两个问题：一是行为数据与控制状态之间的时间和空间对齐；二是行为信息是否稳定改善强化学习控制效果。本文围绕这两个问题建立行为状态接口、交叉口网格映射和可关闭的状态增强配置，并通过消融实验检验行为状态对 PPO/IPPO 的实际增益。

## 3 方法
### 3.1 问题描述与研究框架
考虑由多个信号控制交叉口组成的城市路网。车辆 OD、route 文件和路径选择在训练前确定，训练过程中保持不变。对每个交叉口 $i$，智能体在离散决策时刻 $t$ 根据局部交通状态和可选行为状态选择信号相位动作 $a_i^t$。本文不允许智能体执行 reroute、route guidance、dynamic assignment 或 OD redistribution；因此，动作空间仅为信号相位控制。

### 3.2 驾驶行为状态构建
外部驾驶行为识别模块将车辆出行划分为 Calm、Neutral 和 Aggressive 三类。对给定网格与时间片，记三类比例为 $p_{{calm}}$、$p_{{neutral}}$ 和 $p_{{aggressive}}$，则交叉口 $i$ 在时刻 $t$ 的行为状态向量定义为

$$
b_i^t=[p_{{calm}},p_{{neutral}},p_{{aggressive}},H_i^t],
$$

其中行为熵用于刻画驾驶风格分布的不确定性：

$$
H_i^t=-\\sum_k p_k\\log(p_k+\\epsilon).
$$

在实现中，若某交叉口或时间片缺少行为数据，则使用默认均匀分布进行兜底，避免训练过程因行为数据缺失而崩溃。

### 3.3 行为状态增强的信号控制状态空间
设传统交通状态为 $x_i^t$，包括排队、相位、车道车辆等既有状态特征。行为状态增强后的状态表示为

$$
s_i^t=[x_i^t,b_i^t].
$$

当 behavior_state 关闭时，状态退化为原始交通状态 $x_i^t$，用于消融实验。本文最终主线采用行为状态增强，而不改变信号动作空间和奖励定义。

### 3.4 PPO/IPPO 信号控制模型
PPO/IPPO 将每个交叉口视为独立策略学习主体。策略网络输出离散相位动作分布，价值网络估计状态价值。PPO 的 clipped objective 可写为

$$
L^{{CLIP}}(\\theta)=\\mathbb{{E}}\\left[\\min\\left(r_t(\\theta)A_t,\\operatorname{{clip}}(r_t(\\theta),1-\\epsilon,1+\\epsilon)A_t\\right)\\right],
$$

其中 $r_t(\\theta)$ 为新旧策略概率比，$A_t$ 为优势函数。价值损失采用

$$
L^V(\\phi)=\\mathbb{{E}}[(V_\\phi(s_t)-R_t)^2],
$$

同时加入熵项

$$
L^H(\\theta)=\\mathbb{{E}}[\\mathcal{{H}}(\\pi_\\theta(\\cdot|s_t))],
$$

以鼓励策略探索。最终优化目标由 clipped policy loss、value loss 与 entropy bonus 共同组成。

### 3.5 行为状态增强 PPO/IPPO
PPO/IPPO+BS 与 PPO/IPPO 的主要区别在于输入状态中是否拼接行为状态 $b_i^t$。二者使用相同路网、相同 route 文件、相同信号动作空间和相同主评价指标。通过 PPO/IPPO 与 PPO/IPPO+BS 的成对比较，可以检验行为状态输入是否带来稳定增益。

### 3.6 对比方法
本文保留 DQN+BS 作为强基线，保留 PressLight 与 PressLight+BS 作为压力型方法对照。PressLight+BS 的 seed44 在当前实验中表现异常，但正式统计保留该 seed，不进行删除后重算。

### 3.7 改善率计算
对于越低越好的指标，改善率定义为

$$
I=\\frac{{M_{{base}}-M_{{new}}}}{{|M_{{base}}|}}\\times100\\%.
$$

对于越高越好的 throughput，改善率定义为

$$
I=\\frac{{M_{{new}}-M_{{base}}}}{{|M_{{base}}|}}\\times100\\%.
$$

## 4 实验设计
实验采用长沙 4×4 路网，包含 16 个信号控制交叉口。正式主实验使用 WSL GPU 与 libsumo 接口完成，训练轮次为 200 episodes，每个 episode 包含 3600 个仿真步，并使用 3600 个测试步进行评价。随机种子为 42、43 和 44。行为数据来自驾驶行为分类结果，并通过交叉口网格映射与仿真交叉口对齐。正式主时间窗为 2023-09-08 18:30:00。

评价指标包括 average travel time、average queue length、average delay 和 throughput。其中前三个指标越低越好，throughput 越高越好。average reward 仅作为训练过程参考，不用于跨算法主排名。由于当前最终日志未提供可一致解析的 average waiting time 和 number of stops，二者未纳入主结果统计。

## 5 实验结果与分析
### 5.1 最终主结果
表 2 汇总了五组方法的最终结果。根据四个主指标构建的综合排名显示，PPO/IPPO+BS 排名第 1，DQN+BS 排名第 2，PressLight 排名第 3，PPO/IPPO base 排名第 4，PressLight+BS 排名第 5。

{table_md}

从均值看，PPO/IPPO+BS 的 average travel time 为 {nums['PPO_IPPOplusBS_tt']}，average queue length 为 {nums['PPO_IPPOplusBS_q']}，average delay 为 {nums['PPO_IPPOplusBS_delay']}，throughput 为 {nums['PPO_IPPOplusBS_th']}。DQN+BS 的对应指标分别为 {nums['DQNplusBS_tt']}、{nums['DQNplusBS_q']}、{nums['DQNplusBS_delay']} 和 {nums['DQNplusBS_th']}。两者差距较小，说明 DQN+BS 是强基线，不能将 PPO/IPPO+BS 表述为对 DQN+BS 的全面碾压。

### 5.2 行为状态对 PPO/IPPO 的影响
与 PPO/IPPO base 相比，PPO/IPPO+BS 在三个随机种子下均降低了 average travel time、average queue length 和 average delay，平均改善率分别为 1.01%、10.02% 和 1.96%。throughput 在 2/3 seeds 下改善，平均改善率为 0.46%。该结果表明，在当前长沙路网和行为数据覆盖条件下，行为状态输入对 PPO/IPPO 具有稳定的实用增益。

### 5.3 PPO/IPPO+BS 与 DQN+BS 的比较
PPO/IPPO+BS 与 DQN+BS 的比较需要谨慎。PPO/IPPO+BS 在综合主指标上排名更高，并在 throughput 上 3/3 seeds 优于 DQN+BS；但 average travel time 的平均改善仅约 0.025%，低于 0.5% 的差异阈值，delay 上 DQN+BS 反而更有优势。因此，本文将 PPO/IPPO+BS 表述为综合表现最优的当前主候选，同时保留 DQN+BS 作为表现接近的强基线。

### 5.4 PressLight+BS 的 seed 敏感性
PressLight+BS 在 seed44 下出现明显不利结果，使其 all-seed mean 表现下降。本文保留该 seed，并采用 all-seed mean 作为正式结果。这一处理避免了选择性删除不利种子导致的过度乐观结论。若后续需要解释该异常机制，应补充 action distribution、phase switching frequency 和 per-intersection queue 等诊断日志。

### 5.5 结果讨论
总体来看，行为状态对 PPO/IPPO 的增益较为稳定，而对 PressLight 的增强并不稳定。这说明行为状态增强并非对所有算法都必然有效，其作用可能取决于算法对状态特征的利用方式、策略更新机制和样本效率。本文主线因此不表述为“行为状态对所有算法均有效”，而表述为“驾驶行为异质性状态能够作为强化学习信号控制的有效增强信息，并在 PPO/IPPO 框架中表现出稳定实用增益”。

## 6 结论
本文构建了驾驶行为异质性状态增强的城市路网强化学习信号控制框架，并在仅信号控制设定下验证了行为状态输入的作用。实验结果表明，PPO/IPPO+BS 在最终候选方法中取得最优综合主指标表现；相较于 PPO/IPPO base，其在 average travel time、average queue length 和 average delay 上实现 3/3 seeds 改善。与此同时，DQN+BS 与 PPO/IPPO+BS 表现接近，是重要的强基线。

本文的局限性包括：实验仅包含三个随机种子；当前正式主实验基于单一长沙 4×4 路网；行为数据覆盖率仍有限；CoLight 等图结构算法未纳入最终主实验；waiting time 和 number of stops 未纳入主结果统计。未来研究可在更多城市路网、更高行为覆盖率数据以及图神经网络强化学习框架下进一步验证行为状态增强的泛化能力。

## 参考文献
本初稿不编造参考文献。请在人工修订阶段补充并核验与以下主题相关的真实文献：交通信号控制、MaxPressure、DQN/PressLight/CoLight/PPO/MAPPO、驾驶行为识别、SUMO/LibSignal 仿真平台。
"""
    (WORK_DIR / "manuscript" / "full_manuscript_draft_cn.md").write_text(draft, encoding="utf-8")


def generate_notes() -> None:
    formula = """# 方法公式草稿

本文方法章节已自然嵌入以下公式：

1. 行为状态向量：
   $b_i^t=[p_{calm},p_{neutral},p_{aggressive},H_i^t]$

2. 行为熵：
   $H_i^t=-\\sum_k p_k\\log(p_k+\\epsilon)$

3. 状态增强：
   $s_i^t=[x_i^t,b_i^t]$

4. PPO clipped objective：
   $L^{CLIP}(\\theta)=\\mathbb{E}[\\min(r_t(\\theta)A_t,\\operatorname{clip}(r_t(\\theta),1-\\epsilon,1+\\epsilon)A_t)]$

5. Value loss：
   $L^V(\\phi)=\\mathbb{E}[(V_\\phi(s_t)-R_t)^2]$

6. Entropy bonus：
   $L^H(\\theta)=\\mathbb{E}[\\mathcal{H}(\\pi_\\theta(\\cdot|s_t))]$

7. 改善率：
   - 越低越好：$I=(M_{base}-M_{new})/|M_{base}|\\times100\\%$
   - 越高越好：$I=(M_{new}-M_{base})/|M_{base}|\\times100\\%$
"""
    (WORK_DIR / "notes" / "method_formula_draft.md").write_text(formula, encoding="utf-8")

    placement = """# Table and figure placement plan

## Tables
- 表 1 对比算法设置：第 4.4 节；需人工整理算法、行为状态、奖励、动作空间、训练轮次。
- 表 2 最终主结果：第 5.1 节；来源 `tables/table_main_results.csv`。
- 表 3 PPO/IPPO 与 PPO/IPPO+BS 成对比较：第 5.2 节；来源 `final_paper_results/ppo_behavior_state_effect.csv`。
- 表 4 PPO/IPPO+BS 与 DQN+BS 稳健性比较：第 5.3 节；来源 `final_paper_results/ppo_bs_vs_dqn_bs_final_comparison.csv`。

## Figures
- 图 1 研究框架：需要后续绘制，目前无正式文件。
- 图 2 行为状态构建流程：需要后续绘制，目前无正式文件。
- 图 3 最终主指标对比：`figures/final_paper_results/fig_final_main_metrics_bar.*`。
- 图 4 PPO/IPPO 行为状态增益：`figures/final_paper_results/fig_ppo_behavior_state_gain.*`。
- 图 5 PPO/IPPO+BS 与 DQN+BS 种子级对比：`figures/final_paper_results/fig_ppo_bs_vs_dqn_bs.*`。
- 图 6 PressLight+BS seed 敏感性：`figures/final_paper_results/fig_presslight_bs_seed_sensitivity.*`。
"""
    (WORK_DIR / "notes" / "table_figure_placement_plan.md").write_text(placement, encoding="utf-8")

    risk = """# Paper risk checklist

1. 只有 3 个随机种子，不能写强显著性结论。
2. 行为覆盖率偏低，可能弱化行为状态效果。
3. 当前正式主实验只覆盖长沙 4×4 单一路网。
4. CoLight 未纳入最终主实验，只能作为未来工作或附加扩展。
5. PressLight+BS 存在 seed 敏感性，seed44 必须保留。
6. reward 尺度不可跨算法比较，不进入主排名。
7. waiting_time 和 stops 日志不可用，不能编造。
8. PPO/IPPO+BS 与 DQN+BS 差距较小，不能写全面碾压。
9. 不得写“显著优于所有方法”。
10. 不得将行为状态增益推广到所有算法。
"""
    (WORK_DIR / "notes" / "paper_risk_checklist.md").write_text(risk, encoding="utf-8")

    todo = """# Manual revision TODO

1. 参考文献：人工补充并核验信号控制、MaxPressure、PPO/IPPO、PressLight、驾驶行为识别、SUMO/LibSignal 等文献。
2. 图 1 和图 2：需重新设计研究框架图与行为状态构建流程图。
3. 表格：将主表、对比表转换为目标期刊要求的三线表。
4. 风格压缩：根据目标期刊字数要求压缩引言、综述和方法章节。
5. 英文润色：英文题目、摘要和图表标题需进行英文润色。
6. 局限性：补充行为覆盖率、单一路网、三随机种子和未纳入 CoLight 的说明。
7. 数值确认：提交前再次核对 `final_paper_results` 中所有表格数值。
8. 数据可用性：补充代码、配置、SUMO 路网、行为数据处理流程和复现实验命令说明。
"""
    (WORK_DIR / "notes" / "manual_revision_todo.md").write_text(todo, encoding="utf-8")


def write_generation_log() -> None:
    files = [
        WORK_DIR / "manuscript" / "paper_outline_cn.md",
        WORK_DIR / "manuscript" / "full_manuscript_draft_cn.md",
        WORK_DIR / "manuscript" / "abstract_keywords_cn_en.md",
        WORK_DIR / "notes" / "data_source_map.md",
        WORK_DIR / "notes" / "method_formula_draft.md",
        WORK_DIR / "notes" / "table_figure_placement_plan.md",
        WORK_DIR / "notes" / "paper_risk_checklist.md",
        WORK_DIR / "notes" / "manual_revision_todo.md",
        SUMMARY_INVENTORY,
        INPUT_CHECKLIST,
    ]
    lines = ["# Paper generation check", "", "| File | Exists |", "|---|---:|"]
    for path in files:
        lines.append(f"| `{path}` | {yes_no(path.exists())} |")
    lines.extend(
        [
            "",
            "No algorithm, action space, reward formula, or raw experiment result files were modified by this generation script.",
            "The manuscript draft uses values from final_paper_results and marks unavailable metrics rather than fabricating them.",
            "No reference list was fabricated; reference topics are marked for manual verification.",
        ]
    )
    (WORK_DIR / "logs" / "paper_generation_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    generate_inventory()
    generate_input_checklist()
    setup_workspace()
    generate_outline_and_draft()
    generate_notes()
    write_generation_log()
    print(
        {
            "work_dir": str(WORK_DIR),
            "outline": str(WORK_DIR / "manuscript" / "paper_outline_cn.md"),
            "draft": str(WORK_DIR / "manuscript" / "full_manuscript_draft_cn.md"),
            "inventory": str(SUMMARY_INVENTORY),
            "checklist": str(INPUT_CHECKLIST),
        }
    )


if __name__ == "__main__":
    main()
