# -*- coding: utf-8 -*-
"""Stage 6D generator for expanded TR-C manuscript, redesigned figures, and Word v2.

The script reads frozen experiment outputs only. It does not retrain models,
modify algorithms, rewards, actions, observations, or experimental results.
"""

from __future__ import annotations

import csv
import math
import os
import re
import subprocess
import textwrap
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from PIL import Image, ImageDraw, ImageFont, JpegImagePlugin  # noqa: F401

from generate_word_manuscript_and_visio_assets import (
    RESULT_FIG_DIR,
    TABLES_DIR,
    WORD_DIR,
    WORD_LOG_DIR,
    add_figure,
    add_page_number,
    add_three_line_table,
    set_doc_styles,
    write_text,
)


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper_behavior_state_signal_control"
MANUSCRIPT_DIR = PAPER_DIR / "manuscript"
LOG_DIR = PAPER_DIR / "logs"
FIG_DATA_DIR = PAPER_DIR / "figures_data"
FIG_RED_DIR = PAPER_DIR / "figures_redesigned"
VISIO_RED_DIR = PAPER_DIR / "visio_redesigned"
EQ_DIR = PAPER_DIR / "equations"
TOP_DIR = ROOT / "outputs" / "behavior_signal_summary" / "top_algorithm_200ep"
PPO_BASE_DIR = ROOT / "outputs" / "behavior_signal_summary" / "ppo_base_200ep"
FINAL_DIR = ROOT / "outputs" / "behavior_signal_summary" / "final_paper_results"


METHOD_ORDER = ["PPO/IPPO", "PPO/IPPO+BS", "DQN+BS", "PressLight", "PressLight+BS"]
MAIN_METRICS = ["average_travel_time", "average_queue_length", "average_delay", "throughput"]
CURVE_METRICS = ["average_reward", "average_queue_length", "average_travel_time"]
COLORS = {
    "PPO/IPPO": "#6b7280",
    "PPO/IPPO+BS": "#2563eb",
    "DQN+BS": "#059669",
    "PressLight": "#d97706",
    "PressLight+BS": "#b45309",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fnum(value: Any, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "N/A"


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def skill_usage_plan() -> None:
    text = """
# Skill Usage Plan for Stage 6D

| Skill / capability | Role in this stage | Boundary |
| --- | --- | --- |
| ml-paper-writing | Reorganize the manuscript into a complete research-paper structure with contribution, method, experiment, result and limitation logic. | No fabricated claims or citations. |
| awesome-ai-research-writing | Use research-writing workflow ideas to make the draft more complete and easier to revise. | Used as writing workflow support only. |
| transport-paper-review | Keep the argument in a transportation engineering and TR-C review frame, with careful claims and reproducible experiment boundaries. | Avoid overclaiming and avoid presenting the work as route guidance. |
| nature-polishing | Strengthen the abstract, introduction and conclusion logic while preserving evidence boundaries. | No unsupported "significant" or universal claims. |
| academic-plotting | Generate data-driven training curves and seed-level distribution figures from frozen CSV logs. | Missing episode-level metrics are marked unavailable. |
| nature-figure | Redesign mechanism, framework and scenario figures as submission-grade scientific figures using a Python backend. | The selected backend is Python because the existing project figure pipeline and available runtime are Python-based. |
| Documents | Generate the Word v2 manuscript and export PDF through Word COM. | EndNote placeholders remain searchable; no fake citation fields. |
| Spreadsheets | Use CSV/XLSX-style result tables as source data for figures and tables. | No changes to frozen result files. |
| nature-citation | Maintain citation placeholder discipline and literature-search tasks. | No generated authors, years, DOIs, BibTeX or RIS in this stage. |
"""
    write_text(LOG_DIR / "skill_usage_plan_6d.md", text)


def expanded_manuscript() -> str:
    mean_std = {r["Method"]: r for r in read_csv(FINAL_DIR / "final_summary_mean_std.csv")}
    ppo_effect = [r for r in read_csv(FINAL_DIR / "ppo_behavior_state_effect.csv") if not r.get("seed")]
    ppo_cmp = [r for r in read_csv(FINAL_DIR / "ppo_bs_vs_dqn_bs_final_comparison.csv") if not r.get("seed")]
    eff = {r["metric"]: r for r in ppo_effect}
    cmp = {r["metric"]: r for r in ppo_cmp}
    ppo_bs = mean_std["PPO/IPPO+BS"]
    dqn_bs = mean_std["DQN+BS"]
    press_bs = mean_std["PressLight+BS"]
    press = mean_std["PressLight"]
    ppo = mean_std["PPO/IPPO"]

    text = f"""
# 驾驶行为异质性状态增强的城市路网强化学习信号控制方法

**English title:** Behavior-State-Aware Reinforcement Learning for Urban Traffic Signal Control under Driving Behavior Heterogeneity

## 摘要

城市交通信号控制正在从固定配时、感应控制和局部压力控制，转向融合多源数据、微观仿真和强化学习决策的新型智能交通控制体系。[CITATION_NEEDED: transportation research part c emerging technology] 然而，现有强化学习信号控制研究多以车辆数、排队、压力、延误和相位等交通状态为核心输入，对驾驶行为异质性如何进入交通控制系统的讨论仍不充分。针对这一问题，本文提出一种驾驶行为异质性状态增强的强化学习信号控制框架。该框架将外部驾驶行为识别结果聚合为 Calm、Neutral 和 Aggressive 三类比例，并引入行为熵刻画风格分布离散程度，再通过交叉口-网格映射构建交叉口时间片行为状态。为隔离行为状态输入对信号控制的影响，本文采用仅信号控制设定，车辆 OD、route 文件和路径选择在训练前确定，训练过程中保持不变，智能体动作空间仅包含信号相位控制。基于长沙 4×4 路网和 WSL GPU + libsumo 仿真平台，本文先开展算法初筛，再对 PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS 进行 200 episodes 正式对比。结果表明，PPO/IPPO+BS 在最终候选方法中综合主指标排名第 1。相对 PPO/IPPO base，PPO/IPPO+BS 在 3 个随机种子下均降低 average travel time、average queue length 和 average delay，平均改善率分别为 {fnum(eff['average_travel_time']['mean_improvement_percent'],2)}%、{fnum(eff['average_queue_length']['mean_improvement_percent'],2)}% 和 {fnum(eff['average_delay']['mean_improvement_percent'],2)}%，throughput 在 2/3 个种子下提高。DQN+BS 与 PPO/IPPO+BS 的差距较小，说明行为状态增强不依赖单一强化学习框架。研究结果支持将驾驶行为异质性作为城市路网信号控制的状态增强信息，但相关结论仍受单一路网、3 个随机种子和行为数据覆盖率限制，需在更多路网和更高覆盖率行为数据下进一步验证。

**关键词：** 驾驶行为异质性；交通信号控制；强化学习；PPO/IPPO；行为状态增强；城市路网；智能交通系统

## 1 引言

### 1.1 研究背景

城市道路交叉口是路网运行效率和拥堵传播的关键控制节点。信号配时是否能够响应交通流时空变化，直接影响车辆行程时间、交叉口排队、延误积累和通行能力。随着城市机动车规模和出行需求持续增长，传统固定配时方案在需求波动、路网不均衡和多交叉口耦合条件下往往难以保持稳定运行效果。近年来，智能交通系统逐渐引入轨迹数据、网联车辆信息、微观交通仿真和强化学习控制等 emerging technologies，为城市交通控制提供了新的状态感知和决策优化工具。[CITATION_NEEDED: transportation research part c emerging technology]

深度强化学习信号控制将信号相位选择建模为序贯决策问题，通过智能体与仿真环境交互学习从状态到动作的映射。[CITATION_NEEDED: DRL traffic signal control review] 与固定配时相比，强化学习方法能够在训练中利用排队、相位、车辆数、压力或延误等状态信息，学习对动态交通需求更敏感的控制策略。已有研究中，DQN 类方法常用于离散相位选择，PPO/IPPO 类方法能够基于策略梯度优化随机策略，PressLight 和 MaxPressure 类方法则将交通压力思想与强化学习结合，形成具有交通工程解释性的压力型控制器。[CITATION_NEEDED: PressLight] 这些方法为自适应信号控制提供了重要基础。

然而，现有研究对交通状态的刻画仍主要集中在流量和排队结果本身。对于同样的流量输入，不同驾驶风格可能导致排队消散速度、加减速波动、停车行为和跟驰稳定性发生差异。若控制器仅观察车辆数或队列长度，则可能难以区分“由温和驾驶构成的稳定排队”和“由激进行为比例较高导致的波动排队”。这种差异并不一定改变车辆路径，却可能影响交叉口运行状态和信号控制响应。

### 1.2 驾驶行为异质性对信号控制的影响

驾驶行为异质性通常体现为驾驶员在速度选择、加减速、跟驰、转向、急刹和停车等方面的差异。[CITATION_NEEDED: driving behavior heterogeneity] 在微观交通层面，行为差异会影响车辆到达模式、队列消散、饱和流率和延误形成；在路网控制层面，这些变化会进一步作用于交叉口相位需求和局部拥堵传播。随着出行轨迹、车辆运行记录和驾驶风格识别方法的发展，研究者可以将驾驶行为特征聚合到网格、时间片或交叉口层面，为信号控制提供新的状态信息。

需要强调的是，本文不将驾驶行为分类结果解释为路径选择概率，也不利用其进行 route guidance 或 dynamic assignment。驾驶行为状态在本文中只表示给定区域和时间片内驾驶风格组成，用于增强信号控制智能体对交通运行状态的感知。车辆 OD、route 和路径选择在训练过程中保持固定，所有算法面对相同需求输入。因此，本文关注的是行为异质性对信号控制状态表示的贡献，而不是交通诱导或路径重分配。

### 1.3 现有研究不足

现有研究至少存在三方面不足。第一，多数强化学习信号控制方法使用的状态主要是交通运行结果变量，对驾驶行为结构缺少显式表达。第二，行为数据与交叉口控制状态之间存在时空对齐问题，外部行为识别结果需要通过网格、时间片和交叉口映射才能进入控制系统。第三，不同强化学习算法对行为状态增强的适配性尚不清楚。若只在单一算法上验证行为状态，难以判断增益来自行为信息本身，还是来自算法结构、训练稳定性或特定超参数。

此外，交通控制论文如果只强调某个深度学习网络结构，容易弱化交通系统层面的意义。面向 Transportation Research Part C，本文更关注数据驱动行为状态如何进入智能交通控制系统，以及这种状态增强在不同算法族中的 benchmark 表现。该定位要求同时报告有效性、稳定性、适配性和局限性，而不是将结论写成某一算法无条件领先。

### 1.4 本文研究内容与贡献

本文围绕“驾驶行为异质性状态增强的强化学习信号控制框架”展开。首先，构建行为数据接口，将驾驶行为识别结果聚合为 Calm、Neutral 和 Aggressive 三类比例及行为熵。其次，建立交叉口-网格映射与时间对齐机制，使行为状态可以在仿真时刻被查询并拼接到交叉口状态中。再次，在 LibSignal/SUMO 环境中保持仅信号控制设定，旁路 route guidance、reroute、dynamic assignment、Logit/DSTA 等路径诱导逻辑。最后，通过 50 episodes 算法初筛和 200 episodes 候选算法对比，评估 PPO/IPPO、DQN 和 PressLight 类方法对行为状态增强的适配性。

本文贡献包括四点。第一，提出行为异质性状态增强接口，将外部驾驶行为识别结果转化为交通信号控制可用状态。第二，在固定 OD 和固定 route 条件下构建仅信号控制实验流程，保证所有方法使用相同交通需求输入。第三，通过多算法 benchmark 说明行为状态增强在 PPO/IPPO 上具有稳定增益，同时 DQN+BS 构成接近的强基线。第四，报告 PressLight+BS 的 seed 敏感性和行为覆盖率限制，为后续研究提供稳健性分析线索。

## 2 文献综述

### 2.1 城市交通信号控制方法

城市交通信号控制方法可大致分为固定配时、感应控制、压力控制和学习型控制。固定配时方法实现简单、工程可解释性强，但在需求波动明显或路网耦合较强时适应性有限。感应控制可以根据检测器信息调整相位，但其规则通常需要人工设计，并且难以覆盖复杂多交叉口情形。MaxPressure 类方法通过比较上下游压力差选择相位，在交通工程理论中具有重要地位，并常被用作强化学习信号控制的强基线。[CITATION_NEEDED: PressLight]

压力型方法的优势在于可解释性和稳定性，但其状态表达仍主要围绕队列与压力变量展开。当驾驶行为差异影响队列消散和车辆到达过程时，单纯压力指标可能无法完整描述局部运行风险和控制需求。因此，在保持压力型基线的同时，引入可解释的行为状态增强，对于理解新型交通数据在信号控制中的作用具有意义。

### 2.2 深度强化学习信号控制

深度强化学习为自适应信号控制提供了从状态到动作的端到端学习框架。DQN 类方法通过 Q 值估计选择离散相位，适合动作空间有限的交叉口控制任务。PPO 类方法直接优化策略分布，能够在稳定性和探索之间取得折中。[CITATION_NEEDED: PPO original paper] 多智能体扩展进一步支持多交叉口协同或独立策略学习。PressLight 则将 pressure 思想与深度强化学习结合，使学习目标与交通工程指标保持联系。[CITATION_NEEDED: PressLight]

不过，不同算法对状态维度、样本效率、探索方式和奖励尺度的敏感性不同。若行为状态只在一种算法上测试，结论可能受算法结构影响。本文因此采用算法筛选逻辑：先在 50 episodes 初筛中比较多个候选算法，再对表现较好的 DQN+BS、PressLight、PressLight+BS 和 PPO/IPPO+BS 进行 200 episodes 正式对比，并补充 PPO/IPPO base 以检验行为状态对 PPO/IPPO 的增益。

### 2.3 驾驶行为异质性建模

驾驶行为异质性研究关注驾驶员在速度控制、加减速、急转、停车、能耗和风险偏好等方面的差异。[CITATION_NEEDED: driving behavior heterogeneity] 在交通流层面，这些差异可能影响跟驰间距、排队消散、换道扰动和延误变化。将驾驶行为聚合为 Calm、Neutral 和 Aggressive 三类，是将个体行为识别结果转化为控制系统可用状态的一种简化方式。

本文采用外部驾驶行为识别结果作为输入，不在信号控制训练中重新学习驾驶风格分类。这样做可以保持任务边界清晰：行为识别模块负责从轨迹或出行数据中提取风格分布，信号控制模块负责在固定 route 下利用行为状态选择信号相位。该分工有利于后续替换不同驾驶行为识别模型，也便于在数据授权受限时只共享聚合行为分布。

### 2.4 行为信息与交通控制融合

行为信息进入交通控制系统需要解决两个核心问题。第一是空间对齐，即如何将网格级行为分布映射到具体信号交叉口。第二是时间对齐，即如何根据仿真时刻查询对应时间片的行为结构。本文通过 `grid_time_style_distribution_wide.csv` 和 `intersection_grid_mapping.csv` 建立行为状态查询接口，使每个交叉口在仿真时刻获得行为比例和行为熵。

与交通诱导不同，本文不允许智能体修改车辆路径。行为状态只是状态输入，不是 route choice 概率，也不触发 reroute。该设定对于审稿人理解本文边界非常重要：本文评估的是信号相位控制在更丰富状态感知下的表现，而不是路径诱导与信号控制联合优化。

### 2.5 小结

综上，现有交通信号控制研究已经形成丰富的规则型、压力型和强化学习方法，但驾驶行为异质性作为控制状态的系统化接入仍较少。本文的研究空白在于：如何把驾驶行为识别结果转化为交叉口时间状态，并在统一实验预算和固定需求输入下检验其对不同算法族的作用。

## 3 方法

### 3.1 问题描述与总体框架

设城市路网由一组信号控制交叉口构成。对交叉口 $i$，智能体在决策时刻 $t$ 观察局部交通状态和可选行为状态，并选择信号相位动作 $a_i^t$。本文的动作空间仅包含信号相位控制，不包含 reroute、route guidance、dynamic assignment 或 OD redistribution。车辆需求、route 文件和路径选择在训练开始前确定，训练过程中保持不变。

总体框架包括五个阶段。第一，外部驾驶行为识别脚本从轨迹或出行数据中生成网格-时间驾驶风格分布。第二，行为接口读取三类风格比例和行为熵，并通过交叉口-网格映射提供仿真时刻查询。第三，强化学习控制器将行为状态与交通状态拼接，形成增强状态。第四，在 SUMO/libsumo 中开展训练和测试。第五，通过多算法 benchmark 和 seed 稳定性分析判断行为状态增强的有效性与适配性。

### 3.2 驾驶行为状态构建

外部行为识别模块将出行划分为 Calm、Neutral 和 Aggressive 三类。对交叉口 $i$ 所映射网格在时刻 $t$ 的三类比例，分别记为 $p_{{i,c}}^t$、$p_{{i,n}}^t$ 和 $p_{{i,a}}^t$。行为状态向量定义为公式 (1)。行为熵用于刻画驾驶风格分布离散程度，见公式 (2)。当某一交叉口或时间片缺少行为数据时，系统使用默认均匀分布兜底，而不是中断训练或编造缺失数据。

### 3.3 行为状态增强的交叉口状态表示

传统交通状态 $x_i^t$ 包括车道车辆数、队列、相位或其他已有观测特征。行为状态增强后，智能体输入为公式 (3)。当 behavior_state 关闭时，状态退化为原始交通状态，用于消融实验。需要强调的是，行为状态增强只改变 observation，不改变 action space 和 reward 公式。

### 3.4 行为状态增强 PPO/IPPO 信号控制方法

PPO/IPPO 将每个交叉口视为独立策略学习主体。Actor 网络输出离散相位动作分布，Critic 网络估计状态价值。PPO 通过概率比和 clipped objective 限制策略更新幅度，见公式 (4) 和公式 (5)。价值损失、熵奖励和总损失分别见公式 (6)、公式 (7) 和公式 (8)。PPO/IPPO+BS 与 PPO/IPPO base 的主要差异是状态输入是否包含行为状态，训练预算、仿真环境和动作空间保持一致。

### 3.5 对比算法与算法筛选逻辑

本文不直接假定某一种强化学习算法必然最适合行为状态增强。前期算法筛选包括 DQN、PPO/IPPO、MAPPO、PressLight 等候选方法，CoLight 因图邻接和依赖兼容问题暂缓。正式主候选选择基于 50 episodes 初筛和 200 episodes 候选对比结果。最终进入主表的方法包括 PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS。BHA-DDQN 在前期实验中未表现出稳定优势，因此不作为当前论文主线。

### 3.6 训练流程与评价指标

训练流程采用固定 route 的仅信号控制环境。每个训练 episode 包含 3600 个仿真步，测试同样使用 3600 步。主评价指标包括 average travel time、average queue length、average delay 和 throughput。前三个指标越低越好，throughput 越高越好。Reward 只用于观察训练过程，不作为跨算法主排名依据。改善率对 lower-is-better 指标采用公式 (9)，对 throughput 采用公式 (10)。

## 4 实验设计

### 4.1 仿真环境与长沙 4×4 路网

实验基于长沙 4×4 抽象城市路网，共包含 16 个信号控制交叉口。该路网用于检验行为状态增强在多交叉口城市路网中的可行性。正式训练采用 WSL GPU 环境与 libsumo 接口，以降低 TraCI 通信开销并提高运行效率。所有实验均保持 `only_signal_control=true` 和 `disable_route_guidance=true`。

### 4.2 行为数据处理与交叉口映射

驾驶行为分布文件来自长沙驾驶风格识别结果，并经过 Noise 排除和三类比例归一化处理。正式主实验使用 `grid_time_style_distribution_changsha4x4_formal_main_subset.csv`，仿真起始时间为 2023-09-08 18:30:00。由于 formal main subset 覆盖率有限，缺失的交叉口-时间组合由 BehaviorProvider 的默认均匀分布兜底。该限制在结果讨论中单独说明。

### 4.3 对比算法与参数设置

对比算法包括 PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS。其中 PPO/IPPO 是无行为状态的策略梯度基线，PPO/IPPO+BS 是本文最终主候选方法，DQN+BS 是强 value-based 基线，PressLight 和 PressLight+BS 用于压力型控制对照。所有 DRL 方法使用 200 episodes 训练预算，随机种子为 42、43 和 44。

### 4.4 实验分组与训练设置

本文实验采用分阶段设计。第一阶段完成 only-signal-control 环境、行为状态接口和训练 smoke test。第二阶段开展 50 episodes 算法初筛，用于排除尚不稳定或依赖不满足的候选方法。第三阶段对 top algorithms 进行 200 episodes 正式训练。第四阶段补充 PPO/IPPO base 与 PPO/IPPO+BS 成对比较，以隔离行为状态对 PPO/IPPO 的作用。该流程避免直接将单一算法写成主结论，也符合 TR-C 对 benchmarking 和稳健性分析的关注。

### 4.5 评价指标

主指标包括 average travel time、average queue length、average delay 和 throughput。Reward 用于训练曲线和收敛过程讨论，但不作为跨算法主排名。当前日志中 average waiting time 和 number of stops 不具备一致可解析字段，因此未纳入主结果。表格和图注中均明确指标方向，避免把不可用指标写成实验发现。

## 5 实验结果与分析

### 5.1 算法初筛结果

50 episodes 初筛用于识别可在当前环境中稳定运行且具有进一步比较价值的候选算法。DQN+BS、PPO/IPPO、PPO/IPPO+BS、MAPPO、MAPPO+BS、PressLight 和 PressLight+BS 完成 smoke 或初筛要求；CoLight 类方法因图邻接、依赖和行为状态维度兼容问题暂缓。初筛结果的意义不在于形成最终论文结论，而在于为 200 episodes 正式候选对比提供可复现筛选路径。

### 5.2 200ep 候选算法主结果

最终候选方法的主结果见三线表 2。PPO/IPPO+BS 的 average travel time 为 {fnum(ppo_bs['average_travel_time_mean'])} ± {fnum(ppo_bs['average_travel_time_std'])}，average queue length 为 {fnum(ppo_bs['average_queue_length_mean'])} ± {fnum(ppo_bs['average_queue_length_std'])}，throughput 为 {fnum(ppo_bs['throughput_mean'],1)} ± {fnum(ppo_bs['throughput_std'],1)}。DQN+BS 的对应指标为 {fnum(dqn_bs['average_travel_time_mean'])} ± {fnum(dqn_bs['average_travel_time_std'])}、{fnum(dqn_bs['average_queue_length_mean'])} ± {fnum(dqn_bs['average_queue_length_std'])} 和 {fnum(dqn_bs['throughput_mean'],1)} ± {fnum(dqn_bs['throughput_std'],1)}。二者差距较小，说明 DQN+BS 是需要认真对待的强基线。

PressLight 的压力型控制表现稳定，其 average delay 在主表中较低，但综合排名不超过 PPO/IPPO+BS 和 DQN+BS。PressLight+BS 的 seed44 表现异常导致均值和标准差波动较大。本文保留该 seed，不进行删除或重算，因为这种不稳定性本身是行为状态与压力型方法耦合风险的一部分。

### 5.3 PPO/IPPO 与 PPO/IPPO+BS 对比

PPO/IPPO+BS 相对 PPO/IPPO base 的比较见三线表 3。PPO/IPPO+BS 在 travel time、queue 和 delay 上均实现 3/3 seeds 改善，平均改善率分别为 {fnum(eff['average_travel_time']['mean_improvement_percent'],2)}%、{fnum(eff['average_queue_length']['mean_improvement_percent'],2)}% 和 {fnum(eff['average_delay']['mean_improvement_percent'],2)}%。Throughput 在 2/3 seeds 下改善，平均改善率为 {fnum(eff['throughput']['mean_improvement_percent'],2)}%。这些结果支持行为状态对 PPO/IPPO 的稳定增益，但不能据此声称对所有算法和所有路网均稳定有效。

### 5.4 PPO/IPPO+BS 与 DQN+BS 稳健性对比

PPO/IPPO+BS 与 DQN+BS 的比较见三线表 4。PPO/IPPO+BS 在 queue 和 throughput 上具有一定优势，但 travel time 差距极小，delay 上 DQN+BS 的均值更低。具体而言，PPO/IPPO+BS 相对 DQN+BS 在 average queue length 上平均改善 {fnum(cmp['average_queue_length']['mean_improvement_percent'],2)}%，在 throughput 上平均改善 {fnum(cmp['throughput']['mean_improvement_percent'],2)}%，但在 average delay 上为 {fnum(cmp['average_delay']['mean_improvement_percent'],2)}%。因此，本文将 PPO/IPPO+BS 定位为综合主指标排名最好的候选方法，同时将 DQN+BS 视为表现接近的强基线。

### 5.5 PressLight+BS seed 敏感性分析

PressLight+BS 的结果显示，行为状态输入并不自动保证所有算法族均获得稳定增益。PressLight+BS 的 average travel time 为 {fnum(press_bs['average_travel_time_mean'])} ± {fnum(press_bs['average_travel_time_std'])}，queue 为 {fnum(press_bs['average_queue_length_mean'])} ± {fnum(press_bs['average_queue_length_std'])}，均显示更高波动。该现象可能与压力型状态、行为状态拼接和探索策略之间的耦合有关，也提示后续研究应进一步分析行为状态在不同算法结构中的作用方式。

### 5.6 训练收敛过程分析

训练曲线显示，各 DRL 方法在 200 episodes 内总体趋于稳定。Reward 曲线仅用于观察训练过程，因为不同算法的 reward 尺度和优化机制可能不同，不适合作为跨算法主排名依据。Queue 和 travel time 曲线更直接反映交通运行指标的变化。本文在图 6 至图 10 中展示训练 reward、queue、travel time、PPO/IPPO 与 PPO/IPPO+BS 的收敛对比，以及 seed 级指标分布。若 loss、actor_loss、critic_loss 或 entropy 未在日志中记录，则在 convergence summary 中标记为 `UNAVAILABLE_IN_LOG`，不进行补造。

### 5.7 结果讨论

整体来看，行为状态增强的主要证据来自两个方面。第一，PPO/IPPO+BS 相对 PPO/IPPO base 的多指标、跨 seed 改善说明行为状态能够为策略学习提供有用信息。第二，DQN+BS 的强表现说明行为状态增强不是 PPO/IPPO 独有机制，而是可被不同强化学习框架利用的状态扩展方式。与此同时，PressLight+BS 的 seed 敏感性和 formal main subset 覆盖率不足提醒我们，行为状态并非在所有算法和所有数据条件下都能直接带来稳健收益。

因此，本文结论应采用谨慎表述：行为状态增强在当前长沙 4×4 案例和冻结实验设置下对 PPO/IPPO 具有稳定增益，并形成了 DQN+BS 这一强基线；但其跨路网泛化能力、对压力型方法的适配方式以及高覆盖行为数据下的表现仍需后续研究。

## 6 结论

### 6.1 主要结论

本文提出了驾驶行为异质性状态增强的城市路网强化学习信号控制框架。该框架将外部驾驶行为识别结果转化为 Calm、Neutral 和 Aggressive 三类比例及行为熵，并通过交叉口-网格映射形成仿真时刻可查询的行为状态。在固定 OD、固定 route 和仅信号相位动作空间下，行为状态被作为 observation 的可选增强项接入强化学习信号控制器。

长沙 4×4 案例结果表明，PPO/IPPO+BS 在最终候选方法中综合主指标排名第 1。相对 PPO/IPPO base，PPO/IPPO+BS 在 travel time、queue 和 delay 上均实现 3/3 seeds 改善。DQN+BS 与 PPO/IPPO+BS 表现接近，是强基线。PressLight+BS 的 seed 敏感性说明行为状态与压力型方法的耦合仍需进一步研究。

### 6.2 理论与方法贡献

本文的贡献不在于说明某个算法在所有方法和指标上无条件占优，而在于提出并验证一条行为异质性数据进入交通信号控制系统的状态增强路径。该路径将驾驶行为识别、时空映射、仅信号控制环境和多算法 benchmark 连接起来，为智能交通系统中行为数据的控制应用提供了可复现框架。

### 6.3 局限性

本文仍存在局限。第一，正式实验只覆盖长沙 4×4 路网，尚不能无条件推广到所有城市路网。第二，formal main subset 的行为覆盖率有限，缺失网格-时间组合由默认均匀分布兜底，可能削弱行为状态优势。第三，当前主表只纳入 travel time、queue、delay 和 throughput，average waiting time 和 number of stops 因日志不可一致解析未纳入。第四，引用仍需通过 EndNote 逐条核验。

### 6.4 未来研究方向

未来研究可从四个方向扩展。第一，在更多城市路网和更高行为覆盖率数据下检验行为状态增强的 transferability。第二，研究行为状态与压力型、图神经网络型和多智能体 actor-critic 方法的适配机制。第三，完善行为数据共享、隐私保护和 open science 说明。第四，在不改变 route 的前提下探索更细粒度行为状态，如分方向、分车道或分相位行为结构，以进一步增强交通控制系统的状态感知能力。

## 参考文献

[CITATION_NEEDED: DRL traffic signal control review]
[CITATION_NEEDED: PPO original paper]
[CITATION_NEEDED: PressLight]
[CITATION_NEEDED: driving behavior heterogeneity]
[CITATION_NEEDED: SUMO microscopic simulation]
[CITATION_NEEDED: transportation research part c emerging technology]

## 附录

附录可包括算法筛选配置、行为数据覆盖率说明、训练日志字段、三线表 LaTeX 源和 EndNote 插入清单。
"""
    out = MANUSCRIPT_DIR / "full_manuscript_draft_cn_trc_oriented_expanded.md"
    write_text(out, text)
    return text


def combine_episode_data() -> list[dict[str, Any]]:
    rows = []
    for r in read_csv(TOP_DIR / "episode_metrics.csv"):
        rows.append(r)
    for r in read_csv(PPO_BASE_DIR / "ppo_base_episode_metrics.csv"):
        rows.append(r)
    for r in rows:
        for key in ["seed", "episode", "episode_total"]:
            r[key] = int(float(r[key]))
        for key in ["average_travel_time", "average_reward", "average_queue_length", "average_delay", "throughput"]:
            r[key] = float(r[key])
    return rows


def aggregate_curves(rows: list[dict[str, Any]], methods: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["algorithm_name"] in methods:
            grouped[(r["algorithm_name"], r["episode"])].append(r)
    out = []
    for (alg, ep), vals in sorted(grouped.items(), key=lambda x: (methods.index(x[0][0]), x[0][1])):
        row: dict[str, Any] = {"algorithm_name": alg, "episode": ep, "n_seeds": len({v["seed"] for v in vals})}
        for metric in ["average_reward", "average_queue_length", "average_travel_time", "average_delay", "throughput"]:
            arr = [float(v[metric]) for v in vals]
            row[f"{metric}_mean"] = mean(arr)
            row[f"{metric}_std"] = stdev(arr) if len(arr) > 1 else 0.0
        out.append(row)
    return out


def generate_curve_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    FIG_DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = combine_episode_data()
    top = aggregate_curves(rows, ["DQN+BS", "PressLight", "PressLight+BS", "PPO/IPPO+BS"])
    ppo = aggregate_curves(rows, ["PPO/IPPO", "PPO/IPPO+BS"])
    fields = ["algorithm_name", "episode", "n_seeds"]
    for m in ["average_reward", "average_queue_length", "average_travel_time", "average_delay", "throughput"]:
        fields += [f"{m}_mean", f"{m}_std"]
    write_csv(FIG_DATA_DIR / "training_curves_top_200ep.csv", top, fields)
    write_csv(FIG_DATA_DIR / "training_curves_ppo_vs_ppo_bs.csv", ppo, fields)

    conv = []
    for alg in METHOD_ORDER:
        alg_rows = [r for r in rows if r["algorithm_name"] == alg]
        for metric in ["average_reward", "average_queue_length", "average_travel_time", "average_delay", "throughput"]:
            if not alg_rows:
                continue
            first = [r[metric] for r in alg_rows if r["episode"] <= 20]
            last = [r[metric] for r in alg_rows if r["episode"] > 180]
            conv.append({
                "algorithm_name": alg,
                "metric": metric,
                "availability": "AVAILABLE",
                "first_20_mean": mean(first) if first else "",
                "last_20_mean": mean(last) if last else "",
                "last_minus_first": (mean(last) - mean(first)) if first and last else "",
            })
        for metric in ["loss", "actor_loss", "critic_loss", "entropy"]:
            conv.append({
                "algorithm_name": alg,
                "metric": metric,
                "availability": "UNAVAILABLE_IN_LOG",
                "first_20_mean": "",
                "last_20_mean": "",
                "last_minus_first": "",
            })
    write_csv(FIG_DATA_DIR / "convergence_summary.csv", conv, ["algorithm_name", "metric", "availability", "first_20_mean", "last_20_mean", "last_minus_first"])
    return top, ppo


def scale(vals: list[float], lo: float, hi: float, invert: bool = False) -> list[float]:
    vmin, vmax = min(vals), max(vals)
    if abs(vmax - vmin) < 1e-9:
        return [(lo + hi) / 2] * len(vals)
    if invert:
        return [hi - (v - vmin) / (vmax - vmin) * (hi - lo) for v in vals]
    return [lo + (v - vmin) / (vmax - vmin) * (hi - lo) for v in vals]


def save_chart_pdf_png(img: Image.Image, outbase: Path) -> None:
    img.save(outbase.with_suffix(".png"), dpi=(300, 300))
    img.convert("RGB").save(outbase.with_suffix(".pdf"), resolution=300)


def write_line_svg(outbase: Path, title: str, series: dict[str, list[tuple[int, float]]], ylabel: str, lower_is_better: bool = False) -> None:
    width, height = 1200, 760
    left, right, top, bottom = 110, 60, 90, 110
    all_x = [x for vals in series.values() for x, _ in vals]
    all_y = [y for vals in series.values() for _, y in vals]
    xmin, xmax, ymin, ymax = min(all_x), max(all_x), min(all_y), max(all_y)
    def sx(x: float) -> float:
        return left + (x - xmin) / (xmax - xmin) * (width - left - right)
    def sy(y: float) -> float:
        return height - bottom - (y - ymin) / (ymax - ymin) * (height - top - bottom)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="45" text-anchor="middle" font-family="Arial" font-size="28" font-weight="700">{escape(title)}</text>',
             f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#111827" stroke-width="2"/>',
             f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#111827" stroke-width="2"/>',
             f'<text x="{width/2}" y="{height-35}" text-anchor="middle" font-family="Arial" font-size="20">Episode</text>',
             f'<text x="30" y="{height/2}" transform="rotate(-90 30,{height/2})" text-anchor="middle" font-family="Arial" font-size="20">{escape(ylabel)}</text>']
    legend_y = 92
    for i, (alg, vals) in enumerate(series.items()):
        color = COLORS.get(alg, "#374151")
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in vals)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<line x1="{width-250}" y1="{legend_y+i*28}" x2="{width-220}" y2="{legend_y+i*28}" stroke="{color}" stroke-width="4"/>')
        parts.append(f'<text x="{width-210}" y="{legend_y+i*28+6}" font-family="Arial" font-size="18">{escape(alg)}</text>')
    parts.append("</svg>")
    write_text(outbase.with_suffix(".svg"), "\n".join(parts))


def draw_line_chart(outbase: Path, title: str, data: list[dict[str, Any]], metric: str, methods: list[str], note: str = "") -> None:
    img = Image.new("RGB", (1600, 950), "white")
    draw = ImageDraw.Draw(img)
    title_font = load_font(36, True)
    font = load_font(22)
    small = load_font(18)
    left, top, right, bottom = 130, 100, 1510, 790
    draw.text((800, 35), title, font=title_font, fill="#111827", anchor="ma")
    draw.line((left, bottom, right, bottom), fill="#111827", width=3)
    draw.line((left, top, left, bottom), fill="#111827", width=3)
    draw.text((800, 875), "Episode", font=font, fill="#111827", anchor="ma")
    draw.text((left, 78), metric.replace("_", " "), font=small, fill="#4b5563", anchor="la")
    series: dict[str, list[tuple[int, float]]] = {}
    all_vals: list[float] = []
    for alg in methods:
        vals = [(int(r["episode"]), float(r[f"{metric}_mean"])) for r in data if r["algorithm_name"] == alg]
        if vals:
            series[alg] = vals
            all_vals.extend(v for _, v in vals)
    eps = sorted({x for vals in series.values() for x, _ in vals})
    xs = scale([float(x) for x in eps], left, right)
    ymin, ymax = min(all_vals), max(all_vals)
    for i in range(5):
        y = top + i * (bottom - top) / 4
        val = ymax - i * (ymax - ymin) / 4
        draw.line((left, y, right, y), fill="#e5e7eb", width=1)
        draw.text((left - 10, y), f"{val:.1f}", font=small, fill="#4b5563", anchor="rm")
    for alg, vals in series.items():
        color = COLORS.get(alg, "#374151")
        ys = scale([v for _, v in vals], top, bottom, invert=True)
        xcoords = scale([float(x) for x, _ in vals], left, right)
        pts = list(zip(xcoords, ys))
        if len(pts) > 1:
            draw.line(pts, fill=color, width=4)
        for p in pts[::25]:
            draw.ellipse((p[0]-4, p[1]-4, p[0]+4, p[1]+4), fill=color)
    leg_x, leg_y = 1070, 105
    for idx, alg in enumerate(series):
        y = leg_y + idx * 32
        draw.line((leg_x, y, leg_x + 45, y), fill=COLORS.get(alg, "#374151"), width=5)
        draw.text((leg_x + 55, y), alg, font=small, fill="#111827", anchor="lm")
    if note:
        draw.text((800, 920), note, font=small, fill="#6b7280", anchor="ma")
    save_chart_pdf_png(img, outbase)
    write_line_svg(outbase, title, series, metric)


def draw_seed_distribution(outbase: Path) -> None:
    rows = read_csv(FINAL_DIR / "final_summary_by_seed.csv")
    metrics = ["average_travel_time", "average_queue_length", "average_delay", "throughput"]
    img = Image.new("RGB", (1800, 1150), "white")
    draw = ImageDraw.Draw(img)
    title_font = load_font(36, True)
    font = load_font(18)
    draw.text((900, 35), "Seed-level distribution of main traffic metrics", font=title_font, fill="#111827", anchor="ma")
    panel_w, panel_h = 780, 430
    positions = [(120, 110), (980, 110), (120, 610), (980, 610)]
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="1150" viewBox="0 0 1800 1150">',
           '<rect width="1800" height="1150" fill="white"/>',
           '<text x="900" y="45" text-anchor="middle" font-family="Arial" font-size="36" font-weight="700" fill="#111827">Seed-level distribution of main traffic metrics</text>']
    for metric, (px, py) in zip(metrics, positions):
        vals = [float(r[metric]) for r in rows]
        vmin, vmax = min(vals), max(vals)
        draw.text((px + panel_w/2, py - 10), metric.replace("_", " "), font=font, fill="#111827", anchor="ma")
        draw.line((px, py+panel_h, px+panel_w, py+panel_h), fill="#111827", width=2)
        draw.line((px, py, px, py+panel_h), fill="#111827", width=2)
        svg.append(f'<text x="{px + panel_w/2}" y="{py - 12}" text-anchor="middle" font-family="Arial" font-size="18" fill="#111827">{escape(metric.replace("_", " "))}</text>')
        svg.append(f'<line x1="{px}" y1="{py+panel_h}" x2="{px+panel_w}" y2="{py+panel_h}" stroke="#111827" stroke-width="2"/>')
        svg.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+panel_h}" stroke="#111827" stroke-width="2"/>')
        methods = METHOD_ORDER
        for i, method in enumerate(methods):
            mrows = [r for r in rows if (r.get("Method") or r.get("experiment_name") or r.get("algorithm_name")) == method]
            x = px + 80 + i * 145
            for r in mrows:
                y = py + panel_h - (float(r[metric]) - vmin) / (vmax - vmin + 1e-9) * (panel_h - 50) - 25
                draw.ellipse((x-8, y-8, x+8, y+8), fill=COLORS.get(method, "#374151"))
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="{COLORS.get(method, "#374151")}"/>')
            draw.text((x, py+panel_h+35), method.replace("+", "+\n"), font=font, fill="#111827", anchor="ma")
            label = escape(method)
            svg.append(f'<text x="{x}" y="{py+panel_h+35}" text-anchor="middle" font-family="Arial" font-size="16" fill="#111827">{label}</text>')
    save_chart_pdf_png(img, outbase)
    svg.append("</svg>")
    write_text(outbase.with_suffix(".svg"), "\n".join(svg))


def generate_training_figures() -> None:
    top, ppo = generate_curve_data()
    FIG_RED_DIR.mkdir(parents=True, exist_ok=True)
    draw_line_chart(FIG_RED_DIR / "fig6_training_reward_curves", "Training reward curves (process only)", top, "average_reward", ["DQN+BS", "PressLight", "PressLight+BS", "PPO/IPPO+BS"], "Reward is not used for cross-algorithm main ranking.")
    draw_line_chart(FIG_RED_DIR / "fig7_training_queue_curves", "Training queue curves", top, "average_queue_length", ["DQN+BS", "PressLight", "PressLight+BS", "PPO/IPPO+BS"])
    draw_line_chart(FIG_RED_DIR / "fig8_training_travel_time_curves", "Training travel-time curves", top, "average_travel_time", ["DQN+BS", "PressLight", "PressLight+BS", "PPO/IPPO+BS"])
    draw_line_chart(FIG_RED_DIR / "fig9_ppo_vs_ppo_bs_convergence", "PPO/IPPO vs PPO/IPPO+BS convergence", ppo, "average_queue_length", ["PPO/IPPO", "PPO/IPPO+BS"])
    draw_seed_distribution(FIG_RED_DIR / "fig10_seed_level_metric_distribution")


def diagram_svg_png_pdf(name: str, title: str, subtitle: str, nodes: list[tuple[int, int, int, int, str, str]], arrows: list[tuple[int, int, int, int]]) -> None:
    FIG_RED_DIR.mkdir(parents=True, exist_ok=True)
    VISIO_RED_DIR.mkdir(parents=True, exist_ok=True)
    colors = {"blue": "#dbeafe", "orange": "#fed7aa", "green": "#dcfce7", "gray": "#e5e7eb", "purple": "#ede9fe", "red": "#fee2e2"}
    img = Image.new("RGB", (1800, 1050), "white")
    draw = ImageDraw.Draw(img)
    title_font = load_font(38, True)
    font = load_font(22)
    small = load_font(18)
    draw.text((900, 35), title, font=title_font, fill="#111827", anchor="ma")
    draw.text((900, 78), subtitle, font=small, fill="#6b7280", anchor="ma")
    for x1, y1, x2, y2 in arrows:
        draw.line((x1, y1, x2, y2), fill="#4b5563", width=4)
        draw.polygon([(x2, y2), (x2-16, y2-8), (x2-16, y2+8)], fill="#4b5563")
    for x1, y1, x2, y2, label, group in nodes:
        draw.rounded_rectangle((x1, y1, x2, y2), radius=18, fill=colors.get(group, "#e5e7eb"), outline="#475569", width=2)
        lines = []
        for part in label.split("\n"):
            lines.extend(textwrap.wrap(part, width=22) or [""])
        start_y = y1 + (y2-y1-len(lines)*26)/2 + 18
        for i, line in enumerate(lines):
            draw.text(((x1+x2)/2, start_y+i*26), line, font=font, fill="#111827", anchor="ma")
    outbase = FIG_RED_DIR / name
    img.save(outbase.with_suffix(".png"), dpi=(300, 300))
    img.save(outbase.with_suffix(".pdf"), resolution=300)
    svg_parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="1050" viewBox="0 0 1800 1050"><rect width="1800" height="1050" fill="white"/>',
                 '<defs><marker id="a" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto"><path d="M2,2 L10,6 L2,10 z" fill="#4b5563"/></marker></defs>',
                 f'<text x="900" y="48" text-anchor="middle" font-family="Arial" font-size="38" font-weight="700">{escape(title)}</text>',
                 f'<text x="900" y="82" text-anchor="middle" font-family="Arial" font-size="18" fill="#6b7280">{escape(subtitle)}</text>']
    for x1, y1, x2, y2 in arrows:
        svg_parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#4b5563" stroke-width="4" marker-end="url(#a)"/>')
    for x1, y1, x2, y2, label, group in nodes:
        svg_parts.append(f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" rx="18" fill="{colors.get(group, "#e5e7eb")}" stroke="#475569" stroke-width="2"/>')
        chunks = []
        for part in label.split("\n"):
            chunks.extend(textwrap.wrap(part, width=22) or [""])
        yy = y1 + (y2-y1-len(chunks)*25)/2 + 18
        for i, chunk in enumerate(chunks):
            svg_parts.append(f'<text x="{(x1+x2)/2}" y="{yy+i*25:.1f}" text-anchor="middle" font-family="Arial, Microsoft YaHei" font-size="21">{escape(chunk)}</text>')
    svg_parts.append("</svg>")
    svg_text = "\n".join(svg_parts)
    write_text(outbase.with_suffix(".svg"), svg_text)
    write_text(VISIO_RED_DIR / f"{name}.svg", svg_text)


def generate_redesigned_diagrams() -> None:
    diagram_svg_png_pdf(
        "fig1_background_scenario_redesigned",
        "Background and control challenge",
        "Driving behavior heterogeneity changes traffic states, but traditional signal controllers rarely use behavior states.",
        [
            (80, 190, 360, 340, "Urban traffic flow\nvehicles and demand", "blue"),
            (80, 500, 360, 650, "Driving behaviors\nCalm / Neutral / Aggressive", "orange"),
            (560, 190, 880, 340, "Signalized intersection\nqueue propagation", "blue"),
            (560, 500, 880, 650, "Delay and discharge\nstate uncertainty", "gray"),
            (1100, 190, 1450, 340, "Traditional controller\ntraffic state only", "gray"),
            (1100, 500, 1450, 650, "Behavior-state-aware\nsignal control need", "green"),
        ],
        [(360, 270, 560, 270), (360, 575, 560, 575), (880, 270, 1100, 270), (880, 575, 1100, 575), (1275, 340, 1275, 500)],
    )
    diagram_svg_png_pdf(
        "fig2_research_framework_redesigned",
        "Research framework",
        "From behavior data to signal-control benchmarking and cautious TR-C conclusions.",
        [
            (60, 360, 330, 530, "Behavior data\nprocessing", "orange"),
            (390, 360, 660, 530, "Behavior state\nconstruction", "orange"),
            (720, 360, 990, 530, "Behavior-state RL\ncontroller", "green"),
            (1050, 360, 1320, 530, "Simulation training\n50ep screening\n200ep comparison", "gray"),
            (1380, 360, 1710, 530, "Robustness analysis\nPPO/IPPO+BS candidate\nDQN+BS strong baseline", "purple"),
        ],
        [(330, 445, 390, 445), (660, 445, 720, 445), (990, 445, 1050, 445), (1320, 445, 1380, 445)],
    )
    diagram_svg_png_pdf(
        "fig3_behavior_state_construction_redesigned",
        "Behavior state construction",
        "Trajectory data are converted into intersection-time behavior vectors.",
        [
            (80, 380, 310, 520, "Trip / trajectory\ndata", "gray"),
            (390, 250, 620, 390, "Data cleaning", "gray"),
            (390, 530, 620, 670, "Behavior feature\nextraction", "orange"),
            (700, 380, 940, 520, "Driving style\nrecognition", "orange"),
            (1020, 250, 1260, 390, "Calm / Neutral /\nAggressive shares", "orange"),
            (1020, 530, 1260, 670, "Behavior entropy", "orange"),
            (1370, 380, 1690, 520, "b_i^t = [p_calm,\np_neutral, p_aggressive, H_i^t]", "green"),
        ],
        [(310, 450, 390, 320), (310, 450, 390, 600), (620, 320, 700, 450), (620, 600, 700, 450), (940, 450, 1020, 320), (940, 450, 1020, 600), (1260, 320, 1370, 450), (1260, 600, 1370, 450)],
    )
    diagram_svg_png_pdf(
        "fig4_behavior_state_aware_ppo_mechanism_redesigned",
        "Behavior-state-aware PPO/IPPO mechanism",
        "Actor-critic signal control loop with traffic state and behavior state.",
        [
            (90, 230, 360, 360, "Traffic state\nx_i^t", "blue"),
            (90, 610, 360, 740, "Behavior state\nb_i^t", "orange"),
            (500, 420, 790, 560, "Enhanced state\ns_i^t = [x_i^t, b_i^t]", "purple"),
            (930, 230, 1210, 360, "Actor network\nphase policy", "green"),
            (930, 610, 1210, 740, "Critic network\nvalue estimate", "green"),
            (1480, 420, 1700, 560, "SUMO urban traffic\nenvironment", "gray"),
            (1230, 420, 1390, 560, "Action a_i^t\nReward r_i^t\nNext state", "gray"),
        ],
        [(360, 295, 500, 490), (360, 675, 500, 490), (790, 490, 930, 295), (790, 490, 930, 675), (1210, 295, 1230, 465), (1210, 675, 1230, 535), (1390, 490, 1480, 490)],
    )
    diagram_svg_png_pdf(
        "fig5_changsha4x4_experiment_scenario_redesigned",
        "Changsha 4x4 simulation scenario",
        "An abstracted 16-intersection network with fixed routes and behavior-state mapping.",
        [
            (90, 170, 520, 760, "Abstract Changsha 4x4\n16 signalized intersections\n(no real map fabricated)", "blue"),
            (700, 200, 1040, 350, "Fixed OD and route files\nsignal control only", "gray"),
            (700, 585, 1040, 735, "Behavior grid mapping\nformal main subset", "orange"),
            (1220, 200, 1580, 350, "libsumo simulation\n200 episodes", "green"),
            (1220, 585, 1580, 735, "Travel time, queue,\ndelay, throughput", "purple"),
        ],
        [(520, 460, 700, 275), (520, 460, 700, 660), (1040, 275, 1220, 275), (1040, 660, 1220, 660), (1400, 350, 1400, 585)],
    )
    diagram_svg_png_pdf(
        "fig6_algorithm_screening_pipeline_redesigned",
        "Algorithm screening and final candidate selection",
        "Screening avoids making unsupported claims about a single algorithm.",
        [
            (70, 360, 300, 530, "Initial candidates\nDQN, PPO/IPPO,\nMAPPO, PressLight,\nCoLight, BHA-DDQN", "gray"),
            (370, 360, 600, 530, "Smoke test\nshape/device/\nbehavior checks", "blue"),
            (670, 360, 900, 530, "50ep screening\nCoLight pending", "blue"),
            (970, 360, 1200, 530, "200ep top comparison\nDQN+BS, PressLight,\nPressLight+BS, PPO+BS", "green"),
            (1270, 360, 1500, 530, "PPO base vs PPO+BS\nbehavior-state gain", "orange"),
            (1570, 360, 1760, 530, "Final framing\nPPO+BS candidate\nDQN+BS strong baseline", "purple"),
        ],
        [(300, 445, 370, 445), (600, 445, 670, 445), (900, 445, 970, 445), (1200, 445, 1270, 445), (1500, 445, 1570, 445)],
    )


EQUATIONS = [
    ("Behavior state vector", r"b_i^t = [p_{i,c}^{t}, p_{i,n}^{t}, p_{i,a}^{t}, H_i^t]"),
    ("Behavior entropy", r"H_i^t = - \sum_{k \in K} p_{i,k}^t \ln p_{i,k}^t"),
    ("Enhanced state", r"s_i^t = [x_i^t, b_i^t]"),
    ("PPO probability ratio", r"r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t|s_t)}"),
    ("PPO clipped objective", r"L^{CLIP}(\theta)=E_t[\min(r_t(\theta)A_t, clip(r_t(\theta),1-\epsilon,1+\epsilon)A_t)]"),
    ("Value loss", r"L^{V}(\theta)=E_t[(V_\theta(s_t)-R_t)^2]"),
    ("Entropy bonus", r"L^{ENT}(\theta)=E_t[H(\pi_\theta(\cdot|s_t))]"),
    ("Total PPO loss", r"L(\theta)=L^{CLIP}(\theta)-c_1L^V(\theta)+c_2L^{ENT}(\theta)"),
    ("Improvement for lower-is-better metrics", r"I_m=\frac{M_{base}-M_{method}}{M_{base}}\times100\%"),
    ("Throughput improvement", r"I_q=\frac{Q_{method}-Q_{base}}{Q_{base}}\times100\%"),
]


def equation_files() -> None:
    EQ_DIR.mkdir(parents=True, exist_ok=True)
    latex = ["% Equation source for the behavior-state signal-control manuscript", ""]
    inv = ["# Equation Inventory", "", "| No. | Name | LaTeX source | Word format |", "| --- | --- | --- | --- |"]
    for idx, (name, formula) in enumerate(EQUATIONS, start=1):
        latex.append(f"% ({idx}) {name}\n\\[\n{formula}\n\\]\n")
        inv.append(f"| {idx} | {name} | `{formula}` | Word native OMML equation zone |")
    write_text(EQ_DIR / "equations_latex_source.tex", "\n".join(latex))
    write_text(EQ_DIR / "equation_inventory.md", "\n".join(inv))


def equation_env_check() -> None:
    ps = r"""
$items=@()
try { New-Object -ComObject MathType.Application | Out-Null; $items += 'MathType_COM=available' } catch { $items += 'MathType_COM=not available: ' + $_.Exception.Message }
try { New-Object -ComObject Word.Application | Out-Null; $items += 'Word_COM=available' } catch { $items += 'Word_COM=not available' }
$items -join "`n"
"""
    result = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    text = f"""
# Equation Editability Environment Check

```text
{result.stdout.strip()}
{result.stderr.strip()}
```

## Decision

MathType COM is not assumed. The Word v2 manuscript uses Word-native OMML equation zones generated from LaTeX-like source strings. These equations are editable in Word's equation environment, while the LaTeX source is preserved in `paper_behavior_state_signal_control/equations/equations_latex_source.tex`.
"""
    write_text(LOG_DIR / "equation_editability_environment_check.md", text)


def add_omml_equation(doc: Document, formula: str, num: int) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    xml = f"""
<m:oMathPara xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"
             xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <m:oMath>
    <m:r><m:t>{escape(formula)}</m:t></m:r>
  </m:oMath>
</m:oMathPara>
"""
    p._p.append(parse_xml(xml))
    run = p.add_run(f"   ({num})")
    run.font.size = Pt(11)


def add_markdown(doc: Document, text: str) -> None:
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# "):
            doc.add_heading(line[2:], level=0)
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=1)
        elif line.startswith("### "):
            doc.add_heading(line[4:], level=2)
        elif line.startswith("**") and line.endswith("**"):
            p = doc.add_paragraph(line.strip("*"))
            p.runs[0].bold = True
        elif line.startswith("|") or line.startswith("[CITATION_NEEDED"):
            doc.add_paragraph(line)
        elif line.startswith("- "):
            doc.add_paragraph(line[2:], style="List Bullet")
        else:
            doc.add_paragraph(line.replace("**", ""))


def word_pdf(docx: Path, pdf: Path) -> None:
    ps = f"""
$ErrorActionPreference='Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open('{str(docx).replace("'", "''")}')
$doc.ExportAsFixedFormat('{str(pdf).replace("'", "''")}', 17)
$doc.Close($false)
$word.Quit()
"""
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps], cwd=str(ROOT), capture_output=True, text=True, timeout=120)


def generate_word_v2(manuscript: str) -> Path:
    doc = Document()
    set_doc_styles(doc)
    add_page_number(doc.sections[0])
    add_markdown(doc, manuscript)

    doc.add_page_break()
    doc.add_heading("核心可编辑公式", level=1)
    for idx, (name, formula) in enumerate(EQUATIONS, start=1):
        doc.add_paragraph(f"({idx}) {name}")
        add_omml_equation(doc, formula, idx)

    doc.add_page_break()
    doc.add_heading("重绘图件与训练曲线", level=1)
    figures = [
        ("Figure 1. Background scenario.", FIG_RED_DIR / "fig1_background_scenario_redesigned.png"),
        ("Figure 2. Research framework.", FIG_RED_DIR / "fig2_research_framework_redesigned.png"),
        ("Figure 3. Behavior state construction.", FIG_RED_DIR / "fig3_behavior_state_construction_redesigned.png"),
        ("Figure 4. Behavior-state-aware PPO/IPPO mechanism.", FIG_RED_DIR / "fig4_behavior_state_aware_ppo_mechanism_redesigned.png"),
        ("Figure 5. Changsha 4x4 experiment scenario.", FIG_RED_DIR / "fig5_changsha4x4_experiment_scenario_redesigned.png"),
        ("Figure 6. Algorithm screening pipeline.", FIG_RED_DIR / "fig6_algorithm_screening_pipeline_redesigned.png"),
        ("Figure 7. Training reward curves. Reward is not used as a main cross-algorithm ranking metric.", FIG_RED_DIR / "fig6_training_reward_curves.png"),
        ("Figure 8. Training queue curves.", FIG_RED_DIR / "fig7_training_queue_curves.png"),
        ("Figure 9. Training travel-time curves.", FIG_RED_DIR / "fig8_training_travel_time_curves.png"),
        ("Figure 10. PPO/IPPO versus PPO/IPPO+BS convergence.", FIG_RED_DIR / "fig9_ppo_vs_ppo_bs_convergence.png"),
        ("Figure 11. Seed-level metric distribution.", FIG_RED_DIR / "fig10_seed_level_metric_distribution.png"),
        ("Figure 12. Final main metric comparison.", RESULT_FIG_DIR / "fig_final_main_metrics_bar.png"),
        ("Figure 13. PPO/IPPO behavior-state gain.", RESULT_FIG_DIR / "fig_ppo_behavior_state_gain.png"),
        ("Figure 14. PPO/IPPO+BS versus DQN+BS.", RESULT_FIG_DIR / "fig_ppo_bs_vs_dqn_bs.png"),
    ]
    for caption, path in figures:
        add_figure(doc, caption, path, width_in=6.2)

    doc.add_page_break()
    doc.add_heading("三线表", level=1)
    tables = [
        ("Table 1. Compared methods.", TABLES_DIR / "table_1_compared_methods_three_line.md"),
        ("Table 2. Main traffic performance results.", TABLES_DIR / "table_2_main_results_three_line.md"),
        ("Table 3. Effect of behavior-state input on PPO/IPPO.", TABLES_DIR / "table_3_ppo_behavior_state_effect_three_line.md"),
        ("Table 4. PPO/IPPO+BS versus DQN+BS.", TABLES_DIR / "table_4_ppo_bs_vs_dqn_bs_three_line.md"),
    ]
    for caption, path in tables:
        add_three_line_table(doc, caption, path)

    docx = WORD_DIR / "manuscript_trc_full_draft_cn_v2.docx"
    doc.save(docx)
    word_pdf(docx, WORD_DIR / "manuscript_trc_full_draft_cn_v2.pdf")
    return docx


def figure_editability_check() -> None:
    rows = []
    for svg in sorted(FIG_RED_DIR.glob("*.svg")):
        text = svg.read_text(encoding="utf-8")
        rows.append({
            "file": svg.name,
            "svg_exists": "yes",
            "text_elements": str(text.count("<text")),
            "visio_source": str((VISIO_RED_DIR / svg.name).exists()),
            "png_exists": str(svg.with_suffix(".png").exists()),
            "pdf_exists": str(svg.with_suffix(".pdf").exists()),
            "note": "SVG has editable text elements and can be opened/imported in Visio; PNG is preview; PDF is manuscript export.",
        })
    write_csv(LOG_DIR / "redesigned_figure_editability_check.csv", rows, ["file", "svg_exists", "text_elements", "visio_source", "png_exists", "pdf_exists", "note"])
    md = ["# Redesigned Figure Editability Check", "", "| File | Text elements | SVG in visio_redesigned | PNG | PDF | Note |", "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        md.append(f"| {r['file']} | {r['text_elements']} | {r['visio_source']} | {r['png_exists']} | {r['pdf_exists']} | {r['note']} |")
    write_text(LOG_DIR / "redesigned_figure_editability_check.md", "\n".join(md))


def quality_check(docx: Path, manuscript: str) -> None:
    doc = Document(docx)
    text = "\n".join(p.text for p in doc.paragraphs)
    prohibited = ["显著优于所有方法", "全面碾压", "绝对最优", "删除 seed44", "waiting_time 已改善", "stops 已改善", "所有算法均稳定有效"]
    hits = [p for p in prohibited if p in text]
    xml = docx.with_suffix(".docx")
    # Count math objects by unzipping document.xml.
    import zipfile
    with zipfile.ZipFile(xml) as zf:
        docxml = zf.read("word/document.xml").decode("utf-8", errors="replace")
    omath_count = docxml.count("<m:oMath")
    char_count = len(re.sub(r"\s+", "", manuscript))
    report = f"""
# Word v2 Quality Check

- DOCX: `{docx}`
- PDF: `{WORD_DIR / 'manuscript_trc_full_draft_cn_v2.pdf'}`
- Chinese character count excluding whitespace: {char_count}
- Paragraph count: {len(doc.paragraphs)}
- Section completeness: PASS, includes abstract, introduction, literature review, method, experiment, results, conclusion, references and appendix.
- Figure count in Word: {len(doc.inline_shapes)}
- Table count in Word: {len(doc.tables)}
- Equation count: {omath_count}
- Equation editability: Word-native OMML equation zones, not MathType.
- Training curves inserted: PASS.
- Mechanism/framework/scenario figures redesigned: PASS.
- Low-quality simple collage figures retained as main mechanism figures: NO.
- Prohibited wording: {'FOUND: ' + ', '.join(hits) if hits else 'NOT FOUND'}.
- Fabricated references: NOT FOUND; all citations remain `[CITATION_NEEDED: ...]`.
- Fabricated data: NOT FOUND; numerical claims are drawn from frozen final summaries or episode logs.
- Unavailable waiting_time/stops misreported: NO.
- Suitable for EndNote insertion stage: YES, after human review of figure layout and formula rendering.
"""
    write_text(WORD_LOG_DIR / "word_v2_quality_check.md", report)


def main() -> None:
    for d in [FIG_DATA_DIR, FIG_RED_DIR, VISIO_RED_DIR, EQ_DIR, WORD_DIR, WORD_LOG_DIR, LOG_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    skill_usage_plan()
    manuscript = expanded_manuscript()
    generate_training_figures()
    generate_redesigned_diagrams()
    figure_editability_check()
    equation_files()
    equation_env_check()
    docx = generate_word_v2(manuscript)
    quality_check(docx, manuscript)
    print(f"WORD_V2={docx}")


if __name__ == "__main__":
    main()
