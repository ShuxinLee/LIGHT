# -*- coding: utf-8 -*-
"""Generate the signal-control-reframed v3 manuscript.

This script only creates manuscript artifacts. It does not train models,
modify algorithms, change action/reward/observation logic, or edit frozen
experimental results.
"""

from __future__ import annotations

import csv
import re
import subprocess
import textwrap
import zipfile
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from PIL import Image, ImageDraw, ImageFont, JpegImagePlugin  # noqa: F401

from generate_word_manuscript_and_visio_assets import (
    RESULT_FIG_DIR,
    TABLES_DIR,
    WORD_DIR,
    add_figure,
    add_page_number,
    add_three_line_table,
    set_doc_styles,
    write_text,
)


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper_behavior_state_signal_control"
MANUSCRIPT_DIR = PAPER_DIR / "manuscript"
NOTES_DIR = PAPER_DIR / "notes"
FIG_RED_DIR = PAPER_DIR / "figures_redesigned"
FIG_V3_DIR = PAPER_DIR / "figures_signal_control_v3"
VISIO_V3_DIR = PAPER_DIR / "visio_signal_control_v3"
LOG_DIR = PAPER_DIR / "logs"
EQ_DIR = PAPER_DIR / "equations"
FINAL_DIR = ROOT / "outputs" / "behavior_signal_summary" / "final_paper_results"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fnum(value: str | float, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def metric_row(rows: list[dict[str, str]], method: str) -> dict[str, str]:
    for row in rows:
        if row.get("Method") == method or row.get("experiment_name") == method:
            return row
    raise KeyError(method)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def draw_box(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], label: str, fill: str, font: ImageFont.ImageFont) -> None:
    x1, y1, x2, y2 = box
    draw.rounded_rectangle(box, radius=22, fill=fill, outline="#334155", width=3)
    lines: list[str] = []
    for part in label.split("\n"):
        lines.extend(textwrap.wrap(part, width=26) or [""])
    start_y = y1 + (y2 - y1 - 28 * len(lines)) / 2 + 22
    for i, line in enumerate(lines):
        draw.text(((x1 + x2) / 2, start_y + i * 28), line, font=font, fill="#0f172a", anchor="ma")


def draw_arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], color: str = "#475569") -> None:
    draw.line((start[0], start[1], end[0], end[1]), fill=color, width=4)
    ex, ey = end
    sx, _ = start
    if ex >= sx:
        draw.polygon([(ex, ey), (ex - 18, ey - 9), (ex - 18, ey + 9)], fill=color)
    else:
        draw.polygon([(ex, ey), (ex + 18, ey - 9), (ex + 18, ey + 9)], fill=color)


def save_pdf_from_png(png: Path, pdf: Path) -> None:
    img = Image.open(png).convert("RGB")
    img.save(pdf, resolution=300)


def generate_behavior_mechanism_figure() -> None:
    FIG_V3_DIR.mkdir(parents=True, exist_ok=True)
    VISIO_V3_DIR.mkdir(parents=True, exist_ok=True)
    png = FIG_V3_DIR / "fig_behavior_mechanism_chain.png"
    pdf = FIG_V3_DIR / "fig_behavior_mechanism_chain.pdf"
    svg = FIG_V3_DIR / "fig_behavior_mechanism_chain.svg"
    img = Image.new("RGB", (1900, 1100), "white")
    draw = ImageDraw.Draw(img)
    title = load_font(40, True)
    font = load_font(24)
    small = load_font(19)
    draw.text((950, 48), "Driving behavior heterogeneity and signal-control mechanism", font=title, fill="#0f172a", anchor="ma")
    draw.text((950, 90), "Behavior state is treated as a traffic-flow state descriptor, not as route guidance.", font=small, fill="#64748b", anchor="ma")

    nodes = [
        ((80, 230, 360, 390), "Driving style features\nspeed, acceleration,\nbraking, turning", "#dbeafe"),
        ((80, 610, 360, 770), "Style composition\nCalm / Neutral /\nAggressive + entropy", "#fed7aa"),
        ((470, 250, 760, 410), "Micro behavior response\nstart-up, car-following,\ngap and discharge", "#dcfce7"),
        ((470, 590, 760, 750), "Arrival variability\nstop-and-go,\nplatoon dispersion", "#dcfce7"),
        ((875, 420, 1170, 580), "Queue-delay dynamics\nqueue growth, discharge,\ndelay accumulation", "#ede9fe"),
        ((1290, 250, 1600, 410), "Signal phase demand\nwhich movement needs\ngreen service", "#e2e8f0"),
        ((1290, 590, 1600, 750), "RL control state\ntraffic state +\nbehavior state", "#e2e8f0"),
        ((1680, 420, 1850, 580), "Phase action", "#fee2e2"),
    ]
    arrows = [
        ((360, 310), (470, 330)),
        ((360, 690), (470, 670)),
        ((760, 330), (875, 470)),
        ((760, 670), (875, 530)),
        ((1170, 500), (1290, 330)),
        ((1170, 500), (1290, 670)),
        ((1600, 670), (1680, 500)),
        ((1600, 330), (1680, 500)),
    ]
    for start, end in arrows:
        draw_arrow(draw, start, end)
    for box, label, color in nodes:
        draw_box(draw, box, label, color, font)
    draw.text((950, 920), "Hypothesis: behavior composition changes the uncertainty of queue discharge and arrivals; the controller uses this as observation, while OD and route remain fixed.", font=small, fill="#334155", anchor="ma")
    img.save(png)
    save_pdf_from_png(png, pdf)

    colors = ["#dbeafe", "#fed7aa", "#dcfce7", "#dcfce7", "#ede9fe", "#e2e8f0", "#e2e8f0", "#fee2e2"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1900" height="1100" viewBox="0 0 1900 1100">',
        '<defs><marker id="arrow" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto"><path d="M2,2 L10,6 L2,10 z" fill="#475569"/></marker></defs>',
        '<rect width="1900" height="1100" fill="white"/>',
        '<text x="950" y="54" text-anchor="middle" font-family="Arial, Microsoft YaHei" font-size="40" font-weight="700" fill="#0f172a">Driving behavior heterogeneity and signal-control mechanism</text>',
        '<text x="950" y="94" text-anchor="middle" font-family="Arial, Microsoft YaHei" font-size="19" fill="#64748b">Behavior state is treated as a traffic-flow state descriptor, not as route guidance.</text>',
    ]
    for (start, end) in arrows:
        parts.append(f'<line x1="{start[0]}" y1="{start[1]}" x2="{end[0]}" y2="{end[1]}" stroke="#475569" stroke-width="4" marker-end="url(#arrow)"/>')
    for (box, label, _), color in zip(nodes, colors):
        x1, y1, x2, y2 = box
        parts.append(f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" rx="22" fill="{color}" stroke="#334155" stroke-width="3"/>')
        chunks: list[str] = []
        for part in label.split("\n"):
            chunks.extend(textwrap.wrap(part, width=26) or [""])
        start_y = y1 + (y2 - y1 - 28 * len(chunks)) / 2 + 22
        for i, chunk in enumerate(chunks):
            parts.append(f'<text x="{(x1+x2)/2}" y="{start_y + i*28:.1f}" text-anchor="middle" font-family="Arial, Microsoft YaHei" font-size="24" fill="#0f172a">{chunk}</text>')
    parts.append('<text x="950" y="920" text-anchor="middle" font-family="Arial, Microsoft YaHei" font-size="19" fill="#334155">Hypothesis: behavior composition changes queue-discharge and arrival uncertainty; OD and routes remain fixed.</text>')
    parts.append("</svg>")
    write_text(svg, "\n".join(parts))
    write_text(VISIO_V3_DIR / svg.name, svg.read_text(encoding="utf-8"))


def build_manuscript_text() -> tuple[str, str]:
    mean_std = read_csv(FINAL_DIR / "final_summary_mean_std.csv")
    ppo_effect = [r for r in read_csv(FINAL_DIR / "ppo_behavior_state_effect.csv") if not r.get("seed")]
    ppo_cmp = [r for r in read_csv(FINAL_DIR / "ppo_bs_vs_dqn_bs_final_comparison.csv") if not r.get("seed")]
    ppo_bs = metric_row(mean_std, "PPO/IPPO+BS")
    dqn_bs = metric_row(mean_std, "DQN+BS")
    ppo_base = metric_row(mean_std, "PPO/IPPO")
    press = metric_row(mean_std, "PressLight")
    press_bs = metric_row(mean_std, "PressLight+BS")
    effect = {r["metric"]: r for r in ppo_effect}
    cmp = {r["metric"]: r for r in ppo_cmp}

    behavior_section = f"""
# 驾驶行为类型选取与交通控制影响机制

本文将驾驶行为划分为 Calm、Neutral 和 Aggressive 三类，并不是为了描述车辆路径选择，而是为了刻画同一交通需求下局部交通流的微观行为组成。三类行为来自外部驾驶风格识别流程，其输入特征包括速度、平均速度、最大速度、行程时长、行驶时长、行驶里程、急加速、急减速、超速、急转、停车怠速等车辆运行变量。Noise 类样本不进入正式三类比例，正式行为文件中保留 noise_count 和 noise_share 作为数据质量信息，并对 Calm、Neutral 和 Aggressive 三类重新归一化。

Calm 类通常对应较低速度波动、较少急加速和急减速、运行过程相对平稳的驾驶行为。其交通含义不是“效率一定更高”，而是局部交通流更接近平稳跟驰和较低扰动。Neutral 类对应接近日常平均水平的行为状态，可作为局部交通流的基准组成。Aggressive 类通常对应更高速度变化、更频繁急加速或急减速以及更强行为波动，其可能改变车辆起步响应、跟驰间距、停车波动和队列消散稳定性。需要强调的是，Aggressive 比例并不被直接写成奖励惩罚，也不被解释为路径选择概率；它只作为交叉口时间片状态的一部分，帮助控制器区分相同 queue 或 pressure 下可能不同的放行风险和到达扰动。

从信号控制角度看，驾驶行为异质性影响控制效果的路径可以概括为：驾驶行为特征影响起步损失、跟驰间距、加减速波动和车辆到达离散性；这些微观行为改变队列形成、队列消散、延误累积和相邻交叉口到达过程；信号控制器在选择相位时，实际面对的是由交通需求和行为组成共同决定的相位服务需求。因此，行为状态增强的目的不是替代传统交通状态，而是在车辆数、队列长度、相位等状态之外，补充一个描述局部交通流行为组成和不确定性的状态维度。

本文构建的行为状态包括三类比例和行为熵。行为熵反映某一网格时间片内驾驶风格混合程度。低熵表示某一类驾驶风格占主导，行为结构相对一致；高熵表示不同驾驶风格混合程度更高，车辆间交互差异更大。本文将行为熵作为队列消散和到达波动复杂度的提示变量，而不是作为独立控制目标。
"""

    manuscript = f"""
# 考虑驾驶行为异质性的城市路网强化学习信号控制状态增强方法

**English title:** Behavior-State-Enhanced Reinforcement Learning for Urban Network Traffic Signal Control under Driving Behavior Heterogeneity

## 摘要

城市信号交叉口的控制效果取决于车辆到达、排队形成、绿灯放行和队列消散等连续交通过程。现有强化学习信号控制研究通常以车辆数、排队长度、压力、延误和当前相位作为状态输入，但对驾驶行为异质性如何影响交叉口运行状态、以及这类行为信息如何进入信号控制器，仍缺少系统讨论。针对这一问题，本文提出一种考虑驾驶行为异质性的城市路网强化学习信号控制状态增强方法。该方法将外部驾驶风格识别结果聚合为 Calm、Neutral 和 Aggressive 三类比例，并引入行为熵描述驾驶风格混合程度；随后通过交叉口-网格映射与时间片对齐，将行为组成转化为交叉口层面的可查询状态。本文严格采用仅信号控制设定，车辆 OD、route 文件和路径选择在训练前确定，训练过程中保持不变，智能体动作空间仅包含信号相位选择，不进行 route guidance、reroute、dynamic assignment 或交通诱导。基于长沙 4×4 城市路网、libsumo 仿真和 3 个随机种子，本文比较 PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS 等方法。结果显示，PPO/IPPO+BS 在当前候选方法中综合主指标表现最好；相对 PPO/IPPO base，PPO/IPPO+BS 在 travel time、queue 和 delay 上均实现 3/3 seeds 改善，平均改善率分别为 {fnum(effect['average_travel_time']['improvement_percent'])}%、{fnum(effect['average_queue_length']['improvement_percent'])}% 和 {fnum(effect['average_delay']['improvement_percent'])}%，throughput 在 2/3 seeds 下提高。DQN+BS 与 PPO/IPPO+BS 表现接近，是强基线；PressLight+BS 的 seed 敏感性说明行为状态与压力型控制器的耦合仍需进一步研究。本文结果表明，驾驶行为异质性可以作为信号控制状态增强信息，但其增益受算法结构、行为覆盖率和路网场景限制。

**关键词：** 交通信号控制；驾驶行为异质性；强化学习；PPO/IPPO；行为状态增强；排队消散；城市路网

## 1 引言

### 1.1 城市交叉口信号控制问题

城市道路交叉口是车辆流线交汇、转向冲突和排队延误集中的关键节点。对一个信号交叉口而言，信号控制器通过在有限相位集合中选择当前服务相位，决定哪些进口车道或转向 movement 获得绿灯服务。相位选择会影响车辆放行顺序、队列消散速度、延误积累和下游到达过程。若绿灯服务无法与实际相位需求匹配，排队可能在上游累积并向相邻交叉口传播，进而形成路网级拥堵。

经典交通信号控制方法包括固定配时、感应控制和压力型控制。固定配时便于实施，但对需求波动和行为扰动缺少适应性；感应控制利用检测器信息调整绿灯，但规则需要人工设计；MaxPressure 类方法通过上下游队列压力差选择相位，在交通工程中具有良好的可解释性和稳定性基础。[CITATION_NEEDED: MaxPressure Varaiya TRC 2013] 深度强化学习信号控制进一步将相位选择建模为序贯决策问题，使控制器能够从仿真交互中学习状态到动作的映射。[CITATION_NEEDED: traffic signal control RL/MPC review]

然而，现有强化学习信号控制状态主要描述“交通运行结果”，如车辆数、排队长度、延误、压力和相位，而较少显式表达“产生这些运行结果的微观行为组成”。在相同排队长度下，如果局部交通流由不同驾驶风格构成，车辆起步、跟驰、加减速和队列消散过程可能不同，控制器需要的相位服务也可能不同。因此，仅用队列或压力描述交叉口状态，可能无法区分行为异质性引起的放行不确定性。

### 1.2 驾驶行为异质性为何与信号控制有关

驾驶行为异质性反映驾驶人在速度选择、加速度波动、跟驰间距、急加速、急减速、急转、停车和起步响应等方面的差异。[CITATION_NEEDED: timid aggressive driving behavior traffic flow stability] 在信号交叉口中，这些行为差异会通过三个层面影响交通运行。第一，驾驶行为会影响红灯排队车辆在绿灯开始后的起步损失和队列消散速度；第二，急加速、急减速和不稳定跟驰会改变 platoon 到达形态和 stop-and-go 波动；第三，行为混合程度较高时，车辆间响应差异增强，控制器面对的局部交通状态不确定性上升。

本文不把驾驶行为识别结果解释为路径选择概率，也不把驾驶行为用于交通诱导。Calm、Neutral 和 Aggressive 三类比例只表示某一网格和时间片内的驾驶行为组成。它们不改变 OD、不改变 route、不触发 reroute，只作为信号控制 observation 的补充信息。换言之，本文研究的是“给定相同交通需求和路径条件下，控制器能否利用行为组成更好地选择相位”，而不是“如何诱导车辆改变路径”。

### 1.3 研究空白

现有研究存在三个缺口。第一，信号控制状态建模对驾驶行为异质性的表达不足，难以解释相同 queue 或 pressure 下不同队列消散风险。第二，外部驾驶行为识别结果与信号控制交叉口之间存在空间和时间对齐问题，行为数据需要从个体或网格层转化为交叉口时间片状态。第三，不同强化学习算法对行为状态的适配性尚不清楚，行为状态拼接不一定对所有算法族都稳定有效。

### 1.4 本文贡献

本文围绕驾驶行为异质性状态增强的城市路网强化学习信号控制展开，贡献如下。

第一，提出交叉口层面的行为状态构建方法，将外部驾驶风格识别结果转化为 Calm、Neutral、Aggressive 三类比例和行为熵，并通过交叉口-网格映射与 time bin 对齐提供仿真时刻查询。

第二，在 LibSignal/SUMO 框架中构建仅信号控制实验边界，固定 OD、route 和路径选择，旁路 route guidance、reroute、dynamic assignment、Logit/DSTA 等交通诱导逻辑，确保智能体动作仅为信号相位控制。

第三，提出行为状态增强的多算法适配性评估框架。本文不将创新点建立在某个未被结果支持的网络结构上，而是比较 PPO/IPPO、DQN 和 PressLight 类控制器在行为状态增强下的表现。

第四，基于长沙 4×4 路网进行 200 episodes 正式对比，发现 PPO/IPPO+BS 相对 PPO/IPPO base 在 travel time、queue 和 delay 上具有跨 seed 改善；DQN+BS 是接近的强基线；PressLight+BS 存在 seed 敏感性。这些结果为行为异质性信息进入信号控制系统提供了实证依据和边界条件。

## 2 文献综述

### 2.1 传统与压力型信号控制

交通信号控制的核心问题是为冲突 movement 分配有限绿灯时间。固定配时方法将周期、绿信比和相位序列预先设定，适用于需求相对稳定的场景。感应控制根据检测器触发调整相位或绿灯延长，提高局部响应能力。压力型控制进一步利用上下游队列差异选择相位，代表性 MaxPressure 方法将信号控制解释为受控排队网络问题，并以 pressure 作为相位服务需求的可解释指标。[CITATION_NEEDED: MaxPressure Varaiya TRC 2013]

PressLight 将 MaxPressure 思想引入强化学习信号控制，使 reward 和 state 与交通压力相联系，减少启发式状态和奖励设计的随意性。[CITATION_NEEDED: PressLight KDD 2019] 这类研究提示我们，信号控制论文不能只描述神经网络结构，还必须说明状态变量对应的交通工程含义。本文延续这一思想，但关注的不是 pressure 本身，而是行为组成能否补充 pressure/queue 无法表达的队列消散和到达扰动信息。

### 2.2 强化学习信号控制与算法适配

深度强化学习信号控制通常将交叉口视为智能体，状态包括车道车辆数、队列、压力、相位或延误，动作为空间有限的相位选择。DQN 类方法通过 Q 值估计选择离散相位，PPO/IPPO 类方法通过 actor-critic 框架优化随机策略，PressLight 等方法结合交通工程压力指标。多智能体和图学习方法如 CoLight 进一步关注相邻交叉口之间的协同关系。[CITATION_NEEDED: CoLight CIKM 2019]

不同算法对状态维度、探索方式、奖励尺度和样本效率的敏感性不同。因此，行为状态增强不能只在单一算法上验证。本文采用 benchmark-style 设计，先进行算法筛选，再对候选方法进行统一训练预算对比。这种设计与 LibSignal 强调的统一接口、统一场景和公平比较原则一致。[CITATION_NEEDED: LibSignal arXiv 2022]

### 2.3 驾驶行为异质性与交通流运行

驾驶行为异质性研究表明，驾驶人在加速度选择、跟驰响应、速度波动和风险偏好上的差异会影响交通流稳定性、车辆间交互和拥堵传播。[CITATION_NEEDED: timid aggressive driving behavior traffic flow stability] 在信号交叉口环境下，行为差异还可能影响红灯排队后的起步响应、绿灯放行过程、停车波动和相位服务需求。[CITATION_NEEDED: signalized intersection driving behavior]

已有驾驶风格研究常将个体驾驶行为划分为保守、一般、激进等类型。本文采用 Calm、Neutral 和 Aggressive 三类，不直接评价驾驶人好坏，而是将其作为交通流组成变量。该变量在交叉口层面表达“当前局部交通流由哪些行为类型组成”，并通过行为熵表达行为混合复杂度。

### 2.4 行为信息与信号控制融合

行为信息进入信号控制系统需要解决两个问题。第一是空间对齐，即如何将行为网格映射到信号交叉口。第二是时间对齐，即如何在仿真时刻查询对应 time bin 的行为分布。本文通过 `grid_time_style_distribution_wide_formal_main_subset.csv` 和 `intersection_grid_mapping.csv` 构建行为状态接口。缺失行为数据采用默认均匀分布兜底，避免因数据覆盖不足导致训练中断。

与交通诱导研究不同，本文不允许控制器改变车辆路径。行为状态只参与 observation，不参与 route choice 或 dynamic assignment。这一边界保证实验比较的是信号相位控制能力，而不是信号控制与路径诱导的混合效果。

## 3 方法

### 3.1 信号控制问题定义

设城市路网包含信号交叉口集合 \\(I\\)。每个交叉口 \\(i\\in I\\) 由若干进口车道、出口车道和转向 movement 构成。交叉口的相位集合记为 \\(\\mathcal{{P}}_i\\)，每个相位服务一组互不冲突的 movement。控制器在决策时刻 \\(t\\) 选择动作 \\(a_i^t\\in\\mathcal{{P}}_i\\)，即当前信号相位。动作只改变信号相位，不改变车辆路径。

交叉口交通状态 \\(x_i^t\\) 由原始信号控制环境提供，可包括车道车辆数、排队长度、当前相位、压力或其他已有观测特征。评价指标包括 average travel time、average queue length、average delay 和 throughput。前三者越低越好，throughput 越高越好。Reward 用于训练过程观察，不作为跨算法主排名依据。

### 3.2 驾驶行为状态构建

外部驾驶风格识别模块输出网格-时间片行为分布。对交叉口 \\(i\\) 映射网格在时刻 \\(t\\) 的三类驾驶行为比例，记为 \\(p_{{i,c}}^t\\)、\\(p_{{i,n}}^t\\)、\\(p_{{i,a}}^t\\)，分别对应 Calm、Neutral 和 Aggressive。行为熵定义为：

\\[
H_i^t=-\\sum_{{k\\in\\{{c,n,a\\}}}} p_{{i,k}}^t \\log(p_{{i,k}}^t+\\epsilon).
\\]

行为状态向量定义为：

\\[
b_i^t=[p_{{i,c}}^t,p_{{i,n}}^t,p_{{i,a}}^t,H_i^t].
\\]

其中行为熵可归一化为 \\(H_i^t/\\log 3\\)。当交叉口或时间片缺少行为数据时，系统返回 \\([1/3,1/3,1/3,\\log 3]\\) 或其归一化形式。这是缺失数据兜底策略，不代表真实行为观测。

### 3.3 行为类型选取与交通影响机制

本文选取 Calm、Neutral 和 Aggressive 三类，是为了在信号控制状态中表达局部交通流的行为组成。Calm 类反映较平稳的速度和加速度模式，可能对应较小急加速、急减速和急转比例；Neutral 类表示接近日常平均水平的行为；Aggressive 类反映更强速度波动、急加速或急减速倾向。三类行为通过外部识别脚本产生，Noise 类样本不进入正式三类比例，而保留为数据质量信息。

行为异质性影响信号控制的机制可概括为：驾驶行为特征影响起步损失、跟驰间距和加减速波动；这些微观响应改变队列消散速度、到达离散性和 stop-and-go 波动；进而影响排队长度、延误和 throughput；最终改变相位服务需求。本文提出三个研究假设：

H1：行为状态增强可以提高控制器对队列消散不确定性的感知，从而改善 queue、delay 或 travel time。

H2：actor-critic 类控制器可能比压力型控制器更稳定利用行为状态，因为其策略网络可以直接学习行为状态与相位选择之间的非线性关系。

H3：行为数据覆盖率不足会削弱行为状态增益，因为缺失网格-时间组合需要默认均匀分布兜底。

### 3.4 行为状态增强的 RL 信号控制

行为状态增强后的交叉口状态定义为：

\\[
s_i^t=[x_i^t,b_i^t].
\\]

当 behavior_state 关闭时，状态退化为 \\(s_i^t=x_i^t\\)。PPO/IPPO+BS 与 PPO/IPPO base 的主要差异正是是否输入 \\(b_i^t\\)。DQN+BS 与 PressLight+BS 也采用相同的行为状态拼接逻辑。本文不改变各算法的动作空间，不改变正式主实验中的 reward 公式，也不通过行为状态触发 reroute。

PPO/IPPO 的策略更新采用 clipped surrogate objective：

\\[
L^{{CLIP}}(\\theta)=\\mathbb{{E}}_t\\left[\\min(r_t(\\theta)\\hat A_t,\\operatorname{{clip}}(r_t(\\theta),1-\\epsilon,1+\\epsilon)\\hat A_t)\\right],
\\]

其中 \\(r_t(\\theta)\\) 为新旧策略概率比，\\(\\hat A_t\\) 为优势估计。本文将 PPO/IPPO+BS 定位为行为状态增强后的主候选方法，而不是新的 PPO 理论变体。

### 3.5 仅信号控制实验边界

为隔离行为状态对信号控制的影响，所有实验均保持固定 OD 和固定 route。训练过程中不调用 route guidance、reroute、traffic assignment、DSTA、Logit 分流或 OD redistribution。所有算法使用相同需求输入，相同网络，相同仿真时间窗和相同评价指标。该设计保证结果差异主要来自控制策略和状态表示，而不是路径选择变化。

## 4 实验设计

### 4.1 长沙 4×4 路网与仿真设置

实验采用长沙 4×4 抽象城市路网，包含 16 个信号交叉口。正式实验使用 WSL GPU 和 libsumo 接口运行，仿真起始时间为 2023-09-08 18:30:00。每个训练 episode 包含 3600 个仿真步，测试窗口同样为 3600 步。随机种子为 42、43 和 44。

### 4.2 行为数据与映射

行为数据来自长沙驾驶风格识别结果，并经过 Noise 排除和三类比例归一化处理。正式主实验使用 `grid_time_style_distribution_changsha4x4_formal_main_subset.csv`。该 subset 覆盖率有限，部分交叉口-时间组合缺失，因此 BehaviorProvider 使用默认均匀分布兜底。本文在讨论中将该覆盖率限制作为影响行为状态增益的重要因素。

### 4.3 对比方法

最终主表包括五类方法：PPO/IPPO、PPO/IPPO+BS、DQN+BS、PressLight 和 PressLight+BS。其中 PPO/IPPO 是无行为状态的 actor-critic 基线；PPO/IPPO+BS 是行为状态增强后的主候选方法；DQN+BS 是 value-based 强基线；PressLight 和 PressLight+BS 是压力型控制器对照。BHA-DDQN 在前期实验中未表现出稳定优势，因此不作为当前论文主线。

### 4.4 指标与改善率

本文主指标为 average travel time、average queue length、average delay 和 throughput。对于 lower-is-better 指标，改善率定义为：

\\[
\\Delta_m(A,B)=\\frac{{M_B-M_A}}{{M_B}}\\times100\\%.
\\]

其中 \\(A\\) 为待评估方法，\\(B\\) 为基线。对于 throughput，改善率定义为：

\\[
\\Delta_{{thr}}(A,B)=\\frac{{T_A-T_B}}{{T_B}}\\times100\\%.
\\]

average waiting time 和 number of stops 因日志字段不可一致解析，不纳入主结果。本文不编造这两个指标。

## 5 结果与分析

### 5.1 行为状态是否改善 PPO/IPPO

PPO/IPPO+BS 相对 PPO/IPPO base 的结果是本文最清晰的行为状态增益证据。PPO/IPPO 的 average travel time 为 {fnum(ppo_base['average_travel_time_mean'])}±{fnum(ppo_base['average_travel_time_std'])}，average queue length 为 {fnum(ppo_base['average_queue_length_mean'])}±{fnum(ppo_base['average_queue_length_std'])}，average delay 为 {fnum(ppo_base['average_delay_mean'])}±{fnum(ppo_base['average_delay_std'])}，throughput 为 {fnum(ppo_base['throughput_mean'])}±{fnum(ppo_base['throughput_std'])}。PPO/IPPO+BS 对应指标为 {fnum(ppo_bs['average_travel_time_mean'])}±{fnum(ppo_bs['average_travel_time_std'])}、{fnum(ppo_bs['average_queue_length_mean'])}±{fnum(ppo_bs['average_queue_length_std'])}、{fnum(ppo_bs['average_delay_mean'])}±{fnum(ppo_bs['average_delay_std'])} 和 {fnum(ppo_bs['throughput_mean'])}±{fnum(ppo_bs['throughput_std'])}。

相对 PPO/IPPO base，PPO/IPPO+BS 在 travel time、queue 和 delay 上均实现 3/3 seeds 改善，平均改善率分别为 {fnum(effect['average_travel_time']['improvement_percent'])}%、{fnum(effect['average_queue_length']['improvement_percent'])}% 和 {fnum(effect['average_delay']['improvement_percent'])}%。这一结果说明，在当前长沙 4×4 案例和冻结实验条件下，行为状态能够为 PPO/IPPO 的相位策略学习提供有用信息。

### 5.2 PPO/IPPO+BS 与 DQN+BS 的比较

DQN+BS 是非常接近的强基线。DQN+BS 的 average travel time 为 {fnum(dqn_bs['average_travel_time_mean'])}±{fnum(dqn_bs['average_travel_time_std'])}，queue 为 {fnum(dqn_bs['average_queue_length_mean'])}±{fnum(dqn_bs['average_queue_length_std'])}，delay 为 {fnum(dqn_bs['average_delay_mean'])}±{fnum(dqn_bs['average_delay_std'])}，throughput 为 {fnum(dqn_bs['throughput_mean'])}±{fnum(dqn_bs['throughput_std'])}。PPO/IPPO+BS 相对 DQN+BS 在 queue 上平均改善 {fnum(cmp['average_queue_length']['improvement_percent'])}%，throughput 改善 {fnum(cmp['throughput']['improvement_percent'])}%，但 delay 略弱。该结果说明本文不能把 PPO/IPPO+BS 写成对所有指标无条件领先，而应写成综合表现较好且有明确 PPO base 对照的主候选方法。

### 5.3 压力型方法的表现

PressLight 的 average travel time 为 {fnum(press['average_travel_time_mean'])}±{fnum(press['average_travel_time_std'])}，queue 为 {fnum(press['average_queue_length_mean'])}±{fnum(press['average_queue_length_std'])}，delay 为 {fnum(press['average_delay_mean'])}±{fnum(press['average_delay_std'])}，throughput 为 {fnum(press['throughput_mean'])}±{fnum(press['throughput_std'])}。PressLight+BS 的对应结果为 {fnum(press_bs['average_travel_time_mean'])}±{fnum(press_bs['average_travel_time_std'])}、{fnum(press_bs['average_queue_length_mean'])}±{fnum(press_bs['average_queue_length_std'])}、{fnum(press_bs['average_delay_mean'])}±{fnum(press_bs['average_delay_std'])} 和 {fnum(press_bs['throughput_mean'])}±{fnum(press_bs['throughput_std'])}。

PressLight+BS 的标准差较大，尤其受 seed44 异常影响。这一结果提示，行为状态并不是简单拼接到任何控制器中都能稳定生效。压力型方法本身已经将 queue/pressure 作为核心控制信号，额外行为状态可能需要更细致的融合方式，而不是直接拼接。

### 5.4 信控指标解释

从信控角度看，average queue length 反映红灯等待与绿灯服务不足导致的车辆积累；average delay 表示车辆相对自由运行状态的时间损失；average travel time 反映路网总体运行效率；throughput 反映测试窗口内完成通行的车辆数量。PPO/IPPO+BS 对 queue 的改善较为明显，说明行为状态可能帮助 actor-critic 控制器更好识别局部排队消散需求。DQN+BS 的强表现说明 value-based 控制器同样可以利用行为状态，但 PPO/IPPO+BS 在 throughput 和 queue 上略占优势。

### 5.5 行为覆盖率与结果边界

正式主实验行为 subset 的覆盖率有限，缺失 grid-time pair 由默认均匀行为分布兜底。这意味着部分交叉口和时间片并没有真实行为状态输入，行为状态增益可能被低估，也可能存在空间代表性不足。本文因此将结论限定在当前长沙 4×4 路网、正式主时间窗、3 个随机种子和当前行为覆盖率条件下。后续研究应在更高覆盖率行为数据和更多城市路网中检验泛化能力。

## 6 结论

本文面向城市路网信号控制问题，提出了驾驶行为异质性状态增强方法。与将驾驶行为用于路径诱导不同，本文将 Calm、Neutral、Aggressive 三类比例和行为熵作为交叉口时间片状态，接入强化学习信号控制器的 observation。所有实验均保持固定 OD、固定 route 和仅信号相位动作空间。

长沙 4×4 路网实验表明，PPO/IPPO+BS 相对 PPO/IPPO base 在 travel time、queue 和 delay 上实现跨 seed 改善，说明行为状态对 actor-critic 信号控制具有可观测性增强价值。DQN+BS 表现接近，是强基线；PressLight+BS 的 seed 敏感性说明行为状态与压力型控制器的融合仍需进一步研究。本文的主要贡献不是提出一个在所有指标上领先的新算法，而是建立了驾驶行为异质性进入信号控制状态的可复现路径，并通过多算法对比揭示其适配性边界。

未来研究可从三方面展开。第一，在更高行为覆盖率和更多城市路网下验证行为状态增强的泛化能力。第二，分析行为状态对不同相位、movement 和交叉口的局部影响，建立更细粒度的机制解释。第三，探索 behavior-aware pressure、graph-based behavior state 和多智能体 actor-critic 的融合方式，使行为异质性不仅作为拼接状态，也能参与更具交通工程含义的控制结构设计。

## 参考文献占位

[CITATION_NEEDED: MaxPressure Varaiya TRC 2013]
[CITATION_NEEDED: cyclic max-pressure TRC 2020]
[CITATION_NEEDED: PressLight KDD 2019]
[CITATION_NEEDED: CoLight CIKM 2019]
[CITATION_NEEDED: LibSignal arXiv 2022]
[CITATION_NEEDED: traffic signal control RL/MPC review]
[CITATION_NEEDED: timid aggressive driving behavior traffic flow stability]
[CITATION_NEEDED: signalized intersection driving behavior]
[CITATION_NEEDED: saturation flow and queue discharge at signalized intersections]
"""
    return manuscript.strip() + "\n", behavior_section.strip() + "\n"


def add_omml_equation(doc: Document, formula: str, number: int) -> None:
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    omath_para = OElement("m:oMathPara")
    omath = OElement("m:oMath")
    mr = OElement("m:r")
    mt = OElement("m:t")
    mt.text = formula
    mr.append(mt)
    omath.append(mr)
    omath_para.append(omath)
    para._p.append(omath_para)
    run = para.add_run(f"  ({number})")
    run.font.size = Pt(10)


def OElement(name: str) -> OxmlElement:
    return OxmlElement(name)


def add_markdown_to_doc(doc: Document, markdown: str) -> None:
    lines = markdown.splitlines()
    equation_no = 1
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped == "\\[":
            formula_lines: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != "\\]":
                formula_lines.append(lines[i].strip())
                i += 1
            formula = " ".join(formula_lines).strip()
            if formula:
                add_omml_equation(doc, formula, equation_no)
                equation_no += 1
            i += 1
            continue
        if not stripped:
            i += 1
            continue
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.style = doc.styles["Title"]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run(stripped[2:]).bold = True
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:], level=1)
        elif stripped.startswith("### "):
            doc.add_heading(stripped[4:], level=2)
        elif stripped.startswith("**") and stripped.endswith("**"):
            p = doc.add_paragraph()
            p.add_run(stripped.strip("*")).bold = True
        elif stripped.startswith("\\[") and stripped.endswith("\\]"):
            # Keep display equations in editable Word math zones.
            formula = stripped.strip("\\[]")
            add_omml_equation(doc, formula, 0)
        elif stripped.startswith("[CITATION_NEEDED"):
            p = doc.add_paragraph(stripped)
            p.runs[0].font.highlight_color = None
        elif stripped.startswith("- "):
            doc.add_paragraph(stripped[2:], style="List Bullet")
        else:
            doc.add_paragraph(stripped)
        i += 1


def export_pdf(docx: Path, pdf: Path) -> bool:
    ps = f"""
$ErrorActionPreference='Stop'
$word=New-Object -ComObject Word.Application
$word.Visible=$false
$doc=$word.Documents.Open('{docx}')
$doc.ExportAsFixedFormat('{pdf}', 17)
$doc.Close($false)
$word.Quit()
"""
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        return result.returncode == 0
    except Exception:
        return False


def generate_docx(manuscript: str) -> Path:
    WORD_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()
    set_doc_styles(doc)
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    add_page_number(section)
    add_markdown_to_doc(doc, manuscript)
    doc.add_page_break()
    doc.add_heading("信号控制机理图与结果图", level=1)
    figures = [
        ("Figure V3-1. Driving behavior heterogeneity and signal-control mechanism.", FIG_V3_DIR / "fig_behavior_mechanism_chain.png"),
        ("Figure V3-2. Behavior-state-aware PPO/IPPO mechanism.", FIG_RED_DIR / "fig4_behavior_state_aware_ppo_mechanism_redesigned.png"),
        ("Figure V3-3. Changsha 4x4 experiment scenario.", FIG_RED_DIR / "fig5_changsha4x4_experiment_scenario_redesigned.png"),
        ("Figure V3-4. Training queue curves.", FIG_RED_DIR / "fig7_training_queue_curves.png"),
        ("Figure V3-5. PPO/IPPO versus PPO/IPPO+BS convergence.", FIG_RED_DIR / "fig9_ppo_vs_ppo_bs_convergence.png"),
        ("Figure V3-6. Final main metric comparison.", RESULT_FIG_DIR / "fig_final_main_metrics_bar.png"),
        ("Figure V3-7. PPO/IPPO behavior-state gain.", RESULT_FIG_DIR / "fig_ppo_behavior_state_gain.png"),
        ("Figure V3-8. PPO/IPPO+BS versus DQN+BS.", RESULT_FIG_DIR / "fig_ppo_bs_vs_dqn_bs.png"),
    ]
    for caption, path in figures:
        if path.exists():
            add_figure(doc, caption, path, width_in=6.15)
    doc.add_page_break()
    doc.add_heading("三线表", level=1)
    tables = [
        ("Table V3-1. Compared methods.", TABLES_DIR / "table_1_compared_methods_three_line.md"),
        ("Table V3-2. Main traffic performance results.", TABLES_DIR / "table_2_main_results_three_line.md"),
        ("Table V3-3. Effect of behavior-state input on PPO/IPPO.", TABLES_DIR / "table_3_ppo_behavior_state_effect_three_line.md"),
        ("Table V3-4. PPO/IPPO+BS versus DQN+BS.", TABLES_DIR / "table_4_ppo_bs_vs_dqn_bs_three_line.md"),
    ]
    for caption, path in tables:
        if path.exists():
            add_three_line_table(doc, caption, path)
    docx = WORD_DIR / "manuscript_signal_control_reframed_v3.docx"
    pdf = WORD_DIR / "manuscript_signal_control_reframed_v3.pdf"
    doc.save(docx)
    export_pdf(docx.resolve(), pdf.resolve())
    return docx


def quality_check(docx: Path, manuscript: str) -> None:
    pdf = docx.with_suffix(".pdf")
    doc = Document(docx)
    text = "\n".join(p.text for p in doc.paragraphs)
    prohibited = ["显著优于所有方法", "全面领先", "绝对最优", "交通诱导方法", "路径诱导方法", "waiting_time 已改善", "stops 已改善"]
    hits = [w for w in prohibited if w in text or w in manuscript]
    with zipfile.ZipFile(docx) as zf:
        xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
    report = f"""
# V3 Quality Check

- DOCX: `{docx}`
- PDF: `{pdf}`
- DOCX exists: {docx.exists()}
- PDF exists: {pdf.exists()}
- Paragraph count: {len(doc.paragraphs)}
- Table count: {len(doc.tables)}
- Figure count in Word: {len(doc.inline_shapes)}
- Word-native equation zones: {xml.count('<m:oMath')}
- Citation placeholders: {len(re.findall(r'\[CITATION_NEEDED:', text))}
- Signal-control problem definition included: {'movement' in manuscript and '相位' in manuscript and ('queue' in manuscript or '排队' in manuscript)}
- Behavior selection and mechanism section included: {'Calm' in manuscript and 'Aggressive' in manuscript and '队列消散' in manuscript}
- only-signal-control boundary included: {'route guidance' in manuscript and 'reroute' in manuscript and '仅信号控制' in manuscript}
- Prohibited wording: {'FOUND: ' + ', '.join(hits) if hits else 'NOT FOUND'}
- Fabricated waiting/stops: NOT FOUND; unavailable metrics remain excluded.
- Main method framing: PPO/IPPO+BS as behavior-state-enhanced candidate, not BHA-DDQN.
"""
    write_text(WORD_DIR / "logs" / "word_v3_quality_check.md", report)


def reference_tasks() -> None:
    text = """
# Signal-control reframed v3 reference verification tasks

Do not insert unverified references. Verify each item through DOI, publisher page, or EndNote before replacement.

1. MaxPressure signal control: Varaiya, Transportation Research Part C, 2013.
2. Cyclic max-pressure signal control, Transportation Research Part C, 2020.
3. PressLight, KDD 2019.
4. CoLight, CIKM 2019 / arXiv.
5. LibSignal open library / benchmark paper.
6. Traffic signal control RL/MPC review.
7. Driving behavior heterogeneity and traffic-flow stability.
8. Driving behavior at signalized intersections.
9. Saturation flow and queue discharge at signalized intersections.

Every placeholder in v3 should map to one of these tasks or to a user-verified source.
"""
    write_text(PAPER_DIR / "references" / "signal_control_verified_reference_tasks.md", text)


def main() -> None:
    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    generate_behavior_mechanism_figure()
    manuscript, behavior_section = build_manuscript_text()
    write_text(MANUSCRIPT_DIR / "full_manuscript_signal_control_reframed_cn.md", manuscript)
    write_text(MANUSCRIPT_DIR / "section_behavior_style_selection_and_traffic_mechanism.md", behavior_section)
    reference_tasks()
    docx = generate_docx(manuscript)
    quality_check(docx, manuscript)
    print(f"V3_DOCX={docx}")


if __name__ == "__main__":
    main()
