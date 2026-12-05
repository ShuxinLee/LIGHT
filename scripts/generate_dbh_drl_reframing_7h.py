from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "outputs" / "behavior_signal_summary" / "bg_ppo_200ep"
OUT_DIR = ROOT / "outputs" / "behavior_signal_summary" / "dbh_drl_reframing_7h"


def fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def pct(value: float, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}%"


def write_doc(name: str, content: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / name).write_text(content.strip() + "\n", encoding="utf-8")


def load_results() -> dict[str, object]:
    mean = pd.read_csv(SOURCE_DIR / "summary_mean_std.csv")
    ranking = pd.read_csv(SOURCE_DIR / "main_metric_ranking.csv")
    ablation = pd.read_csv(SOURCE_DIR / "ablation_gain_mean_std.csv")
    placebo = pd.read_csv(SOURCE_DIR / "placebo_effect_mean_std.csv")
    formal = pd.read_csv(SOURCE_DIR / "formal_comparison_ranking.csv")
    ppo = mean[mean["method"].eq("PPO")].iloc[0]
    concat = mean[mean["method"].eq("PPO+Concat-BS")].iloc[0]
    gate = mean[mean["method"].eq("PPO+Gate")].iloc[0]
    concat_vs_ppo = ablation[ablation["comparison"].eq("PPO+Concat-BS vs PPO")].iloc[0]
    gate_vs_concat = ablation[ablation["comparison"].eq("PPO+Gate vs PPO+Concat-BS")].iloc[0]
    gate_vs_ppo = ablation[ablation["comparison"].eq("PPO+Gate vs PPO")].iloc[0]
    return {
        "mean": mean,
        "ranking": ranking,
        "ablation": ablation,
        "placebo": placebo,
        "formal": formal,
        "ppo": ppo,
        "concat": concat,
        "gate": gate,
        "concat_vs_ppo": concat_vs_ppo,
        "gate_vs_concat": gate_vs_concat,
        "gate_vs_ppo": gate_vs_ppo,
    }


def bullet_metric_summary(data: dict[str, object]) -> str:
    concat = data["concat"]
    ppo = data["ppo"]
    gate = data["gate"]
    concat_vs_ppo = data["concat_vs_ppo"]
    gate_vs_concat = data["gate_vs_concat"]
    return "\n".join(
        [
            f"- PPO baseline: travel time {fmt(ppo['travel_time_mean'])}, queue {fmt(ppo['queue_mean'])}, delay {fmt(ppo['delay_mean'], 4)}, throughput {fmt(ppo['throughput_mean'])}.",
            f"- DBH-DRL(PPO): travel time {fmt(concat['travel_time_mean'])}, queue {fmt(concat['queue_mean'])}, delay {fmt(concat['delay_mean'], 4)}, throughput {fmt(concat['throughput_mean'])}.",
            f"- BG-PPO: travel time {fmt(gate['travel_time_mean'])}, queue {fmt(gate['queue_mean'])}, delay {fmt(gate['delay_mean'], 4)}, throughput {fmt(gate['throughput_mean'])}.",
            f"- DBH-DRL(PPO) vs PPO: travel time {pct(concat_vs_ppo['travel_time_mean_improvement_pct'])}, queue {pct(concat_vs_ppo['queue_mean_improvement_pct'])}, delay {pct(concat_vs_ppo['delay_mean_improvement_pct'])}, throughput {pct(concat_vs_ppo['throughput_mean_improvement_pct'])}.",
            f"- BG-PPO vs DBH-DRL(PPO): travel time {pct(gate_vs_concat['travel_time_mean_improvement_pct'])}, queue {pct(gate_vs_concat['queue_mean_improvement_pct'])}, delay {pct(gate_vs_concat['delay_mean_improvement_pct'])}, throughput {pct(gate_vs_concat['throughput_mean_improvement_pct'])}.",
        ]
    )


def make_report(data: dict[str, object]) -> None:
    write_doc(
        "7h_reframing_report.md",
        f"""
# 7H Reframing Report: From Experimental Groups to DBH-DRL

## 1. Why PPO+Concat-BS Should Not Be Framed as an Algorithm-Level PPO Redesign

PPO+Concat-BS keeps the PPO/IPPO optimization structure unchanged. The clipped surrogate objective, actor-critic training loop, signal-phase action space, and traffic-control reward definition are not redesigned. Its actual technical operation is to append an externally derived driving-behavior state to the original traffic observation. Therefore, it is inaccurate to describe it as a new PPO loss, a new policy-gradient algorithm, or a replacement for PPO/IPPO.

## 2. Why It Can Be Framed as a Driving-Behavior-Heterogeneity-Aware DRL Framework

The contribution is at the framework and state-representation level: external driving-style recognition is transformed into intersection-level behavior composition, aligned with signalized intersections and simulation time bins, and then injected into a DRL traffic signal controller. This changes what the controller observes without changing the signal-control boundary. That framing fits a Part C style paper better than exposing the engineering label PPO+Concat-BS.

## 3. DBH-DRL Framework Contribution

- It creates a bridge from offline driving-behavior identification to online signal-control state construction.
- It defines a behavior state using Calm, Neutral and Aggressive shares plus behavior entropy.
- It provides spatial-temporal alignment from behavior grids to signalized intersections.
- It evaluates algorithm adaptability under fixed OD, fixed vehicle paths and only signal phase control.

## 4. Role of PPO/IPPO

PPO/IPPO is the main control backbone used to instantiate the DBH-DRL framework. It should be described as the actor-critic implementation selected for the main experiment, not as the novelty itself.

## 5. Role of PPO+Concat-BS

PPO+Concat-BS should be renamed in the paper as DBH-DRL(PPO) or Behavior-State-Enhanced PPO/IPPO. It is the main implementation of DBH-DRL in the present evidence set.

## 6. Role of PPO+Gate

PPO+Gate should be described as BG-PPO, a behavior-gated mechanism variant. The 7F results do not support presenting it as the strongest method, but its placebo comparison and non-constant gate response can support a mechanism discussion.

## 7. Role of DQN+BS, PressLight and PressLight+BS

DQN+BS is an algorithm-adaptability comparison showing that behavior states can be inserted into value-based controllers. PressLight and PressLight+BS are pressure-based baselines and behavior-state-enhanced pressure-controller comparisons.

## 8. Why BCG-PPO Full, Graph and Confidence Are Not Mainline

The current evidence does not justify keeping BCG-PPO Full, graph-related modules or confidence-related modules as the paper's central method. They can be reported as screening-stage candidates or future extensions, but they should not define the main contribution.

## 9. Part C Style Expression

The method should be described as a framework, scheme or model that converts behavior heterogeneity into state information for signal control. Avoid presenting it as simple feature concatenation by emphasizing data provenance, behavior-state definition, grid-intersection alignment, missing-data handling and multi-controller validation.

## 10. Guardrails Against Overclaiming

The 7F results show that DBH-DRL(PPO) has the best descriptive rank among the six BG-PPO 200ep variants, while BG-PPO ranks third. The paper should report this directly and avoid claims beyond the tested Changsha fixed-path scenario.

## Evidence Snapshot from 7F

{bullet_metric_summary(data)}
""",
    )


def make_framework_definition() -> None:
    write_doc(
        "dbh_drl_framework_definition.md",
        r"""
# DBH-DRL Framework Definition

## Framework Name

DBH-DRL: Driving-Behavior-Heterogeneity-Aware Deep Reinforcement Learning Framework.

中文名称：驾驶行为异质性感知深度强化学习交通信号控制框架。

## Method Boundary

The framework is defined for fixed-OD and fixed-path urban network traffic signal control. Vehicles keep the same demand and path input during training and testing. The controller only chooses signal phases. It does not provide path advice, does not change vehicle paths, does not reassign OD demand, and does not alter the traffic demand generation process.

## Framework Inputs

- Traffic state at intersection \(i\) and decision time \(t\): \(x_i^t\).
- Driving-behavior state: \(b_i^t\).
- Current signal phase state.
- Intersection-to-behavior-grid mapping.
- Time-bin alignment between behavior data and simulation time.

## Behavior State Definition

\[
b_i^t = [p_{i,c}^t, p_{i,n}^t, p_{i,a}^t, H_i^t]
\]

where \(p_{i,c}^t\), \(p_{i,n}^t\) and \(p_{i,a}^t\) denote Calm, Neutral and Aggressive driving-behavior proportions around intersection \(i\) at time \(t\). \(H_i^t\) is behavior entropy:

\[
H_i^t = -\sum_k p_{i,k}^t \log(p_{i,k}^t + \epsilon)
\]

## State Augmentation

\[
s_i^t = [x_i^t, b_i^t]
\]

The behavior state is not a vehicle path-choice variable. It is an exogenous description of local driving-style composition used as additional control context.

## DRL Control Backbone

The default implementation uses a PPO/IPPO actor-critic backbone. The PPO clipped objective remains unchanged. The action space remains signal phase selection. The reward remains the original traffic-control objective used in the experiment. The training process follows the original PPO/IPPO structure.

## Framework Output

At each decision step, the controller outputs the selected signal phase action for each signalized intersection.

## Framework Variants

- DBH-DRL(PPO), engineering name PPO+Concat-BS: main implementation.
- BG-PPO, engineering name PPO+Gate: behavior-gated mechanism variant.
- DBH-DRL(DQN), engineering name DQN+BS: value-based adaptability comparison.
- PressLight and PressLight+BS: pressure-based baseline and behavior-state-enhanced pressure-controller comparison.

## Mainline Positioning

The paper proposes DBH-DRL as a behavior-aware DRL framework and evaluates whether behavior-state enhancement improves RL-based traffic signal control and how the effect depends on the controller backbone.
""",
    )


def make_method_mapping() -> None:
    write_doc(
        "method_naming_and_mapping.md",
        """
# Method Naming and Mapping

| Engineering name | Paper name | Role in paper | Notes |
|---|---|---|---|
| PPO/IPPO | PPO/IPPO baseline | Main actor-critic baseline | No behavior-state enhancement. |
| PPO+Concat-BS | DBH-DRL(PPO) / Behavior-State-Enhanced PPO/IPPO | Main DBH-DRL implementation | Do not expose the engineering name as the main method name in the manuscript body. |
| PPO+Gate | BG-PPO / Behavior-Gated PPO/IPPO | Mechanism variant | Not the strongest method in 7F; use for gate-response and placebo discussion. |
| DQN+BS | DBH-DRL(DQN) | Algorithm-adaptability comparison | Shows behavior state can be used beyond PPO/IPPO. |
| PressLight | PressLight baseline | Pressure-based baseline | Uses pressure-oriented signal control logic. |
| PressLight+BS | Behavior-state-enhanced PressLight | Pressure-controller behavior-state comparison | Use cautiously as an adaptation comparison. |
| BCG-PPO Full | Screening-stage candidate | Not retained as main method | Do not place it in the main method line. |

## Writing Rules

- Experiment tables may keep engineering names for reproducibility.
- Main text should use paper-facing names.
- Captions should briefly map the paper name to the engineering configuration.
- DBH-DRL must not be described as a PPO objective redesign.
""",
    )


def make_titles() -> None:
    write_doc(
        "title_candidates.md",
        """
# Title Candidates

## English

1. A Driving-Behavior-Heterogeneity-Aware Deep Reinforcement Learning Framework for Urban Traffic Signal Control
2. Driving-Behavior-Heterogeneity-Aware Reinforcement Learning for Urban Network Traffic Signal Control
3. A Behavior-Aware Deep Reinforcement Learning Framework for Fixed-Route Urban Traffic Signal Control
4. Incorporating Driving Behavior Heterogeneity into Deep Reinforcement Learning for Urban Traffic Signal Control
5. A Deep Reinforcement Learning Framework with Driving-Behavior State Augmentation for Network Signal Control
6. Behavior-State-Enhanced Reinforcement Learning for Urban Intersection Signal Control
7. Fixed-Route Traffic Signal Control with Driving-Behavior-Heterogeneity-Aware Reinforcement Learning
8. Learning Traffic Signal Control with Intersection-Level Driving Behavior Heterogeneity

## 中文

1. 驾驶行为异质性感知的城市交通信号深度强化学习控制框架
2. 考虑驾驶行为异质性的城市路网深度强化学习信号控制方法
3. 面向固定路径城市路网的驾驶行为异质性感知信号控制框架
4. 融合驾驶行为状态的城市交叉口深度强化学习信号控制方法
5. 基于驾驶行为异质性状态增强的城市路网信号控制框架
6. 面向城市交通信号控制的驾驶行为异质性感知强化学习方法
7. 考虑局部驾驶行为组成的深度强化学习交通信号控制框架
8. 固定路径交通需求下的驾驶行为异质性感知信号控制研究
""",
    )


def make_abstract(data: dict[str, object]) -> None:
    concat_vs_ppo = data["concat_vs_ppo"]
    gate_vs_concat = data["gate_vs_concat"]
    ranking = data["ranking"]
    concat_rank = int(ranking[ranking["method"].eq("PPO+Concat-BS")]["rank_by_main_metrics"].iloc[0])
    gate_rank = int(ranking[ranking["method"].eq("PPO+Gate")]["rank_by_main_metrics"].iloc[0])
    write_doc(
        "abstract_reframed_cn_en.md",
        f"""
# Reframed Abstract

## 中文摘要

现有深度强化学习交通信号控制方法多以排队长度、压力、延误和相位状态等交通运行变量作为主要输入，对交叉口周边驾驶行为组成的刻画相对不足。然而，不同驾驶风格可能影响车辆起步、跟驰稳定性、队列消散和局部通行效率，从而改变信号控制策略的有效性。为此，本文提出驾驶行为异质性感知深度强化学习交通信号控制框架 DBH-DRL，将外部驾驶行为识别结果转化为交叉口层面的行为状态，并嵌入强化学习信号控制器。具体而言，框架以 Calm、Neutral 和 Aggressive 三类驾驶行为比例及行为熵构成行为状态，通过交叉口-网格映射和时间片对齐机制将行为分布与信号控制决策步对应，并与原交通状态拼接形成增强观测。该框架保持固定 OD、固定车辆路径和仅信号相位控制的实验边界，不改变动作空间、奖励定义或 PPO/IPPO 训练目标。基于长沙 4×4 路网的 200 episode 实验显示，DBH-DRL(PPO) 在四个主指标的综合描述性排序中位列第 {concat_rank}，相对 PPO 在行程时间、队列长度和吞吐量上呈现小幅改善，其中队列长度平均改善 {pct(concat_vs_ppo['queue_mean_improvement_pct'])}；BG-PPO 位列第 {gate_rank}，未稳定优于 DBH-DRL(PPO)，但相对随机、时间错位和空间错位行为状态的 placebo 组表现出一定优势。结果表明，驾驶行为状态增强对部分强化学习信号控制器具有改善作用，但其收益受控制骨架和行为信息质量影响。本文据此将方法定位为行为异质性感知信号控制框架，而非新的 PPO 损失函数设计。

## English Abstract

Deep reinforcement learning for traffic signal control commonly relies on operational traffic states such as queue length, pressure, delay and signal phase, while local driving-behavior composition is rarely represented as an explicit control context. However, heterogeneous driving styles may affect vehicle start-up, car-following stability, queue discharge and local intersection efficiency. This study proposes DBH-DRL, a Driving-Behavior-Heterogeneity-Aware Deep Reinforcement Learning Framework for urban traffic signal control. DBH-DRL converts external driving-style identification results into intersection-level behavior states and incorporates them into reinforcement-learning controllers. The behavior state consists of Calm, Neutral and Aggressive driving-behavior proportions and behavior entropy. Through intersection-grid mapping and time-bin alignment, the behavior distribution is matched to signal-control decision steps and concatenated with the original traffic state. The framework keeps the fixed-OD, fixed-path and signal-phase-only control setting, without changing the action space, reward definition or PPO/IPPO training objective. In a 200-episode Changsha 4x4 network experiment, DBH-DRL(PPO) ranked {concat_rank} descriptively over the four main metrics and showed modest improvements over PPO in travel time, queue length and throughput, including a {pct(concat_vs_ppo['queue_mean_improvement_pct'])} mean queue reduction. BG-PPO ranked {gate_rank}; it did not consistently outperform DBH-DRL(PPO), although placebo comparisons suggest that real behavior states contain useful information relative to perturbed alternatives. The results indicate that behavior-state enhancement can benefit selected RL-based signal controllers, but its effect depends on the algorithm backbone and behavior-data quality.
""",
    )


def make_contributions() -> None:
    write_doc(
        "contributions_reframed.md",
        """
# Reframed Contributions

1. This study proposes DBH-DRL, a driving-behavior-heterogeneity-aware DRL framework that transforms external driving-style identification results into intersection-level signal-control states.

2. It develops a behavior-state representation and alignment mechanism, including Calm, Neutral and Aggressive behavior proportions, behavior entropy, intersection-grid mapping, time-bin alignment and fallback handling for missing behavior states.

3. Under a fixed-OD, fixed-path and signal-phase-only control boundary, it evaluates behavior-state enhancement across PPO/IPPO, DQN and pressure-based controllers, and uses behavior perturbation placebo tests to examine whether the behavior state carries useful control information.

4. It analyzes BG-PPO as a behavior-gated mechanism variant, while keeping DBH-DRL(PPO) as the main implementation supported by the current 200ep evidence.
""",
    )


def make_method_outline() -> None:
    write_doc(
        "method_section_outline.md",
        r"""
# Method Section Outline

## 3. Driving-Behavior-Heterogeneity-Aware DRL Framework

### 3.1 Problem Formulation of Fixed-Path Network Traffic Signal Control

- Define signalized intersections as agents.
- Define traffic state, action, transition and reward.
- State the fixed OD and fixed vehicle path setting.
- Clarify that the controller only selects signal phases.
- Clarify that no vehicle path modification or demand reassignment is used.

### 3.2 Driving Behavior State Construction

- Define driving-style categories: Calm, Neutral and Aggressive.
- Define behavior proportion vector.
- Define behavior entropy.
- Explain trip count and fallback behavior state.

### 3.3 Spatial-Temporal Alignment Between Behavior Data and Signalized Intersections

- Introduce grid-time behavior data.
- Define intersection-grid mapping.
- Define time-bin alignment.
- Explain missing-data handling and fallback.

### 3.4 Behavior-State-Enhanced Observation for RL-TSC

- Original traffic state: \(x_i^t\).
- Behavior state: \(b_i^t\).
- Augmented state: \(s_i^t = [x_i^t, b_i^t]\).
- Explain why behavior composition is not redundant with queue or delay.

### 3.5 PPO/IPPO-Based Implementation of DBH-DRL

- Actor and critic.
- PPO clipped objective unchanged.
- Signal phase action.
- Training loop.
- No reward/action modification.

### 3.6 Framework Variants and Ablation Design

- PPO baseline.
- DBH-DRL(PPO).
- BG-PPO.
- DBH-DRL(DQN).
- PressLight and PressLight+BS.
- Random, time-shift and space-shuffle placebo variants.
- Graph and confidence modules are screening candidates not retained in the main line.
""",
    )


def make_experiment_outline() -> None:
    write_doc(
        "experiment_section_outline.md",
        """
# Experiment Section Outline

## 4. Experimental Design

### 4.1 Simulation Scenario and Fixed-Path Control Setting

- Changsha 4x4 signalized network.
- Fixed OD and vehicle paths.
- Signal phase action only.

### 4.2 Driving Behavior Data and Intersection Mapping

- Driving-style distribution source.
- Behavior grid and time-bin definition.
- Intersection-grid mapping.
- Behavior coverage and fallback ratio.

### 4.3 Compared Methods

- PPO/IPPO baseline.
- DBH-DRL(PPO).
- BG-PPO.
- DBH-DRL(DQN).
- PressLight and PressLight+BS.
- Placebo variants.

### 4.4 Evaluation Metrics

- Average travel time.
- Average queue length.
- Average delay.
- Throughput.
- Reward can be reported as a training diagnostic only, not as the main cross-method ordering metric.

### 4.5 Training Settings

- Episodes, steps, seeds, interface, device and simulation start time.
- Same demand and same fixed-path input across methods.

### 4.6 Ablation and Placebo Design

- PPO vs DBH-DRL(PPO).
- DBH-DRL(PPO) vs BG-PPO.
- Real behavior vs random, time-shift and space-shuffle behavior states.

### 4.7 Sensitivity Experiments for Part C Evidence Strengthening

- Demand sensitivity.
- Behavior coverage sensitivity.
- Network scenario sensitivity.
- More seeds if strong claims are desired.

## 5. Results and Discussion

### 5.1 Main Comparison with RL and Pressure-Based Baselines
### 5.2 Effect of Behavior-State Enhancement
### 5.3 Algorithm Adaptability of Behavior States
### 5.4 Behavior-Gated Variant and Mechanism Diagnostics
### 5.5 Placebo Validation of Behavior Information
### 5.6 Sensitivity to Demand, Behavior Coverage and Network Scenario
### 5.7 Limitations and Transferability
""",
    )


def make_figure_plan() -> None:
    write_doc(
        "figure_reframing_plan.md",
        """
# Figure Reframing Plan

## Fig. 1 Research Motivation and Behavior-Aware Signal Control Scenario

Show that conventional RL-TSC observes queue, pressure and phase information, while DBH-DRL additionally observes local driving-behavior composition. The figure must not imply vehicle path intervention.

## Fig. 2 Overall DBH-DRL Framework

Show behavior data, driving-style classification output, grid-time behavior distribution, intersection mapping, behavior-state construction, augmented observation, PPO/IPPO actor-critic controller, signal phase action and SUMO feedback.

## Fig. 3 Behavior State Construction and Alignment

Show Calm, Neutral and Aggressive proportions, behavior entropy, time-bin alignment and fallback rule.

## Fig. 4 DBH-DRL(PPO) Control Architecture

Show \(x_i^t\), \(b_i^t\), augmented state, actor, critic, phase action and reward feedback.

## Fig. 5 Algorithm Adaptability and Ablation Design

Show PPO, DBH-DRL(PPO), BG-PPO, DBH-DRL(DQN), PressLight+BS and placebo variants.

## Fig. 6 Results Summary Figure

Use 7F or later sensitivity results to summarize travel time, queue, delay and throughput. Do not include reward as the main visual ranking metric.

## Design Constraints

- Do not include graph attention as a main mechanism.
- Do not include confidence modules as a main mechanism.
- Do not draw BCG-PPO Full as the core method.
- Emphasize framework flow rather than simple feature concatenation.
""",
    )


def make_table_plan() -> None:
    write_doc(
        "table_reframing_plan.md",
        """
# Table Reframing Plan

## Table 1 Compared Methods

Include PPO, DBH-DRL(PPO), BG-PPO, DBH-DRL(DQN), PressLight, PressLight+BS and placebo variants. Columns should state whether behavior state is used, whether gating is used and which controller backbone is used.

## Table 2 Main 200ep Results

Report travel time, queue, delay and throughput. Do not use reward as the main cross-method ordering metric.

## Table 3 Ablation of Behavior-State Enhancement

Compare PPO vs DBH-DRL(PPO), and DBH-DRL(PPO) vs BG-PPO. Include seed wins and mean improvement.

## Table 4 Placebo Validation

Compare real behavior, random behavior, time-shift behavior and space-shuffle behavior.

## Table 5 Sensitivity Analysis

Reserve for demand, behavior coverage and network scenario sensitivity after additional experiments.
""",
    )


def make_wording_boundary() -> None:
    write_doc(
        "result_wording_boundary.md",
        """
# Result Wording Boundary

## Allowed Wording

- DBH-DRL(PPO) outperforms PPO under the tested fixed-path Changsha scenario when referring to 7F-supported metrics.
- Behavior-state enhancement improves selected RL controllers.
- Behavior information shows algorithm-dependent benefits.
- BG-PPO shows a non-constant gate response in the logged diagnostics.
- Placebo results provide partial evidence that real behavior states contain useful control information, when stated with the observed metric limits.

## Not Allowed Wording

- DBH-DRL is universally superior.
- PPO+Gate is the best algorithm.
- Behavior state works for all controllers.
- Graph modules improve performance.
- Confidence modules improve performance.
- BCG-PPO Full is the proposed main method.
- Statistically strong claims without statistical support.
- Claims about unavailable metrics.
- Claims about vehicle path intervention or demand reassignment.
""",
    )


def make_codex_rules() -> None:
    write_doc(
        "codex_writing_rules_for_reframed_paper.md",
        """
# Codex Writing Rules for the Reframed Paper

1. The main method name is DBH-DRL.
2. DBH-DRL(PPO) is the main implementation.
3. PPO+Concat-BS is only an engineering experiment name.
4. BG-PPO is a mechanism variant, not the main method.
5. BCG-PPO Full is not in the main line.
6. Graph and confidence modules may only be mentioned as screening-stage structures not retained in the main line.
7. Do not describe the method as a PPO objective redesign.
8. The paper may describe DBH-DRL as a DRL framework.
9. Results must come from 7F or later approved evidence.
10. Do not invent unrun experiments.
11. Do not use reward as the main cross-method ordering metric.
12. Do not use unavailable metrics.
""",
    )


def make_next_stage() -> None:
    write_doc(
        "next_stage_after_reframing.md",
        """
# Next Stage After Reframing

Recommended next stage: 7G-PartC-Evidence-Strengthening-Experiments.

Rationale:

- The method framing is now clearer, but Part C still benefits from stronger evidence.
- Demand sensitivity is needed to test whether the behavior-state effect remains under different loading levels.
- Behavior coverage sensitivity is needed because the current behavior subset coverage remains a known limitation.
- Network scenario sensitivity is recommended before broad claims.
- More seeds are recommended if the paper wants stronger statistical language.

After 7G evidence strengthening, proceed to 8A-DBH-DRL-Manuscript-Rebuild.
""",
    )


def make_prohibited_check() -> None:
    forbidden = [
        "新 PPO 算法",
        "显著优于所有",
        "全面碾压",
        "state-of-the-art",
        "optimal algorithm",
        "graph improves",
        "confidence improves",
        "BCG-PPO Full main method",
        "route guidance",
        "rerouting",
        "dynamic assignment",
        "waiting_time",
        "number_of_stops",
        "删除异常 seed",
        "reward ranking",
    ]
    files = sorted(p for p in OUT_DIR.glob("*.md") if p.name != "prohibited_wording_check.md")
    hits: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        low = text.lower()
        for token in forbidden:
            if token.lower() in low:
                hits.append(f"- {path.name}: `{token}`")
    if hits:
        content = "# Prohibited Wording Check\n\nResult: CHECK_REQUIRED\n\n" + "\n".join(hits)
    else:
        content = "# Prohibited Wording Check\n\nResult: PASS\n\nNo prohibited phrases detected."
    write_doc("prohibited_wording_check.md", content)


def main() -> None:
    data = load_results()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_report(data)
    make_framework_definition()
    make_method_mapping()
    make_titles()
    make_abstract(data)
    make_contributions()
    make_method_outline()
    make_experiment_outline()
    make_figure_plan()
    make_table_plan()
    make_wording_boundary()
    make_codex_rules()
    make_next_stage()
    make_prohibited_check()
    print(f"7H reframing files written to {OUT_DIR}")


if __name__ == "__main__":
    main()
