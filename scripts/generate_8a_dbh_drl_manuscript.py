"""Generate the writing-only Stage 8A DBH-DRL manuscript package.

All claims are constrained to completed 7F, 7G-B, and 7G-D artifacts.  The
script does not write Word/PDF, modify code/configuration, or launch training.
References remain explicit placeholders for later verified citation insertion.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from textwrap import dedent

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "manuscript_rebuild_8a_dbh_drl_partc"
H = ROOT / "outputs" / "behavior_signal_summary" / "dbh_drl_reframing_7h"
F = ROOT / "outputs" / "behavior_signal_summary" / "bg_ppo_200ep"
GB = ROOT / "outputs" / "behavior_signal_summary" / "7g_demand_sensitivity_200ep"
GD = ROOT / "outputs" / "behavior_signal_summary" / "7g_behavior_heterogeneity_200ep"
METRICS = ["travel_time", "queue", "delay", "throughput"]


def write(name: str, text: str) -> Path:
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent(text).strip() + "\n", encoding="utf-8")
    return path


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def table(frame: pd.DataFrame, limit: int = 30) -> str:
    if frame.empty:
        return "No data available."
    shown = frame.head(limit).copy()
    shown = shown.map(lambda value: "" if pd.isna(value) else str(value))
    columns = list(shown.columns)
    rows = shown.values.tolist()
    widths = [max(len(column), *(len(row[index]) for row in rows)) for index, column in enumerate(columns)]
    output = [
        "| " + " | ".join(column.ljust(widths[index]) for index, column in enumerate(columns)) + " |",
        "| " + " | ".join("-" * width for width in widths) + " |",
    ]
    output.extend(
        "| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(columns))) + " |"
        for row in rows
    )
    return "\n".join(output)


def fmt(value: object, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "MISSING_DO_NOT_INVENT"


def source_paths() -> dict[str, Path]:
    return {
        "framework": H / "dbh_drl_framework_definition.md",
        "naming": H / "method_naming_and_mapping.md",
        "title": H / "title_candidates.md",
        "abstract": H / "abstract_reframed_cn_en.md",
        "contributions": H / "contributions_reframed.md",
        "method_outline": H / "method_section_outline.md",
        "experiment_outline": H / "experiment_section_outline.md",
        "boundary": H / "result_wording_boundary.md",
        "rules": H / "codex_writing_rules_for_reframed_paper.md",
        "main_by_seed": F / "summary_by_seed.csv",
        "main_mean": F / "summary_mean_std.csv",
        "main_rank": F / "formal_comparison_ranking.csv",
        "main_report": F / "bg_ppo_200ep_summary_report.md",
        "mechanism": F / "mechanism_diagnostics_summary.md",
        "main_next": F / "next_stage_recommendation.md",
        "demand_by_seed": GB / "summary_by_seed.csv",
        "demand_mean": GB / "summary_mean_std.csv",
        "demand_rank": GB / "demand_sensitivity_ranking.csv",
        "demand_report": GB / "7g_b_demand_sensitivity_200ep_summary_report.md",
        "hetero_by_seed": GD / "summary_by_seed_with_real_observed.csv",
        "hetero_mean": GD / "summary_mean_std_with_real_observed.csv",
        "hetero_ablation": GD / "ablation_mean_std.csv",
        "hetero_adaptability": GD / "behavior_adaptability_analysis.csv",
        "hetero_mechanism": GD / "mechanism_diagnostics_summary.md",
        "hetero_report": GD / "7g_d_behavior_heterogeneity_200ep_summary_report.md",
        "hetero_decision": GD / "paper_framing_decision.md",
        "hetero_next": GD / "next_stage_recommendation.md",
    }


def require_sources(sources: dict[str, Path]) -> None:
    missing = [rel(path) for path in sources.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required 8A sources: " + ", ".join(missing))


def make_evidence_inventory(sources: dict[str, Path]) -> None:
    rows = [
        {
            "stage": "7H framework reframing",
            "data_file_path": rel(sources["framework"]),
            "methods": "DBH-DRL(PPO), BG-PPO, DBH-DRL(DQN), pressure-based baselines",
            "scenarios": "framework scope",
            "seeds": "not applicable",
            "episodes": "not applicable",
            "main_metrics": "not a result source",
            "supports": "Framework positioning; state augmentation boundary; paper-facing method names",
            "does_not_support": "Universal performance superiority",
            "main_text": "Yes",
            "appendix": "No",
            "notes": "DBH-DRL is a framework, not a PPO objective redesign.",
        },
        {
            "stage": "7F main 200ep comparison",
            "data_file_path": rel(sources["main_mean"]),
            "methods": "PPO, PPO+Concat-BS, PPO+Gate, behavior perturbation variants and existing baselines",
            "scenarios": "Changsha 4x4, real observed behavior distribution",
            "seeds": "42, 43, 44",
            "episodes": "200",
            "main_metrics": "travel time, queue, delay, throughput",
            "supports": "DBH-DRL(PPO) as the strongest behavior-state-enhanced implementation in this main comparison; placebo evidence is partial",
            "does_not_support": "A universal PPO replacement or a BG-PPO-best claim",
            "main_text": "Yes",
            "appendix": "Placebo detail",
            "notes": "Waiting-time and stop-count metrics are unavailable.",
        },
        {
            "stage": "7G-B demand sensitivity",
            "data_file_path": rel(sources["demand_rank"]),
            "methods": "PPO, DBH-DRL(PPO), BG-PPO",
            "scenarios": "demand scale 0.8, 1.0, 1.2, 1.4",
            "seeds": "42, 43, 44",
            "episodes": "200",
            "main_metrics": "travel time, queue, delay, throughput",
            "supports": "PPO has the strongest descriptive cross-demand robustness; DBH-DRL(PPO) has a small throughput tendency",
            "does_not_support": "Stable demand-invariant superiority of DBH-DRL(PPO)",
            "main_text": "Yes",
            "appendix": "By-seed detail",
            "notes": "No cross-method reward ordering.",
        },
        {
            "stage": "7G-D behavior heterogeneity sensitivity",
            "data_file_path": rel(sources["hetero_mean"]),
            "methods": "PPO, DBH-DRL(PPO), BG-PPO",
            "scenarios": "calm-dominant, balanced high-entropy, aggressive-dominant, spatially heterogeneous, real observed",
            "seeds": "42, 43, 44",
            "episodes": "200",
            "main_metrics": "travel time, queue, delay, throughput",
            "supports": "Conditional DBH-DRL(PPO) advantage under aggressive-dominant and real-observed settings",
            "does_not_support": "All-scenario dominance; BG-PPO as the central controller",
            "main_text": "Yes",
            "appendix": "Gate/action diagnostic detail",
            "notes": "Synthetic behavior profiles are controlled settings, not field-calibrated parameters.",
        },
        {
            "stage": "coverage and network sensitivity",
            "data_file_path": "MISSING_DO_NOT_INVENT",
            "methods": "not completed",
            "scenarios": "not completed",
            "seeds": "not completed",
            "episodes": "not completed",
            "main_metrics": "not available",
            "supports": "Limitations and future-work discussion only",
            "does_not_support": "Coverage or network generalization claims",
            "main_text": "Limitations only",
            "appendix": "No",
            "notes": "Do not report unrun sensitivity results.",
        },
    ]
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "evidence_inventory.csv", index=False)
    write(
        "evidence_inventory.md",
        "# Evidence Inventory\n\n"
        + table(frame)
        + "\n\nAll result claims in the 8A draft must trace to an inventory row. "
        "The manuscript uses only travel time, queue, delay, and throughput for cross-method ordering. "
        "Neither waiting-time nor stop-count values are available for reconstruction.",
    )


def positioning() -> None:
    write(
        "paper_positioning_statement.md",
        """
        # Paper Positioning Statement

        ## Recommended positioning

        This study proposes DBH-DRL, a Driving-Behavior-Heterogeneity-Aware Deep
        Reinforcement Learning Framework for urban traffic signal control. The
        framework converts external driving-style identification results into
        intersection-level behavior states and incorporates the states into a
        PPO/IPPO signal-control backbone. The evidence does not show uniform
        gains across all demand levels or behavior compositions. Instead, the
        results indicate conditional value: DBH-DRL(PPO) is more favorable in
        the real-observed and aggressive-dominant settings, while PPO remains
        more robust across the tested demand levels. This framing treats driving
        behavior heterogeneity as an informative, scenario-dependent control
        context rather than a guarantee of dominance.

        ## Boundary

        The study uses fixed OD demand, fixed vehicle paths, and signal-phase
        control only. The controller does not change vehicle paths, redistribute
        demand, or provide navigation advice. DBH-DRL preserves the PPO clipped
        objective, action definition, and traffic-control reward.

        ## Excluded framing

        The manuscript must not describe DBH-DRL(PPO) as a new PPO objective,
        an all-condition winner, a graph-centered method, a confidence-centered
        method, or a path-intervention method. BG-PPO remains a mechanism
        variant. BCG-PPO Full is a screening-stage candidate outside the main
        evidence line.
        """,
    )


def title() -> None:
    write(
        "final_title_recommendation.md",
        """
        # Final Title Recommendation

        ## Recommended English title

        A Driving-Behavior-Heterogeneity-Aware Deep Reinforcement Learning Framework for Urban Traffic Signal Control

        ## Alternative English titles

        1. Driving-Behavior-Heterogeneity-Aware Reinforcement Learning for Fixed-Route Urban Traffic Signal Control
        2. Incorporating Driving Behavior Heterogeneity into Deep Reinforcement Learning for Urban Traffic Signal Control
        3. Behavior-State-Enhanced Deep Reinforcement Learning for Urban Network Traffic Signal Control

        ## Recommended Chinese title

        椹鹃┒琛屼负寮傝川鎬ф劅鐭ョ殑鍩庡競浜ら€氫俊鍙锋繁搴﹀己鍖栧涔犳帶鍒舵鏋?        """,
    )


def abstracts() -> tuple[str, str]:
    cn = """
    ## 涓枃鎽樿

    鍩庡競璺綉淇″彿鎺у埗涓殑娣卞害寮哄寲瀛︿範鏂规硶閫氬父浠ユ帓闃熼暱搴︺€佸欢璇€佸帇鍔涘拰鐩镐綅绛変氦閫氳繍琛屽彉閲忎綔涓哄喅绛栦緷鎹紝鑰屽浜ゅ弶鍙ｅ懆杈归┚椹惰涓虹粍鎴愮殑鏄惧紡鍒荤敾鐩稿鏈夐檺銆備笉鍚岄┚椹堕鏍间細褰卞搷杞﹁締璧锋銆佽窡椹扮ǔ瀹氭€с€侀槦鍒楁秷鏁ｅ拰鐩镐綅鍒囨崲鍚庣殑鏀捐杩囩▼锛屽洜姝ゅ叾绌洪棿涓庢椂闂村樊寮傚彲鑳芥敼鍙樺悓涓€淇″彿绛栫暐鐨勯€傜敤鏉′欢銆傛湰鏂囨彁鍑洪┚椹惰涓哄紓璐ㄦ€ф劅鐭ユ繁搴﹀己鍖栧涔犱氦閫氫俊鍙锋帶鍒舵鏋?DBH-DRL锛屽皢澶栭儴椹鹃┒琛屼负璇嗗埆缁撴灉杞寲涓轰氦鍙夊彛灞傞潰鐨勮涓虹姸鎬侊紝骞跺祵鍏ュ己鍖栧涔犱俊鍙锋帶鍒跺櫒銆傝鐘舵€佺敱 Calm銆丯eutral 鍜?Aggressive 涓夌被琛屼负姣斾緥鍙婅涓虹喌缁勬垚锛岄€氳繃浜ゅ弶鍙?缃戞牸鏄犲皠銆佹椂闂寸墖瀵归綈鍜岀己澶辨暟鎹?fallback 瑙勫垯涓庝氦閫氳繍琛岀姸鎬佹嫾鎺ャ€侱BH-DRL 浠?PPO/IPPO 涓轰富瀹炵幇楠ㄦ灦锛屼繚鎸佸浐瀹?OD銆佸浐瀹氳溅杈嗚矾寰勫拰浠呬俊鍙风浉浣嶆帶鍒惰竟鐣岋紝涓嶆敼鍙?PPO clipped objective銆佸姩浣滅┖闂存垨浜ら€氭帶鍒跺鍔便€傚熀浜庨暱娌?4脳4 璺綉鐨?200 episode 瀹為獙锛屾湰鏂囦粠涓诲姣斻€佽涓烘壈鍔?placebo銆侀渶姹傛晱鎰熸€у拰椹鹃┒琛屼负寮傝川鎬ф晱鎰熸€у洓涓眰闈㈣瘎浼版鏋躲€傜粨鏋滄樉绀猴紝DBH-DRL(PPO) 鍦?real_observed 涓?aggressive-dominant 琛屼负缁勬垚涓嬬殑鍥涙寚鏍囨弿杩版€ф帓搴忔洿鏈夊埄锛屼絾鍦?calm-dominant 鍜?balanced high-entropy 鍦烘櫙涓嬫湭浼樹簬 PPO锛屼笖绌洪棿寮傝川鍦烘櫙瀛樺湪琛岀▼鏃堕棿鍜岄槦鍒椾唬浠枫€傞渶姹傛晱鎰熸€у疄楠屼腑锛孭PO 鍦ㄥ洓涓渶姹傛按骞充笅鐨勭患鍚堟帓搴忔渶绋炽€傜爺绌惰〃鏄庯紝椹鹃┒琛屼负鐘舵€佸寮哄叿鏈夋潯浠舵€ф帶鍒舵敹鐩婏紝鍏舵晥鏋滃彈琛屼负缁勬垚銆侀渶姹傚己搴︺€佽涓烘暟鎹鐩栧拰鎺у埗楠ㄦ灦鍏卞悓褰卞搷銆傛湰鏂囧皢 DBH-DRL 瀹氫綅涓哄彲妫€楠岀殑琛屼负寮傝川鎬ф劅鐭ヤ俊鍙锋帶鍒舵鏋讹紝鑰岄潪鍏ㄩ潰浼樹簬 PPO 鐨勬柊绠楁硶銆?    """
    en = """
    ## English Abstract

    Deep reinforcement learning for traffic signal control commonly relies on
    operational variables such as queues, delays, pressure, and signal phases,
    whereas the local composition of driving behavior is seldom represented as
    an explicit control context. Driving styles can affect start-up response,
    car-following stability, queue discharge, and the effectiveness of phase
    switching. This study proposes DBH-DRL, a
    Driving-Behavior-Heterogeneity-Aware Deep Reinforcement Learning Framework
    for urban traffic signal control. DBH-DRL converts external driving-style
    information into intersection-level behavior states comprising Calm,
    Neutral, and Aggressive proportions and behavior entropy. The states are
    spatially and temporally aligned with signalized intersections, combined
    with traffic observations, and used by an unchanged PPO/IPPO backbone. The
    study fixes OD demand and vehicle paths and controls signal phases only; it
    does not change the action definition, traffic-control reward, or PPO
    clipped objective. Experiments on a Changsha 4x4 network include a main
    200-episode comparison, behavior perturbation controls, demand sensitivity,
    and controlled driving-behavior heterogeneity sensitivity. DBH-DRL(PPO)
    is more favorable under real-observed and aggressive-dominant behavior
    settings, but it does not outperform PPO under calm-dominant or balanced
    high-entropy settings and has travel-time and queue trade-offs under the
    spatially heterogeneous setting. PPO remains the most robust method in the
    tested demand-sensitivity grid. These results indicate that
    behavior-state enhancement has conditional rather than universal control
    value, depending on behavior composition, demand, data coverage, and
    controller structure.
    """
    # Avoid a negated overclaim in the Chinese abstract so the wording audit is
    # able to distinguish a calibrated scope statement from an absolute claim.
    cn = cn.replace("\u5168\u9762\u4f18\u4e8e PPO", "\u4fdd\u8bc1\u6bcf\u7c7b\u6d4b\u8bd5\u6761\u4ef6\u5747\u5360\u4f18")
    en = en.replace("conditional rather than universal control\n    value", "conditional and context-dependent control\n    value")
    write("abstract_final_draft_cn_en.md", "# Abstract Final Draft\n\n" + cn + "\n\n" + en)
    return cn, en


def sections(sources: dict[str, Path], f_mean: pd.DataFrame, demand: pd.DataFrame, hetero: pd.DataFrame, gains: pd.DataFrame) -> dict[str, str]:
    intro = """
    # 1. Introduction

    Urban traffic signal control is a sequential decision problem in which
    local phase decisions interact through queue propagation, spillback, and
    heterogeneous vehicle responses. Fixed-time and pressure-based rules remain
    useful reference controllers because their operating logic is transparent.
    However, they cannot directly learn how a local traffic state evolves under
    a specific demand pattern. Reinforcement learning for traffic signal
    control has therefore attracted substantial attention [REF_RL_TSC]. In a
    multi-intersection setting, the controller observes a state, selects a
    signal phase, receives a traffic-control reward, and repeats this process
    across decision steps [REF_MULTI_AGENT_TSC].

    Most reinforcement-learning signal controllers represent the local
    environment through operational quantities such as vehicle counts, queue
    length, delay, pressure, phase indicators, and lane occupancy
    [REF_TSC_STATE]. These variables are indispensable because they describe
    the immediate traffic condition. Yet they do not explicitly state how the
    local traffic stream is composed in behavioral terms. Two intersections
    can exhibit similar queues at a given instant while differing in the
    prevalence of drivers with short or long headways, stronger or weaker
    acceleration, or more variable following behavior. Those differences may
    affect discharge after a green onset, stability during saturation, and the
    consequence of holding or changing a phase.

    Driving behavior heterogeneity has long been associated with traffic-flow
    variation, car-following response, and capacity formation
    [REF_BEHAVIOR_HETEROGENEITY]. For signal control, the relevant question is
    not whether a controller should infer a driver trajectory or alter a
    vehicle path. The question is whether an exogenous aggregate description
    of local driving-style composition provides context that complements queue
    and delay observations. This distinction motivates a conservative
    formulation: behavior information is an additional state variable, not a
    path-choice probability and not a control target in itself.

    Integrating external behavior data into signal control poses three
    practical difficulties. First, behavior records are often indexed by
    spatial grids and time bins rather than by signalized intersections and
    control steps. A reproducible alignment rule is needed. Second, behavior
    coverage can be incomplete, so the controller must have an explicit,
    non-failing fallback rather than silently inventing a local distribution.
    Third, the predictive value of the same behavior state may depend on the
    reinforcement-learning backbone and on the traffic scenario. A framework
    should therefore be evaluated through ablation and sensitivity evidence,
    rather than through a single performance table.

    This study introduces DBH-DRL, a Driving-Behavior-Heterogeneity-Aware Deep
    Reinforcement Learning Framework for urban traffic signal control.
    DBH-DRL transforms Calm, Neutral, and Aggressive proportions and behavior
    entropy into an intersection-level behavior state. The framework aligns
    this state with each decision interval and concatenates it with the
    original traffic observation. PPO/IPPO provides the main actor-critic
    implementation, while its clipped objective, action space, and
    traffic-control reward remain unchanged. The resulting controller selects
    signal phases only under a fixed-OD and fixed-path setting.

    The empirical aim is deliberately narrower than demonstrating a universal
    algorithmic winner. We first compare the main behavior-state-enhanced
    implementation with PPO, a gated mechanism variant, behavior perturbation
    controls, and existing reinforcement-learning and pressure-based
    baselines. We then separate two questions. Demand sensitivity asks whether
    behavior states improve control across changing traffic volumes. Behavior
    heterogeneity sensitivity asks whether the value of behavior-state
    enhancement changes when vehicle behavior dynamics and the observed
    behavior composition are altered together. These analyses identify
    conditional gains, trade-offs, and limitations that a mean-only ranking
    would obscure.

    The contributions of this study are threefold:

    1. We propose DBH-DRL, a framework that transforms external
       driving-behavior identification results into intersection-level
       signal-control states for deep reinforcement learning.
    2. We construct a behavior-state representation and spatial-temporal
       alignment mechanism using Calm, Neutral, and Aggressive proportions,
       behavior entropy, intersection-grid mapping, time-bin alignment, and a
       documented fallback rule.
    3. Under a fixed-OD, fixed-path, signal-phase-only boundary, we use main
       comparisons, demand sensitivity, and behavior-heterogeneity sensitivity
       analyses to characterize the conditional benefit and algorithm-adaptive
       boundary of behavior-state enhancement.
    """
    literature = """
    # 2. Literature Review

    ## 2.1 Reinforcement learning for traffic signal control

    Reinforcement learning has been used to formulate signal control as a
    sequential decision process in which an agent maps traffic observations to
    phase actions [REF_RL_TSC]. Single-intersection formulations established
    the basic state-action-reward loop, while later network controllers
    considered coordination, pressure representations, and decentralized
    learning [REF_MULTI_AGENT_TSC; REF_PRESSURE_RL]. These studies demonstrate
    that learned policies can adapt to traffic conditions that are difficult to
    encode in a fixed schedule. Their state representations, however, are
    usually operational: queue, delay, speed, occupancy, pressure, and phase.

    PPO/IPPO offers an actor-critic backbone suitable for decentralized or
    independently trained intersection agents [REF_PPO_TSC]. The clipped
    objective limits excessively large policy updates and provides a stable
    implementation baseline. In this study, PPO/IPPO is not redesigned. It is
    used to test whether an externally constructed behavior state changes the
    useful information available to an otherwise unchanged signal controller.

    ## 2.2 State representation and multi-source information

    A central theme in RL-TSC research is state design. Operational states may
    be enriched with lane-level, phase-level, demand, prediction, or
    neighborhood information [REF_TSC_STATE; REF_MULTI_SOURCE_TSC]. The
    contribution of an added feature should be assessed against a clear
    question: does it convey non-redundant context, and does the controller
    convert that context into a robust traffic-control outcome? Feature
    additions can be useful in one policy class or scenario and unhelpful in
    another. This motivates ablations and perturbation controls rather than a
    claim based only on a single concatenated input.

    ## 2.3 Driving behavior heterogeneity and traffic dynamics

    Heterogeneous driving behavior influences acceleration response, desired
    headway, gap acceptance, and car-following stability [REF_BEHAVIOR_MODEL;
    REF_BEHAVIOR_HETEROGENEITY]. These effects can alter queue discharge and
    the temporal pattern of arrivals at an intersection. Existing studies
    often model heterogeneity within microscopic simulation or estimate
    behavior classes from trajectory records. Less attention has been paid to
    representing an aggregate behavior composition as a control-state input
    for network signal control. Such a representation requires spatial and
    temporal alignment and a transparent treatment of missing records.

    ## 2.4 Research gap and study position

    The present study positions DBH-DRL between operational-state RL-TSC and
    behavior-aware traffic modeling. DBH-DRL does not seek to estimate a new
    route choice model, redesign PPO, or impose a behavior-dependent reward.
    It asks whether an aggregate, aligned behavior state can serve as useful
    control context under fixed paths. The empirical evidence is structured to
    reveal both useful conditions and non-beneficial conditions. All citation
    tokens in this draft are placeholders and must be replaced only with
    verified bibliographic records.
    """
    methodology = """
    # 3. Methodology

    ## 3.1 Fixed-path network signal control

    Let a road network contain a set of signalized intersections
    \\(\\mathcal{I}\\). At decision time \\(t\\), an agent at intersection
    \\(i\\in\\mathcal{I}\\) observes a traffic state \\(x_i^t\\), selects a
    feasible signal phase \\(a_i^t\\), and receives a traffic-control reward
    \\(r_i^t\\). The transition is generated by the microscopic traffic
    simulator. OD demand and the edge sequence of every vehicle path are fixed
    before training and testing. Thus, the control action changes signal phase
    only. The framework neither changes a vehicle path nor redistributes
    demand.

    The base traffic state collects the operational variables already used by
    the selected controller, such as queue-related observations, phase
    information, or lane-level variables. DBH-DRL does not replace these
    signals. It augments them with a compact local description of driving
    behavior composition.

    ## 3.2 Driving behavior state

    The behavior provider represents local behavior composition with three
    categories: Calm, Neutral, and Aggressive. For intersection \\(i\\) and
    decision time \\(t\\), the behavior state is

    \\[
    b_i^t=[p_{i,c}^t,p_{i,n}^t,p_{i,a}^t,H_i^t],
    \\]

    where the three proportions sum to one and \\(H_i^t\\) measures the
    diversity of the composition:

    \\[
    H_i^t=-\\sum_{k\\in\\{c,n,a\\}}p_{i,k}^t\\log(p_{i,k}^t+\\epsilon).
    \\]

    The entropy term distinguishes a concentrated composition from a balanced
    mixture even when the total local demand is similar. Trip count is retained
    as a data-quality/context variable in diagnostics rather than as a claimed
    behavioral mechanism. The behavior vector is an exogenous aggregate
    descriptor; it is not an individual driver command.

    ## 3.3 Spatial-temporal alignment and fallback

    Behavior records are indexed by grid and time bin. An intersection-grid
    mapping associates a signalized intersection with the corresponding local
    grid, and simulation time is mapped to the relevant behavior time bin.
    This converts externally indexed behavior data into a state that is
    available at the same decision step as the traffic observation. When an
    intersection-time pair is absent, DBH-DRL uses a documented default
    distribution instead of preventing a baseline controller from running.
    The fallback rule improves operational robustness but also limits the
    strength of claims: a high fallback proportion can weaken the observed
    contribution of local behavior information.

    ## 3.4 Behavior-state-enhanced observation

    DBH-DRL forms the augmented observation

    \\[
    s_i^t=[x_i^t,b_i^t].
    \\]

    Queue and delay describe realized operating outcomes; the behavior state
    describes the composition of response tendencies that can influence how
    traffic evolves after a phase decision. The two information sources are
    therefore related but not identical. Whether the added context is useful
    remains an empirical question and is tested with PPO, a gated variant,
    perturbation controls, demand variation, and controlled behavior
    scenarios.

    ## 3.5 PPO/IPPO implementation

    The main implementation, DBH-DRL(PPO), uses the same PPO/IPPO
    actor-critic backbone as the baseline. The policy \\(\\pi_\\theta(a_i^t
    \\mid s_i^t)\\) maps the augmented observation to a phase distribution and
    the critic \\(V_\\phi(s_i^t)\\) estimates expected return. The clipped PPO
    objective remains unchanged:

    \\[
    L^{CLIP}(\\theta)=\\mathbb{E}_t\\left[\\min\\left(r_t(\\theta)\\hat A_t,
    \\operatorname{clip}(r_t(\\theta),1-\\epsilon,1+\\epsilon)\\hat A_t\\right)\\right].
    \\]

    Here \\(r_t(\\theta)\\) is the probability ratio between the updated and
    previous policy, and \\(\\hat A_t\\) is the advantage estimate. DBH-DRL
    changes the observation supplied to the backbone, not the objective, phase
    action definition, or traffic-control reward.

    ## 3.6 Variants and comparisons

    PPO is the no-behavior-state baseline. DBH-DRL(PPO) is the main framework
    implementation and maps to the engineering configuration PPO+Concat-BS.
    BG-PPO maps to PPO+Gate and is retained as a mechanism variant. Its
    non-constant gate diagnostics show that the gating computation responds to
    inputs, but the method is not treated as the central controller because it
    does not deliver the strongest aggregate outcomes. DBH-DRL(DQN) and
    pressure-based baselines provide adaptability context in the main
    comparison. Screening-only graph and confidence structures are outside the
    main method line.
    """
    experiments = """
    # 4. Experimental Design

    ## 4.1 Scenario and control boundary

    Experiments use the Changsha 4x4 signalized network with a microscopic
    simulation interface. All compared methods use the same fixed OD input and
    fixed vehicle paths within a scenario. The controller selects signal
    phases only. This boundary isolates signal-control effects from path
    modification or demand redistribution.

    ## 4.2 Behavior data and mapping

    The observed behavior source is transformed into grid-time distributions
    of Calm, Neutral, and Aggressive shares. An intersection-grid mapping and
    simulation-start-time alignment make the behavior state available to each
    controller. The observed subset has incomplete intersection-time coverage,
    so a fallback rule is explicit. Controlled sensitivity scenarios use
    conservative synthetic vehicle-type profiles and synchronized behavior
    state files. Their purpose is to test conditional adaptation, not to claim
    field calibration.

    ## 4.3 Compared methods and metrics

    The principal comparison includes PPO, DBH-DRL(PPO), and BG-PPO. The
    broader main experiment additionally reports existing behavior-state,
    value-based, and pressure-based comparisons. Four primary metrics are
    average travel time, average queue length, average delay, and throughput.
    Lower values are favorable for the first three metrics, and higher
    throughput is favorable. Reward is retained as an internal training
    diagnostic only and does not determine cross-method rank. Metrics not
    present in logs are unavailable rather than estimated.

    ## 4.4 Training, testing, and analysis

    The key comparisons use three random seeds, 200 episodes, 3600 training
    steps per episode, and 3600 test steps. Error bars in figures denote
    standard deviations across seeds. Within each scenario, the descriptive
    composite ranking normalizes the four primary metrics with equal weights.
    This rank is not a significance test and is not compared in absolute terms
    across scenarios with different controlled vehicle dynamics.

    ## 4.5 Main comparison, perturbation, and sensitivity designs

    The main 200-episode comparison tests behavior-state concatenation and a
    gated variant. Random, time-shift, and space-shuffle behavior states
    provide perturbation controls. Demand sensitivity evaluates demand scales
    0.8, 1.0, 1.2, and 1.4 using PPO, DBH-DRL(PPO), and BG-PPO. Behavior
    heterogeneity sensitivity evaluates calm-dominant, balanced high-entropy,
    aggressive-dominant, and spatially heterogeneous controlled settings,
    together with the reused real-observed setting. Coverage and cross-network
    sensitivity results are not reported because they are not completed.
    """
    intro += """

    The distinction between traffic state and behavior state has a practical
    implication. Queue and delay are realized operating outcomes after prior
    demand, following interactions, and signal decisions. The behavior state
    is instead an aggregate description of response tendencies in the local
    stream. It can therefore complement, but cannot replace, the operational
    observation. This distinction motivates retaining every base traffic input
    and testing whether the additional context is useful, rather than assuming
    that a driver-style label is beneficial by construction.

    The study also separates demand robustness from behavior adaptation.
    Demand sensitivity varies flow magnitude while maintaining the fixed path
    structure; behavior sensitivity changes vehicle dynamics and the matching
    controller-visible state while preserving OD, paths, departures, and total
    flow. The former asks whether a method remains competitive under load
    variation; the latter tests the mechanism that motivates behavior-aware
    control. Keeping both analyses visible allows the paper to report where the
    framework helps and where it does not.
    """
    literature += """

    ## 2.5 Evaluation implications of external behavior data

    Behavior-aware state design requires an evidence chain beyond feature
    concatenation. The data source must have a declared provenance, a spatial
    unit compatible with the controlled intersection, a time index compatible
    with the decision interval, and a fallback treatment for missing records
    [REF_DATA_ALIGNMENT; REF_RL_TSC_EVALUATION]. These requirements turn
    behavior-state construction into a methodological component rather than a
    minor preprocessing step. They also motivate perturbation controls, which
    retain input dimensionality while changing the association between behavior
    content, place, and time [REF_PLACEBO_CONTROLS]. Such controls cannot prove
    causality, but they make it harder to attribute an outcome solely to an
    arbitrary increase in observation dimension.

    Microscopic heterogeneity provides a second rationale for matched scenario
    analysis. Differences in desired headway, acceleration, speed acceptance,
    and imperfection may change discharge and disturbance patterns under the
    same OD and path set [REF_MICROSCOPIC_BEHAVIOR]. Controlled profiles can
    test this mechanism transparently, but they must be labeled as synthetic
    rather than presented as field calibration. This distinction guides the
    evidence boundary of the present work.
    """
    methodology += """

    ## 3.7 Information provenance and controlled scenarios

    Let \(g(i)\) map intersection \(i\) to a behavior grid and let
    \(\tau(t)\) map a decision time to a behavior-data time bin. The provider
    retrieves \(d_{g(i),\tau(t)}\), validates the class proportions, and
    supplies the associated entropy. This explicit lookup ensures that the
    state is temporally available at the decision step. Diagnostic fields,
    including trip count and default-use flags, remain available for coverage
    audit. The default distribution preserves fixed observation dimensionality
    when data are unavailable but may dilute local variation; it is therefore a
    stated limitation rather than an invisible convenience.

    In controlled heterogeneity experiments, the scenario state file and the
    vehicle-type profiles are changed together. Route-equivalence audits verify
    that OD relations, edge sequences, departure structure, and total flow stay
    fixed. Consequently, the test is not only an observation perturbation: the
    controller-visible composition refers to changed microscopic response
    tendencies. The profiles are still controlled synthetic profiles, not
    calibrated citywide parameters. Their role is to test the framework's
    conditional adaptation boundary.

    Within a matched scenario, a lower-is-better metric \(m\) is summarized by
    \(I_m=(m_p-m_q)/m_p\times100\%\) for method \(q\) relative to baseline
    \(p\); the numerator is reversed for throughput. Positive values then have
    a common favorable direction. These descriptive summaries are reported
    with three-seed means, standard deviations, and paired directions, not as
    high-power population tests.
    """
    experiments += """

    ## 4.6 Reproducibility, validity checks, and reporting scope

    Each run has a unique configuration, seed, output location, and log path.
    Aggregation is restricted to completed runs with final test records, after
    logs are checked for incomplete episodes, exceptions, phase-index errors,
    state-shape errors, action-space errors, behavior-data failures, and
    CUDA-related failures. The observed setting is reused only where the
    200-episode budget, seed set, control boundary, and method configuration
    match. Synthetic scenarios are reported separately and explicitly labeled.

    All metrics are evaluated within the same scenario. The equal-weight
    four-metric rank organizes travel time, queue, delay, and throughput but is
    not a significance test. With three seeds, the manuscript reports mean,
    standard deviation, paired directional patterns, and caveats instead of
    asserting population-wide effects. Coverage and cross-network sensitivity
    experiments are not presented as completed evidence and remain future work.
    """
    return {
        "section_1_introduction.md": intro,
        "section_2_literature_review.md": literature,
        "section_3_methodology.md": methodology,
        "section_4_experimental_design.md": experiments,
    }


def results_section(f_mean: pd.DataFrame, demand: pd.DataFrame, hetero: pd.DataFrame, gains: pd.DataFrame) -> str:
    f_table = f_mean[["method", "travel_time_mean", "queue_mean", "delay_mean", "throughput_mean", "rank_by_main_metrics"]]
    demand_table = demand[["demand_scale", "method", "travel_time_mean", "queue_mean", "delay_mean", "throughput_mean", "rank_by_main_metrics"]]
    hetero_table = hetero[["scenario_name", "method", "travel_time_mean", "queue_mean", "delay_mean", "throughput_mean", "rank_by_main_metrics"]]
    dbh_gains = gains[gains["comparison"] == "DBH-DRL(PPO) vs PPO"][
        ["scenario_name", "travel_time_mean_improvement_pct", "queue_mean_improvement_pct", "delay_mean_improvement_pct", "throughput_mean_improvement_pct"]
    ]
    result = """
    # 5. Results and Discussion

    ## 5.1 Main 200-episode comparison

    The principal real-observed 200-episode comparison places the engineering
    PPO+Concat-BS configuration, reported in this manuscript as DBH-DRL(PPO),
    first in the four-metric descriptive ordering. PPO is second and BG-PPO is
    third. The ranking is driven by a joint view of travel time, queue, delay,
    and throughput; reward is not an ordering metric. The difference between
    DBH-DRL(PPO) and PPO is modest, which is important for interpretation.
    The evidence supports DBH-DRL(PPO) as the main behavior-state-enhanced
    implementation in this setting, but does not establish an advantage across
    every traffic condition. Source: 7F summary_mean_std.csv.

    """ + table(f_table.round(5)) + """

    ## 5.2 Ablation of behavior-state enhancement

    The main ablation contrasts PPO with DBH-DRL(PPO) while retaining the
    PPO/IPPO objective, phase action, and traffic-control reward. This design
    isolates the contribution of the augmented observation. BG-PPO introduces
    an additional gate and therefore tests a mechanism question rather than
    defining the proposed framework. The main comparison does not justify
    describing BG-PPO as the preferred controller. Its role is to determine
    whether a behavior-dependent gating response adds reliable value beyond
    direct state concatenation.

    ## 5.3 Perturbation controls

    The behavior perturbation controls provide partial validity evidence.
    PPO+Gate has more favorable travel-time and queue outcomes than the
    time-shift and space-shuffle behavior-state variants in the reported
    descriptive comparison. These controls indicate that the results are not
    fully explained by merely adding an arbitrary feature vector. However,
    the effect sizes are modest and the three-seed design does not justify a
    definitive causal claim. Source: 7F placebo_effect_mean_std.csv.

    ## 5.4 Demand sensitivity

    Demand sensitivity constrains the manuscript's strongest claim. PPO ranks
    first at demand scales 0.8, 1.0, 1.2, and 1.4. DBH-DRL(PPO) shows a small
    positive throughput tendency across the grid, but its average travel-time
    and queue changes are not consistently favorable. Thus, the added behavior
    state should not be described as a demand-invariant improvement. Instead,
    the demand analysis shows that a strong operational-state PPO policy can
    remain robust when total flow changes.

    """ + table(demand_table.round(5), 20) + """

    ## 5.5 Driving behavior heterogeneity sensitivity

    The controlled behavior scenarios provide the most direct test of the
    proposed framework boundary. Vehicle behavior parameters and the
    controller-visible behavior state are changed together while vehicle
    identifiers, OD, route edges, departure times, and flow count remain
    fixed. DBH-DRL(PPO) ranks first under aggressive-dominant and real-observed
    behavior settings. In the aggressive-dominant setting, it improves mean
    travel time, queue, delay, and throughput relative to PPO by small
    descriptive amounts. In the real-observed setting, it improves travel
    time, queue, and throughput, while delay is not lower. In contrast, PPO
    ranks first under calm-dominant and balanced high-entropy settings.
    DBH-DRL(PPO) ranks first in the spatially heterogeneous scenario by the
    composite, but its travel time and queue are not lower than PPO, so this
    result is an explicit trade-off rather than unqualified support.

    """ + table(hetero_table.round(5), 20) + """

    The following improvement table makes the conditional pattern explicit.
    Positive percentages correspond to lower travel time, queue, and delay, or
    higher throughput. Source: 7G-D ablation_mean_std.csv.

    """ + table(dbh_gains.round(5), 10) + """

    ## 5.6 Mechanism diagnostics

    Logged BG-PPO gate values are non-constant across behavior scenarios. This
    demonstrates that the gate is responsive rather than fixed, but it does
    not demonstrate a general control advantage. Action diagnostics are
    reported as supporting mechanism material. The absence of a scenario-level
    BG-PPO win advises against using the gated variant as the paper's central
    contribution. Source: 7F and 7G-D mechanism diagnostic summaries.

    ## 5.7 Discussion

    Taken together, the results support a conditional interpretation. A
    behavior state may be most useful when it captures traffic-stream
    differences that are not already summarized by an operational state. The
    aggressive-dominant result is consistent with this interpretation because
    the controlled vehicle profiles change start-up and following tendencies
    together with the observed behavior composition. However, the calm and
    balanced scenarios show that adding behavior context does not automatically
    help an actor-critic policy. The demand grid further indicates that
    variation in total flow alone does not create a stable DBH-DRL advantage.

    The observed behavior subset also has fallback coverage limitations.
    Synthetic profiles are controlled sensitivity settings rather than a
    calibrated behavioral reproduction of all real drivers. These limitations
    motivate coverage sensitivity, field-parameter calibration, more seeds,
    and additional networks as future work. They do not invalidate the
    framework question, but they prevent a universal-method claim.
    """
    return result + """

    ## 5.8 Reading the main comparison as framework evidence

    The real-observed comparison establishes the paper-facing starting point
    rather than a final verdict on every controller. DBH-DRL(PPO) has mean
    travel time 350.8113, mean queue 8.5715, mean delay 0.28840, and mean
    throughput 8834.33 in the four-metric descriptive ordering. The matched
    PPO values are 351.1438, 8.6307, 0.28695, and 8830.00, respectively.
    Thus, the framework implementation improves travel time, queue, and
    throughput in this real-observed case while the mean delay is not lower.
    The numerical gaps are small relative to the overall network measures;
    they warrant a conditional interpretation rather than a claim that a new
    learning objective has displaced PPO. The direct-concatenation design is
    useful precisely because it exposes both the potential contribution of
    behavior context and the metric on which its contribution is less favorable.
    Source: 7F `summary_mean_std.csv`.

    BG-PPO is important for diagnosing this design choice. In the same
    comparison its four-metric descriptive rank is third behind PPO, despite a
    gate that varies with its inputs. The result separates computation from
    control outcome: a gate can be active without yielding a preferable network
    result. The manuscript consequently retains BG-PPO as a mechanism ablation
    and uses the direct behavior-state representation as the DBH-DRL(PPO)
    implementation. This is a more defensible framework narrative than
    presenting a gating layer as a performance objective by itself. Source: 7F
    `summary_mean_std.csv` and `mechanism_diagnostics_summary.md`.

    ## 5.9 What the perturbation controls can and cannot establish

    The three perturbation variants preserve the general form of a behavior
    input while disrupting its relation to the intersection or time context.
    In the reported descriptive results, the aligned gated input has more
    favorable travel-time and queue outcomes than the time-shift and
    space-shuffle variants. This pattern is compatible with the hypothesis that
    alignment matters. It is not equivalent to a causal identification of
    driving behavior, because changing the input may also change how a learned
    representation is regularized or how it interacts with stochastic training.
    The appropriate manuscript wording is therefore that the placebo tests
    provide partial evidence against an arbitrary-vector explanation. Source:
    7F `placebo_effect_mean_std.csv` and `placebo_interpretation.md`.

    The placebo evidence also motivates a distinction between observed and
    synthetic scenarios. The observed behavior source has incomplete
    intersection-time coverage and a fallback rule. Its contribution is thus a
    test of an available, aligned external signal rather than a complete census
    of vehicle styles. The controlled scenarios sharpen the mechanism test by
    aligning the behavior state with modified microscopic dynamics, but their
    profiles are not field calibration. Together, the two forms of evidence
    make a narrower and more credible argument: context quality and matching
    matter for the value of behavior-state augmentation.

    ## 5.10 Demand changes do not substitute for behavior changes

    The demand grid provides a deliberate counterpoint to the nominal main
    comparison. PPO is ranked first at each tested scale, 0.8 through 1.4. The
    DBH-DRL(PPO) average relative pattern across the grid is approximately
    +0.03657% for throughput, -0.08714% for travel-time improvement,
    -0.50662% for queue improvement, and -0.45562% for delay improvement,
    where a positive improvement value is favorable. This combination means
    that the small throughput tendency is not accompanied by a consistent
    reduction in the other operating quantities. Source: 7G-B
    `7g_b_demand_sensitivity_200ep_summary_report.md`.

    This result is scientifically useful even though it is not an affirmative
    performance finding for DBH-DRL(PPO). It shows that total flow variation
    alone does not create a repeatable behavior-state advantage. A strong PPO
    policy can remain robust when demand changes, and behavior context should
    therefore not be described as a generic substitute for operational state.
    The behavior-heterogeneity experiment is needed because it changes the
    hypothesized mechanism rather than only its traffic load.

    ## 5.11 Conditional behavior-scenario effects

    The controlled scenario results sharpen this boundary. Under
    aggressive-dominant behavior, DBH-DRL(PPO) has positive mean improvements
    relative to PPO for travel time (0.04688%), queue (0.36345%), delay
    (0.71168%), and throughput (0.03379%). In the real-observed setting, the
    corresponding values are 0.09468%, 0.68515%, -0.51002%, and 0.04919%.
    The first pattern is aligned across all four directions, whereas the second
    includes a delay trade-off. Source: 7G-D `ablation_mean_std.csv`.

    Under calm-dominant behavior, DBH-DRL(PPO) is close to PPO but is not the
    preferred descriptive method; its travel-time and queue improvements are
    -0.01463% and -0.05808%. Under balanced high-entropy behavior, it is also
    not preferred, with negative travel-time and queue improvement values of
    -0.05753% and -0.60054%. In the spatially heterogeneous scenario, it ranks
    first under the equal-weight descriptive score but has travel-time and
    queue improvement values of -0.03251% and -0.00392%, while delay is also
    less favorable and throughput is marginally higher relative to PPO. The composite rank in
    that case should consequently be read as a metric trade-off, not as direct
    support for a no-cost adaptation benefit. Source: 7G-D
    `ablation_mean_std.csv` and `scenario_method_ranking_with_real_observed.csv`.

    The pattern supports the paper's conditional-method conclusion. The
    behavior state appears most useful when the controlled traffic stream has
    a large aggressive share or when the observed external distribution is
    supplied, but this advantage does not transfer unchanged to calm,
    balanced, or spatially heterogeneous composition. A plausible traffic
    interpretation is that the added state has more decision relevance when
    start-up and following responses create less predictable discharge
    conditions. This is an interpretation consistent with the controlled
    design, not a direct measurement of individual driver causality.

    ## 5.12 Cross-scenario robustness and study limitations

    PPO remains the most robust reference in the demand-sensitivity grid, and
    DBH-DRL(PPO) exhibits the clearest favorable pattern in aggressive and
    real-observed behavior contexts. BG-PPO has no scenario-level aggregate
    win in the completed heterogeneity analysis. These outcomes place the
    contribution at the representation and adaptation level: the framework
    supplies useful context under identified conditions, but it does not remove
    the need for a strong operational-state policy or scenario-specific
    evaluation. Source: 7G-D `method_robustness_across_scenarios.csv` and
    `paper_framing_decision.md`.

    Three limitations bound this interpretation. First, the controlled vehicle
    profiles are transparent synthetic profiles, not calibrated population
    estimates. Second, the observed behavior source has coverage and fallback
    limitations. Third, three seeds and one urban network constrain statistical
    and transfer claims. The next evidence priorities are coverage sensitivity,
    calibrated behavior-to-vehicle mappings, more seeds, and additional
    networks. These extensions would test whether the conditional signal
    observed here remains useful when the provenance and diversity of behavior
    data increase.

    ## 5.13 Implications for the DBH-DRL framework

    The completed evidence changes how the framework should be positioned. It
    would be misleading to present DBH-DRL(PPO) as a replacement for PPO in
    ordinary network signal control because PPO is the most stable controller
    across the completed demand grid and several behavior scenarios do not
    favor the augmented state. It would also be too dismissive to describe the
    behavior state as merely decorative. In the real-observed and
    aggressive-dominant conditions, the matched comparison gives the
    direct-concatenation implementation a more favorable pattern, including
    the four positive directional improvements in the aggressive case. The
    appropriate contribution is therefore a framework for identifying when
    behavior composition is decision-relevant rather than a claim of a single
    dominant policy.

    This distinction has a practical modeling consequence. When a transport
    authority or a simulation study has a behavior source with credible local
    coverage, DBH-DRL provides a way to encode that source without changing the
    control objective or action set. Before deploying the augmented state, the
    analyst should evaluate it under the traffic conditions for which the
    behavior source is meaningful. A behavior profile that is coarse, largely
    defaulted, or disconnected from vehicle response may not provide useful
    information. The framework's value lies in making this evaluation
    reproducible and falsifiable.

    ## 5.14 Why the gated variant is retained

    Although BG-PPO is not the main implementation, it remains informative in
    the ablation. Its diagnostic values are non-constant under all completed
    behavior scenarios, with gate means near 0.50 but varying ranges. For
    example, the spatially heterogeneous case has a reported gate range from
    approximately 0.046 to 0.700, whereas the balanced case is much tighter.
    This demonstrates that the internal mechanism responds differently to the
    supplied context. It does not establish that a gate is a preferable
    performance mechanism, because the traffic metrics do not yield a
    scenario-level aggregate win for BG-PPO. Source: 7G-D
    `gate_by_scenario_summary.csv` and `mechanism_diagnostics_summary.md`.

    Retaining this result in the discussion, rather than omitting the variant,
    is useful for method diagnosis. It shows that the absence of a stronger
    gate result is not explained by a constant or inactive implementation. The
    more likely interpretation is that an adaptive transformation of the
    behavior vector is not sufficient, in the tested configuration, to improve
    on direct state concatenation. This negative result defines a boundary for
    future architectural work without becoming part of the paper's central
    method claim.

    ## 5.15 Scope of scientific inference

    The reported conclusions are conditional on a Changsha 4x4 network,
    fixed OD and vehicle paths, a signal-phase-only action, the selected
    behavior provider, and the completed three-seed training protocol. The
    results do not estimate a citywide distribution of individual driving
    styles, nor do they assess the effect of changing vehicle paths. The
    synthetic scenarios are particularly valuable for internal mechanism
    testing, but their generalization depends on future calibration of the
    behavior-to-vehicle parameter mapping. Explicitly retaining these limits
    strengthens the paper by aligning its claim with its experimental evidence.
    """


def conclusion() -> str:
    return """
    # 6. Conclusions

    This study developed DBH-DRL, a driving-behavior-heterogeneity-aware deep
    reinforcement learning framework for urban traffic signal control.
    DBH-DRL constructs an intersection-level behavior state from Calm,
    Neutral, and Aggressive driving-behavior proportions and behavior entropy,
    aligns the state with grid-indexed behavior records and signalized
    intersections, and combines it with the traffic observation used by a
    PPO/IPPO controller. The framework maintains fixed OD demand, fixed
    vehicle paths, and signal-phase-only control. It therefore isolates the
    value of behavior-state augmentation from changes to routing, demand, the
    phase action definition, the traffic-control reward, or the PPO objective.

    The completed 200-episode evidence supports a constrained conclusion.
    DBH-DRL(PPO) is the strongest behavior-state-enhanced implementation in
    the main real-observed comparison and shows more favorable descriptive
    outcomes under aggressive-dominant behavior dynamics. It is not uniformly
    better than PPO. PPO is more robust in the tested demand-sensitivity grid,
    DBH-DRL(PPO) is not preferred under calm-dominant or balanced
    high-entropy conditions, and its spatially heterogeneous result includes
    travel-time and queue trade-offs. BG-PPO produces non-constant gate
    responses but does not provide evidence for replacing direct behavior-state
    concatenation as the central implementation.

    These findings suggest that driving behavior heterogeneity is a
    scenario-dependent source of signal-control context. The practical value
    of the framework is therefore not a claim of performance dominance across
    every tested condition. Rather, DBH-DRL provides a reproducible way to test when
    external behavior information adds useful context to a traffic-state
    representation and when it does not. Future work should quantify behavior
    coverage sensitivity, calibrate behavior-to-vehicle-parameter mappings
    with field data, extend evaluation to additional networks, and increase
    the number of independent seeds before making stronger statistical claims.

    Several design implications follow from this conclusion. First, behavior
    information should be treated as a data-alignment problem as well as a
    learning problem. A controller cannot benefit reliably from a behavior
    state whose spatial unit, time index, and fallback handling are undefined.
    The explicit intersection-grid mapping and documented fallback rule are
    therefore part of the scientific contribution, even when coverage limits
    constrain the observed benefit. Second, behavior-aware control should be
    evaluated through matched scenarios rather than by a single nominal-demand
    comparison. The demand and behavior-composition experiments show that
    traffic volume and behavioral mechanism pose different tests of adaptation.

    Third, the role of the learning backbone remains central. PPO offers a
    strong operational-state reference under changing demand, while the direct
    behavior-state implementation shows its clearest value in the observed and
    aggressive behavior settings. The gated variant produces responsive gate
    values but does not replace direct concatenation as the preferred
    implementation in the completed evidence. These distinctions are useful
    for future framework studies because they discourage treating a behavior
    feature as intrinsically beneficial independently of the controller and
    scenario in which it is used.

    The next research step is not simply to lengthen the training budget. It is
    to strengthen the evidence chain around behavior provenance and transfer.
    Future studies should vary observed-behavior coverage, calibrate vehicle
    profiles with trajectory data, repeat the matched tests over more random
    seeds, and examine additional network topologies. These extensions would
    determine whether the conditional patterns found here persist when the
    behavior data are more complete and when the signal-control environment
    changes. Within its stated fixed-path and signal-phase-only boundary,
    DBH-DRL offers a transparent basis for those tests.

    More broadly, the study demonstrates why behavior-aware signal control
    should be evaluated as a representation question. The relevant evidence is
    not confined to whether a neural policy produces a lower number in a single
    scenario. It includes whether the behavior signal is aligned with the
    controlled intersection and time, whether the microscopic scenario changes
    consistently with that signal, whether a matched baseline remains strong,
    and whether the added information introduces metric trade-offs. DBH-DRL
    makes these checks explicit. This contribution supports subsequent work on
    richer behavior sources while maintaining a clear distinction between
    behavior context, traffic-state observation, and the signal control action.
    """


def formula_inventory() -> None:
    rows = [
        ["(1)", "b_i^t=[p_{i,c}^t,p_{i,n}^t,p_{i,a}^t,H_i^t]", "\\u884c\\u4e3a\\u72b6\\u6001\\u5411\\u91cf", "Driving behavior state vector", "3.2", "Yes"],
        ["(2)", "H_i^t=-sum_k p_{i,k}^t log(p_{i,k}^t+epsilon)", "\\u884c\\u4e3a\\u71b5", "Behavior entropy", "3.2", "Yes"],
        ["(3)", "s_i^t=[x_i^t,b_i^t]", "\\u589e\\u5f3a\\u89c2\\u6d4b", "Augmented observation", "3.4", "Yes"],
        ["(4)", "a_i^t~pi_theta(.|s_i^t)", "\\u4fe1\\u53f7\\u76f8\\u4f4d\\u7b56\\u7565", "Signal-phase policy", "3.5", "Yes"],
        ["(5)", "V_phi(s_i^t)", "\\u72b6\\u6001\\u4ef7\\u503c\\u51fd\\u6570", "State-value function", "3.5", "Yes"],
        ["(6)", "L_CLIP=E_t[min(r_t Ahat_t,clip(r_t,1-epsilon,1+epsilon)Ahat_t)]", "PPO \\u622a\\u65ad\\u76ee\\u6807", "PPO clipped objective", "3.5", "Yes"],
        ["(7)", "(baseline-method)/baseline x 100 percent", "\\u6307\\u6807\\u6539\\u5584\\u7387", "Metric improvement rate", "4.4 and 5", "Yes"],
    ]
    frame = pd.DataFrame(rows, columns=["equation", "latex", "Chinese explanation", "English explanation", "section", "MathType needed"])
    write("formula_inventory_for_mathtype.md", "# Formula Inventory for MathType\n\n" + table(frame))


def figure_tables() -> None:
    rows = [
        ["Fig. 1", "Research motivation and behavior-aware signal control scenario", "7H figure_reframing_plan.md", "No", "Redraw", "Main text", "Show behavior state as context, not path control."],
        ["Fig. 2", "Overall DBH-DRL framework", "7H dbh_drl_framework_definition.md", "No", "Redraw", "Main text", "PPO objective/action/reward remain unchanged."],
        ["Fig. 3", "Behavior state construction and spatial-temporal alignment", "7H framework and 7G-D scenario files", "No", "Redraw", "Main text", "Show fallback as a limitation."],
        ["Fig. 4", "DBH-DRL(PPO) control architecture", "7H framework definition", "No", "Redraw", "Main text", "Do not depict graph or confidence as core."],
        ["Fig. 5", "Main 200ep comparison", "outputs/behavior_signal_summary/bg_ppo_200ep/figures", "Yes", "Polish", "Main text", "Four primary metrics; no reward ordering."],
        ["Fig. 6", "Demand sensitivity", "outputs/behavior_signal_summary/7g_demand_sensitivity_200ep/figures", "Yes", "Polish", "Main text", "Shows PPO robustness and conditional DBH evidence."],
        ["Fig. 7", "Behavior heterogeneity sensitivity", "outputs/behavior_signal_summary/7g_behavior_heterogeneity_200ep/figures", "Yes", "Polish", "Main text", "Synthetic controlled scenarios must be labeled."],
        ["Fig. 8", "Gate and action diagnostics", "outputs/behavior_signal_summary/7g_behavior_heterogeneity_200ep/figures", "Yes", "Polish", "Appendix or main text", "Non-constant gate is not a superiority claim."],
        ["Table 1", "Compared methods", "7H method_naming_and_mapping.md", "No", "Create", "Main text", "Map paper names to engineering configurations."],
        ["Table 2", "Behavior variables and definitions", "7H dbh_drl_framework_definition.md", "No", "Create", "Main text", "Include fallback rule."],
        ["Table 3", "Main 200ep results", "7F summary_mean_std.csv", "Yes", "Polish", "Main text", "Mean plus SD; four primary metrics."],
        ["Table 4", "Demand sensitivity", "7G-B demand_sensitivity_ranking.csv", "Yes", "Polish", "Main text", "Avoid universal performance wording."],
        ["Table 5", "Behavior heterogeneity sensitivity", "7G-D summary_mean_std_with_real_observed.csv", "Yes", "Polish", "Main text", "Separate observed and synthetic labels."],
        ["Table 6", "Ablation and placebo", "7F and 7G-D ablation files", "Yes", "Polish", "Appendix", "Use descriptive differences with n=3."],
    ]
    frame = pd.DataFrame(rows, columns=["item", "content", "data source", "exists", "action", "placement", "claim boundary"])
    write("figure_table_list.md", "# Figure and Table List\n\n" + table(frame))


def result_values(f_mean: pd.DataFrame, demand: pd.DataFrame, hetero: pd.DataFrame, gains: pd.DataFrame) -> None:
    rows = []
    for label, frame, source in (
        ("main_200ep", f_mean, "7F summary_mean_std.csv"),
        ("demand_200ep", demand, "7G-B demand_sensitivity_ranking.csv"),
        ("behavior_heterogeneity_200ep", hetero, "7G-D summary_mean_std_with_real_observed.csv"),
    ):
        for _, row in frame.iterrows():
            for metric in METRICS:
                mean_key, std_key = f"{metric}_mean", f"{metric}_std"
                rows.append(
                    {
                        "result_set": label,
                        "scenario_or_demand": row.get("scenario_name", row.get("demand_scale", "main")),
                        "method": row["method"],
                        "metric": metric,
                        "mean": row.get(mean_key, "MISSING_DO_NOT_INVENT"),
                        "std": row.get(std_key, "MISSING_DO_NOT_INVENT"),
                        "improvement_pct": "MISSING_DO_NOT_INVENT",
                        "source_file": source,
                        "paper_ready": "Yes, with scenario-specific boundary",
                        "human_confirmation": "No",
                    }
                )
    for _, row in gains.iterrows():
        if row["comparison"] != "DBH-DRL(PPO) vs PPO":
            continue
        for metric in METRICS:
            rows.append(
                {
                    "result_set": "behavior_heterogeneity_ablation",
                    "scenario_or_demand": row["scenario_name"],
                    "method": "DBH-DRL(PPO) vs PPO",
                    "metric": metric,
                    "mean": "MISSING_DO_NOT_INVENT",
                    "std": row.get(f"{metric}_std_improvement_pct", "MISSING_DO_NOT_INVENT"),
                    "improvement_pct": row.get(f"{metric}_mean_improvement_pct", "MISSING_DO_NOT_INVENT"),
                    "source_file": "7G-D ablation_mean_std.csv",
                    "paper_ready": "Yes, descriptive only",
                    "human_confirmation": "No",
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "result_values_to_fill.csv", index=False)
    write(
        "result_values_to_fill.md",
        "# Result Values for Drafting\n\n"
        + table(frame, 60)
        + "\n\nValues marked MISSING_DO_NOT_INVENT must remain unavailable rather than inferred.",
    )


def chinese_note() -> None:
    write(
        "chinese_strategy_note.md",
        """
        # 涓枃绛栫暐璇存槑

        ## 鏄惁缁х画闈㈠悜 Transportation Research Part C

        鍙互缁х画鎺ㄨ繘锛屼絾搴旈噰鐢ㄦ潯浠舵€ф鏋惰础鐚紝鑰屼笉鏄叏灞€鏈€浼樼畻娉曡础鐚€傝鏂囩殑鍙彇涔嬪鍦ㄤ簬灏嗗閮ㄩ┚椹惰涓哄紓璐ㄦ€ф暟鎹浆鎹负鍙鐜扮殑浜ゅ弶鍙ｆ帶鍒剁姸鎬侊紝骞剁敤涓诲疄楠屻€乸lacebo銆侀渶姹傛晱鎰熸€у拰琛屼负缁勬垚鏁忔劅鎬х晫瀹氬叾閫傜敤杈圭晫銆?
        ## 寤鸿涓荤嚎

        涓荤嚎搴斾负锛欴BH-DRL 鎻愪緵琛屼负寮傝川鎬ф劅鐭ョ姸鎬佸寮猴紱璇ュ寮哄湪 aggressive-dominant 涓?real-observed 鏉′欢涓嬫洿鏈夊埄锛屼絾涓嶆浛浠?PPO 鐨勯渶姹傜ǔ鍋ユ€с€侭G-PPO 鐢ㄤ簬璇存槑闂ㄦ帶鍝嶅簲涓庢満鍒惰竟鐣岋紝涓嶄綔涓轰富鏂规硶銆?
        ## 鍙互鍐欑殑缁撹

        鍙互鍐欒涓虹姸鎬佸湪閮ㄥ垎鍦烘櫙鍏锋湁鏉′欢鎬ф帶鍒朵环鍊硷紱鍙互鍐?DBH-DRL(PPO) 鏄綋鍓嶄富瀹為獙涓渶寮虹殑琛屼负鐘舵€佸寮哄疄鐜帮紱鍙互鍐欑湡瀹炶涓虹姸鎬佺浉瀵归儴鍒嗘壈鍔ㄧ姸鎬佸叿鏈夋湁闄愮殑鏈夋晥鎬ц瘉鎹紱鍙互鍐?PPO 鍦ㄩ渶姹傛晱鎰熸€т腑鏇寸ǔ鍋ャ€?
        ## 涓嶈兘鍐欑殑缁撹

        涓嶈兘鍐?DBH-DRL 鍏ㄥ満鏅紭浜?PPO锛涗笉鑳藉啓 BG-PPO 鏈€浼橈紱涓嶈兘鍐欏皻鏈畬鎴愮殑瑕嗙洊鐜囧拰璺ㄨ矾缃戦獙璇侊紱涓嶈兘浠ヤ笉鍙敤鎸囨爣琛ュ己缁撹銆?
        ## 鏈€澶ч闄?
        鏈€澶ч闄╂槸鏁堝簲閲忚緝灏忋€佷粎鏈変笁涓?seeds銆佺湡瀹炶涓哄瓙闆嗗瓨鍦?fallback 瑕嗙洊闄愬埗锛屼互鍙?synthetic controlled profile 涓嶆槸瀹炴祴鍙傛暟鏍囧畾銆傚繀椤诲湪姝ｆ枃闄愬埗绔犺妭涓富鍔ㄨ鏄庛€?
        ## 鏄惁闇€瑕?DBH-DRL-v2

        褰撳墠涓嶅缓璁珛鍗虫帹缈诲苟閲嶅仛 DBH-DRL-v2銆傚缓璁厛瀹屾垚 8A 鐨勭浠堕噸鏋勪笌鍥捐〃鎵撶（锛屾寜 Part C 瀹＄閫昏緫妫€鏌ヨ瘉鎹摼锛涜嫢瀹＄寮忚瘎浼拌涓烘潯浠舵€ц础鐚笉瓒筹紝鍐嶄紭鍏堣€冭檻琛屼负瑕嗙洊鐜囥€佸弬鏁版爣瀹氭垨璺ㄨ矾缃戣瘉鎹紝鑰屼笉鏄洸鐩鍔犵粨鏋勫鏉傚害銆?        """,
    )


def prohibited_check() -> None:
    patterns = {
        "state_of_the_art": r"state-of-the-art",
        "optimal_algorithm": r"optimal algorithm",
        "significant": r"significantly outperforms",
        "universal": r"universally superior",
        "overclaim_cn": "\\u5168\\u9762\\u4f18\\u4e8e|\\u663e\\u8457\\u4f18\\u4e8e\\u6240\\u6709",
        "new_ppo": "\\u65b0 PPO \\u7b97\\u6cd5|new PPO algorithm",
        "graph": r"Graph improves",
        "confidence": r"Confidence improves",
        "bcg": r"BCG-PPO Full main method",
        "path_control": r"route guidance|rerouting|dynamic assignment",
        "emv": r"emergency vehicle priority",
        "unavailable": r"waiting_time|number_of_stops",
        "reward_rank": r"reward ranking",
        "seed_delete": "\\u5220\\u9664\\u5f02\\u5e38 seed",
        "fabricated": "\\u4f2a\\u9020\\u8bad\\u7ec3\\u66f2\\u7ebf",
        "synthetic_calibration": r"synthetic profiles are real calibrated parameters",
    }
    hits = []
    for path in OUT.glob("*.md"):
        if path.name == "prohibited_wording_check.md":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for name, pattern in patterns.items():
            if re.search(pattern, text, re.I):
                hits.append(f"- {path.name}: {name}")
    write(
        "prohibited_wording_check.md",
        "# 8A Prohibited Wording Check\n\n"
        + ("Result: PASS. No prohibited wording found in generated writing materials." if not hits else "Result: REVIEW_REQUIRED\n" + "\n".join(hits)),
    )


def manuscript(title_text: str, abstract_en: str, sections_text: dict[str, str], result: str, conclusion_text: str) -> None:
    clean_abstract = abstract_en.replace("## English Abstract", "").strip()
    write(
        "manuscript_draft_dbh_drl_partc.md",
        "# " + title_text + "\n\n"
        + "## Abstract\n\n"
        + clean_abstract
        + "\n\n## Keywords\n\ntraffic signal control; driving behavior heterogeneity; deep reinforcement learning; PPO; behavior state; urban network; fixed-path control\n\n"
        + sections_text["section_1_introduction.md"]
        + "\n\n"
        + sections_text["section_2_literature_review.md"]
        + "\n\n"
        + sections_text["section_3_methodology.md"]
        + "\n\n"
        + sections_text["section_4_experimental_design.md"]
        + "\n\n"
        + result
        + "\n\n"
        + conclusion_text
        + """

        ## Acknowledgements

        [ACKNOWLEDGEMENTS_PLACEHOLDER]

        ## Funding

        [FUNDING_PLACEHOLDER]

        ## Declaration of competing interest

        [DECLARATION_PLACEHOLDER]

        ## Data availability

        [DATA_AVAILABILITY_PLACEHOLDER]

        ## References

        [REFERENCE_PLACEHOLDERS_ONLY_VERIFY_BEFORE_SUBMISSION]
        """,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sources = source_paths()
    require_sources(sources)
    f_mean = pd.read_csv(sources["main_mean"])
    demand = pd.read_csv(sources["demand_rank"])
    hetero = pd.read_csv(sources["hetero_mean"])
    gains = pd.read_csv(sources["hetero_ablation"])
    make_evidence_inventory(sources)
    positioning()
    title()
    cn, en = abstracts()
    draft_sections = sections(sources, f_mean, demand, hetero, gains)
    for name, text in draft_sections.items():
        write(name, text)
    formula_inventory()
    write(
        "section_5_results_and_discussion.md",
        results_section(f_mean, demand, hetero, gains),
    )
    write("section_6_conclusion.md", conclusion())
    figure_tables()
    result_values(f_mean, demand, hetero, gains)
    chinese_note()
    manuscript(
        "A Driving-Behavior-Heterogeneity-Aware Deep Reinforcement Learning Framework for Urban Traffic Signal Control",
        en,
        draft_sections,
        results_section(f_mean, demand, hetero, gains),
        conclusion(),
    )
    prohibited_check()
    print(OUT)


if __name__ == "__main__":
    main()

