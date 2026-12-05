# 信号控制与驾驶行为异质性文献学习矩阵

生成日期：2026-06-07

本矩阵用于重构论文写法，不直接生成参考文献条目。正式投稿前仍需通过 EndNote / DOI / publisher 页面核验。

| 文献线索 | 代表文献 / 来源 | 论文写法可学习点 | 对本文改写的启发 |
| --- | --- | --- | --- |
| MaxPressure 信号控制 | Varaiya, *Max pressure control of a network of signalized intersections*, Transportation Research Part C, 2013, DOI: 10.1016/j.trc.2013.08.014. Web source: ResearchGate / TR-C PDF mirror. | 从路网排队系统、turn movement、stage、saturation flow、稳定性和吞吐能力出发，而不是从算法模块出发。 | 方法部分必须先定义信号控制对象、相位、movement、队列和控制目标，再定义 RL。 |
| 工程可实施 MaxPressure | *Max-pressure signal control with cyclical phase structure*, Transportation Research Part C, 2020. | 将理论控制器转化为工程可用相位周期结构，强调实际约束。 | 本文必须说明仅信号控制、固定 route、固定相位动作空间，避免被误读为路径诱导或不可实施策略。 |
| PressLight | Wei et al., *PressLight: Learning Max Pressure Control to Coordinate Traffic Signals in Arterial Network*, KDD 2019, DOI: 10.1145/3292500.3330949. | 把 RL reward/state 与交通工程 MaxPressure 理论挂钩，指出 heuristic reward/state 会导致敏感性和长学习过程。 | 本文不能只写“拼接行为状态”，要说明行为状态补充了 queue/pressure 不能表达的排队消散不确定性。 |
| CoLight | Wei et al., *CoLight: Learning Network-level Cooperation for Traffic Signal Control*, CIKM 2019 / arXiv:1905.05717. | 先讲网络级协同需求，再引入图注意力；算法结构服务于交通系统问题。 | 本文没有做图协同，因此不应写成网络协同算法论文，而应定位为行为状态感知增强和算法适配评估。 |
| LibSignal benchmark | Mei et al., *LibSignal: An Open Library for Traffic Signal Control*, arXiv:2211.10649. | 强调统一接口、统一 simulator、统一指标、公平 benchmark。 | 本文最强的实证卖点是统一固定需求、仅信号控制、统一训练预算的行为状态 benchmark。 |
| 信号控制综述 | *A Critical Review of Traffic Signal Control and a Novel Unified View of RL and MPC Approaches*, arXiv:2211.14426. | 综述通常按控制范式和问题结构组织，而不是简单罗列算法。 | 文献综述应分为固定配时/感应/压力/RL/行为异质性/benchmark 六块。 |
| 驾驶行为与交通流稳定性 | timid/aggressive driving behavior lattice hydrodynamic / car-following / continuum model papers. | 行为差异会影响交通流稳定性，但 aggressive 与 timid 的作用不一定简单单调。 | 论文中不能写“激进驾驶必然更差”，应写“改变队列消散和扰动风险，需由实验检验”。 |
| 信号交叉口行为 | *Driving Behavior at Signalized Intersections Operating under Disordered Traffic Conditions*, Transportation Research Record, 2021. | 信号交叉口下驾驶行为与交通组成、冲突和安全运行相关。 | 可用于支撑“驾驶行为异质性与信号交叉口运行状态相关”，但不能替代本文数据实证。 |
| 饱和流率和排队消散 | FHWA signalized intersections guide / traffic flow at signalized intersections. | 信号交叉口容量、排队消散和饱和流率是信号控制评价核心。 | 行为状态应围绕启动损失、队列消散、饱和流率不确定性来解释。 |

## 改写时应形成的引用占位

1. `[CITATION_NEEDED: MaxPressure Varaiya TRC 2013]`
2. `[CITATION_NEEDED: cyclic max-pressure TRC 2020]`
3. `[CITATION_NEEDED: PressLight KDD 2019]`
4. `[CITATION_NEEDED: CoLight CIKM 2019]`
5. `[CITATION_NEEDED: LibSignal arXiv 2022]`
6. `[CITATION_NEEDED: traffic signal control RL/MPC review]`
7. `[CITATION_NEEDED: timid aggressive driving behavior traffic flow stability]`
8. `[CITATION_NEEDED: signalized intersection driving behavior]`
9. `[CITATION_NEEDED: saturation flow and queue discharge at signalized intersections]`

## 需要避免的误用

- 不把 MaxPressure 文献写成“RL 算法文献”。
- 不把 CoLight 写成本文已经实现的图协同方法。
- 不把 aggressive driving 文献写成“激进驾驶一定导致更大延误”。
- 不把 FHWA guide 当作本文实验结果来源。
- 不生成未经核验的 DOI / BibTeX / RIS。

