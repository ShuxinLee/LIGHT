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
