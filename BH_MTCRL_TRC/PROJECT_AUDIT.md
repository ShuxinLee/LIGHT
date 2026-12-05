# PROJECT_AUDIT — 原项目审查报告（Phase 0）

审查对象：`I:\OneDrive\博士工作\2.论文\驾驶行为异质性\信号控制\LibSignal-master`
审查日期：2026-12-05

---

## 1. 目录与工程属性

| 项目 | 事实 |
|---|---|
| 根目录 | `I:\OneDrive\博士工作\2.论文\驾驶行为异质性\信号控制\LibSignal-master` |
| 版本控制 | **无 `.git` 目录**，为下载快照，无法追溯提交历史 |
| 代码规模 | `agent/` 47 个 Python 文件；`world/`、`utils/`、`EMVroute/`、`EMVpreemption/` 若干 |
| 上游来源 | LibSignal（开源信号控制库），封装 SUMO / CityFlow / CBEengine，内置大量 RL 基线 |
| 本地增量 | 应急车辆（EMV）优先相关代码 + 行为状态信号控制前序研究模块 |

已有前序审计文档（本报告可直接引用，但其中路径前缀为 `E:`，实际为 `I:`）：
`outputs/project_audit_behavior_guidance/00_project_inventory.md` … `09_next_actions.md`（2026-07-17，共 10 份）。

---

## 2. 运行环境核验（实测）

| 组件 | 版本 / 状态 | 说明 |
|---|---|---|
| Python（默认 `python`） | 3.13，**无任何第三方包** | 沙箱运行时，不可用于本任务 |
| Python（真实解释器） | `D:\Anconda\python.exe`，3.9.13 | 本项目全部脚本使用该解释器 |
| numpy / pandas | 1.26.4 / 2.3.3 | 可用 |
| torch | 2.1.1+**cpu** | CUDA 不可用；GPU 为 RTX 5070 Ti 16 GB，但无对应 CUDA 版 torch |
| matplotlib / scikit-learn / scipy / statsmodels | 3.5.2 / 1.0.2 / 1.11.4 / 0.13.2 | 可用 |
| **gym** | **缺失，无法安装** | 该 Python 的 `ssl` 模块不可用，`pip install` 报 `Can't connect to HTTPS URL because the SSL module is not available`，重试 5 次均失败 |
| **libsumo** | **缺失，无法安装** | 同上 |
| **lightgbm / pettingzoo** | **缺失，无法安装** | 同上 |
| SUMO | 1.23.1，`D:\SUMO\sumo-1.23.1` | `sumolib` / `traci` 可用（需设 `SUMO_HOME` 与 `PYTHONPATH`） |
| SUMO 排放数据 | 仅 `MMPEVEM`、`PHEMlight`、`PHEMlight5` | **无 HBEFA3/HBEFA4 数据目录**；`HBEFA4/PC_G_EU4` 报错；实际使用 `PHEMlight5/PC_EU4_G` |

**结论**：原 LibSignal 代码依赖 `gym`，在当前机器上无法 import，因此**原 DP-TSR 无法端到端复现**。这是环境阻塞，不是代码缺陷，已如实记录于 `IMPLEMENTATION_STATUS.md`。新框架只依赖 `traci` + `sumolib` + `torch(cpu)` + `numpy`，全部可用。

---

## 3. 原 DP-TSR 实现与论文描述的差异（关键发现）

原论文《面向应急车辆优先的交通信号控制与路径诱导协同：一种双策略深度强化学习框架》声称的框架与代码实际内容存在明显差距，逐项核对如下。

### 3.1 信号控制侧 `agent/dp_tsr.py`（27 KB）

- 注册名 `@Registry.register_model('DP-TSR')`。
- **实质是 MAPPO（离散动作）+ 邻域奖励耦合**，不是双策略框架：
  - `ActorNet` / `CriticNet`，均为 2×128 隐层；
  - `_RolloutBuffer`、GAE、PPO clip 完整；
  - `global_critic: True` → 集中式 critic（CTDE）；
  - `reward_coop_mode ∈ {local, nei, glo, nei_glo}`，`gamma_w` 为邻域奖励权重；
  - `_build_neighbor_ranks()` 用 `sumolib` 构图确定邻域。
- 无路径动作、无跨策略价值网络、无信用分配。**论文中的"双策略协同"在信号侧代码中没有对应实现。**

### 3.2 路径诱导侧 `EMVroute/ppo_route.py`（52 KB）

- `PPORouteController` + `build_router`。
- **只服务单辆应急车辆**：进入当前路段前 x 米触发一次重规划 →
  `_generate_candidates`（`lookahead_junctions=3`、`max_candidates=8` 条前缀路径）→
  `_build_observation`（每候选 8 维特征，第 7 维为到终点启发式时间）→
  `_select_action`（带 mask）→ `_stitch_tail`（`findRoute` 拼接尾段）→ `setRoute`。
- 含 progress guard（non-worsening / improving 双层 mask）与 `fallback_to_shortest`。
- **无车辆群概念、无分配比例、无 Dirichlet/单纯形约束、无边际排放成本。**

### 3.3 仿真世界 `world/world_sumo.py`（93 KB）

- `World` + `Intersection` + `EMVRouteGuidance`；SUMO/traci/libsumo 封装。
- `generate_valid_phase()` 从 SUMO 抽取绿灯相位；
- `step()` 内含 EV 注入、预抢占、路由 tick；
- 大量 EMV 专用指标（`emv_speed` / `emv_waiting_time` / `emv_travel_time` 等），新项目不可复用。

### 3.4 抢占 `EMVpreemption/preemption.py`（12 KB）

- intrusive 信号抢占。新项目按需求**完全移除**。

### 3.5 配置 `configs/tsc_preemption_routeEMV/{base,dp-tsr}.yml`

```
only_signal_control: True
disable_route_guidance: True
disable_emv_injection: True
disable_emv_preemption: True
reward_scheme: scheme_a_emv_eta
reward_coop_mode: nei
gamma_w: 0.2
global_critic: True
one_hot: True
phase: True
update_interval: 256
action_interval: 10
```

即**仓库默认配置已把 EMV 逻辑全部关闭**，只跑纯信号控制。`data_with_emv/` 为空，**不存在任何 DP-TSR 训练检查点或实验输出**。

---

## 4. 数据资产

| 数据 | 路径 | 状态 |
|---|---|---|
| 长沙 4×4 路网 | `data/…/changsha4x4.net.xml` | 可用（已复制到新项目） |
| 长沙 4×4 需求 | `changsha4x4.rou.xml` | 可用，9310 辆，发车 0–3400.8 s |
| 转向流量 | `changsha4x4.turns.xml` | 可用 |
| 车辆类型 | `vtypes/*.vtype.xml`（4 个场景） | 可用 |
| 行为分类结果 | `grid_time_style_distribution_wide_formal.csv`（820 MB） | 可用，已聚合 |
| 行为网格映射 | `intersection_grid_mapping.csv`、`behavior_grid_metadata.json` | 可用 |
| 私人出行原始轨迹 | `G:\私家车数据\processed` | **本次会话 G: 盘未挂载，不可读取** |

因原始轨迹不可访问，**无法进行轨迹级微观参数标定**（反应时间、车头时距、逐车加速度分布）。已按预案改用文献参数区间 + 受控敏感性剖面，并在论文中明确声明"非轨迹标定"。

---

## 5. 可复用模块（已迁入新项目并重写）

| 原模块 | 复用方式 |
|---|---|
| SUMO/TraCI 启停与订阅 | 重写为 `env.MixedAutonomyEnv`（边级订阅 + 按需排放查询） |
| 路网拓扑解析 | 重写为 `netmodel.NetModel`（`withPrograms=True` 读取 TLS 相位） |
| PPO 路径诱导骨架 | 重构为"车辆群 + 分配比例 + 掩码"策略（`policies.RoutePolicy`） |
| MAPPO 信号控制骨架 | 重构为集中训练分散执行 + 联合动作价值（`policies.SignalPolicy`） |
| 候选路径生成 | 重写为 Yen K-最短路 + 绕行上限（`netmodel.k_shortest_paths`） |
| 信号安全相位转换 | 重写为 `signal.SignalController`（最小/最大绿、黄灯、饥饿保护、下游软阻塞） |

**明确不可复用**：EMV 抢占、EMV 奖励、单目标车路径逻辑、`world_sumo` 的 EMV 指标、`data_with_emv` 相关流程。

---

## 6. 发现的问题清单

1. **论文与代码不一致**：论文描述的"双策略协同 + 反事实信用分配"在原代码中无实现，仅有 MAPPO + 邻域奖励。
2. **无检查点、无实验输出**：无法验证原论文数值的可复现性；新论文不得引用其数值。
3. **依赖不可安装**：`gym` 缺失导致原代码无法运行。
4. **排放类别不可用**：`HBEFA4/*` 数据缺失，必须改用 `PHEMlight5/PC_EU4_G`。
5. **配置默认关闭全部 EMV 逻辑**：说明仓库提交状态与论文实验状态不一致。
6. **前序审计文档路径前缀错误**（`E:` → 应为 `I:`）。
7. `data/processed/behavior_composition.json` 由 20 条行程的 `main_subset` 生成，**样本量过小，不可用于论文**；必须使用 `behavior_composition_full.json`（4,524,420 条行程）。

---

## 7. 对新项目的约束

- 原项目目录**只读**，新项目全部产出写入 `BH_MTCRL_TRC/`，不修改任何原文件。
- 新框架不依赖 `gym`；仅使用 `traci`、`sumolib`、`torch(cpu)`、`numpy`、`scipy`、`statsmodels`、`matplotlib`。
- 所有实验必须在 `PHEMlight5/PC_EU4_G` 下运行，并在论文中声明为**模型估算排放**而非实测。
- 参考原论文的方法论叙述（3.1–3.5 节）仅用于界定"本文相对 DP-TSR 的实质性改进"，不引用其数值结果。
