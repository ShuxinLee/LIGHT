# IMPLEMENTATION_STATUS — 逐阶段进度记录

最后更新：2026-12-05

状态标记：`DONE` 已完成并验证 · `PARTIAL` 部分完成 · `BLOCKED` 环境阻塞 · `TODO` 未开始

---

## Phase 0 — 原项目审查与数据核验 · DONE

- 递归读取原项目，产出 `PROJECT_AUDIT.md`、`DATA_INVENTORY.md`、`RESEARCH_PLAN.md`。
- 核实：原 `agent/dp_tsr.py` 实为 MAPPO + 邻域奖励，非双策略；`EMVroute/ppo_route.py` 仅服务单辆应急车；无训练检查点；无 `.git`。
- 核实环境：`D:\Anconda\python.exe` (3.9.13)、torch 2.1.1+**cpu**、SUMO 1.23.1、无 `gym`/`libsumo`/`lightgbm`、`pip` 因 SSL 缺失无法联网安装。
- 核实数据：行为分类 4,524,420 行程，calm 0.7254 / neutral 0.0621 / aggressive 0.2125；HDV 内部 calm:neutral = 0.9212:0.0788；长沙 4×4 需求 9,310 辆。

## Phase 1 — 复现原有 DP-TSR · **BLOCKED**

- 阻塞原因：原代码 `import gym`，本机无 `gym` 且 `pip` 无法联网（`ssl` 模块缺失）。重试 5 次均失败。
- 这是环境约束而非代码缺陷，**未做虚假复现**。
- 替代验证：新框架与 SUMO/TraCI 的交互正确性已通过冒烟测试（车辆正常插入、通行、路径更新、相位切换合法）。
- 结论：论文中不引用原 DP-TSR 的任何数值结果，仅作方法学对照。

## Phase 2 — 异质性混合交通环境重构 · DONE

`src/bhmtcrl/behavior.py` + `env.py`：

- 四类车辆 vType（calm / neutral / aggressive / AV），AV 使用独立参数（`sigma=0`、`tau=0.9`、LC2013 协同换道），**不是 calm 的复制**。
- `Composition(p_av, agg_share_hdv)` 分层精确配额抽样；`p_av`、`controllable_share`、`connected_share` 分别定义。
- 已移除全部 EMV 逻辑（抢占、最高优先权、专属奖励、单目标车终止条件）。
- 人类驾驶车辆按 OD 最短路径行驶，不做主动路径控制；仅可控 AV 接受路径分配。
- 验证：单回合 1200 s，完成行程 3,923，分类完成数 calm 1,755 / AV 1,292 / neutral 206 / aggressive 670；分类平均行程时间 AV 282.5 s < aggressive 295.9 s < neutral 326.8 s < calm 337.9 s（与行为设定方向一致）。

## Phase 3 — 车辆参数与排放模型验证 · DONE（饱和流率已用真实仿真标定）

- 参数来源：文献区间（`PROFILES`），**非轨迹标定**（原始轨迹数据 G: 盘不可访问，已多次尝试）。因此论文中不声称"标定了真实驾驶员的反应时间/车头时距"，仅声称"在文献区间内设定，并用仿真实验标定了宏观放行能力"。
- 排放：`PHEMlight5/PC_EU4_G`，`mg → kg` 换算在 `EmissionAccountant` 中固定，含 SUMO 无效值哨兵 `-2^30` 的 clamp。
- 量级核验：1200 s / 9,310 辆需求 → ≈407 g/km，处于 Euro-4 汽油车城市工况合理区间上沿（含大量怠速与启停）。
- **饱和流率标定（`scripts/calibrate_discharge.py`）**：单车道进口、0.55 s 间隔释放 430 辆、固定绿灯、0.1 s 步长、停车线断面逐车车头时距。
  - 实测：calm 2.088 s、neutral 1.646 s、aggressive 1.439 s、AV 1.400 s（各 3 个种子；AV 因 `sigma=0` 方差为零，故三 seed 完全一致）。
  - 混合构成反解 κ：0.014 / 0.053 / 0.095，取 κ=0.054；预测 3 个混合构成的车头时距 R²=0.995、MAE=0.0089 s，7 点留一交叉验证 MAE=0.060 s。
  - 已写入 `configs/default.yaml` 的 `behavior_model.headway_s` 与 `heterogeneity_kappa`。
  - 重要发现：κ 只有 0.054，异质性修正仅使饱和流率相对线性插值下降 1%–2%。**这不是强效应**，论文据此不夸大行为异质性对通行能力的直接作用。
- **未完成**：`scripts/build_emission_curve.py`（排放因子曲线标定）。`routing.EF_SPEED/EF_VALUE` 仍为占位曲线，仅用于路径候选的排序打分，不参与任何报告的排放量计算（报告的 CO₂ 全部来自 SUMO/PHEMlight 的逐车瞬时排放积分）。这一点在论文 4.1 节明确说明。

## Phase 4 — 车辆群路径诱导 + 行为感知信号控制 · DONE

- 路径：`RouteGuide` 生成 K=4 条 loopless 候选（Yen + 绕行上限 1.8），`RoutePolicy` 输出单纯形分配（多项式抽样 + 掩码）；`env._apply_routing` 保证整数分配守恒。
- 信号：`SignalController` 强制最小绿 15 s / 最大绿 60 s / 黄灯 3 s / 饥饿保护 90 s；下游阻塞为**软约束**（存在未阻塞备选时才屏蔽），避免死锁。
- 双向反馈：路径→信号传 `arrival` 4 维（分流向到达强度、行为构成、AV 比例、ETA 分布）；信号→路径传候选路径预测行程时间与绿灯占比。
- 验证：16 个 TLS、4 相位、观测 36 维/智能体，状态 576 维。

## Phase 5 — 双策略共享奖励基线 · DONE

`algo=shared_reward`：PPO + MAPPO，单一全局奖励，无行为特征、无多时间尺度、无反事实。可训练。

## Phase 6 — 多时间尺度协同学习 · DONE

- 信号 5 s，路径 60 s，m=12。
- 路径回报 \(R_k=\sum_{j=0}^{m-1}\gamma^j r_{t+j}\)，自举 \(\gamma^m\)，GAE 在回合层计算（`_finalise_route`）。
- 验证：`trainer.m = 12`，路径缓冲按回合聚合。

## Phase 7 — 反事实信用分配 · PARTIAL

- 已实现：共享联合动作价值 \(Q_\phi(S,e_r,e_s)\)（`JointCriticWrapper`），双头动作嵌入，软目标更新。
- 反事实基线：\(a_s^{ref}\) = Max Pressure 相位，\(a_r^{ref}\) = 静态最短路嵌入。
- 已实现 \(A_r^{cf}\)、\(A_s^{cf}\) 与交互项 \(Q_{11}-Q_{10}-Q_{01}+Q_{00}\)，按 \(\beta=0.5\) 与 GAE 优势混合，`cf_warmup=3` 回合内不启用。
- **未完成**：用配对仿真分支验证 CF 估计的 MAE/RMSE/排序相关性（`scripts/validate_counterfactual.py` 未写）。

## Phase 8 — 小规模试验 · DONE

| 场景 | 耗时 | 结果 |
|---|---|---|
| 600 s，1 回合训练 | 10.3 s | CO₂ 1,924.9 kg，完成 1,459 |
| 1200 s，20 回合 | 14.2 s/回合 | 奖励 74.0 → 76.3，CO₂ 2,962 → 2,882（训练内改善 2.7%） |
| 1800 s，单回合 | 26.4 s | CO₂ 5,620 kg（首回合，探索期） |

性能实测（edge 模式）：8.5 ms/仿真秒；vehicle 模式 28.8 ms/仿真秒。

## Phase 9 — 完整训练 / 对比 / 消融 · IN PROGRESS

已冻结的实验协议（v3，全部在此协议下重跑）：

- 训练：`end=1800`，20 回合，edge 排放模式，训练种子 0/1/2（主方法）/0/1（其余）。
- 评估：全需求 3600 s + 1200 s 清空；测试种子 0–4，同种子 = 同车队 → 配对比较。
- 并行：5 进程训练 / 3–6 进程评估，独立 TraCI 端口。
- 25 个训练任务：BH×3、MTNB×3、SharedReward×2、Independent×2、A1–A8 各 1–2。

### 1800 s 同分布评估（65 个作业，已完成）

`configs/eval_main1800.json`，测试种子 0–4，无清空期。CO₂ 单位 kg，括号内为相对 FixedTime 的变化：

| 方法 | CO₂ (kg) | sd | Δ% | TTT (veh·h) | 完成行程 |
|---|---|---|---|---|---|
| FixedTime | 3,472.81 | 8.51 | 0.00 | 448.23 | 3,786.0 |
| MaxPressure | 3,490.64 | 14.92 | +0.51 | 460.91 | 3,723.2 |
| MP_EcoRoute | 3,394.76 | 22.11 | −2.25 | 447.03 | 3,767.6 |
| Independent_s0/s1 | 3,851.78 / 3,659.81 | 21.90 / 15.22 | +10.91 / +5.38 | 520.73 / 492.59 | 3,484.2 / 3,594.0 |
| SharedReward_s0/s1 | 3,739.33 / 3,477.07 | 15.41 / 22.32 | +7.67 / +0.12 | 502.65 / 453.12 | 3,494.2 / 3,762.2 |
| MTNB_s0/s1/s2 | 3,618.41 / **3,382.41** / 3,656.06 | 13.36 / 13.79 / 18.82 | +4.19 / **−2.60** / +5.28 | 483.40 / 442.58 / 480.63 | 3,600.8 / 3,784.2 / 3,643.6 |
| BH_s0/s1/s2 | 3,666.39 / **3,400.00** / 3,668.38 | 10.24 / 14.12 / 26.33 | +5.57 / **−2.10** / +5.63 | 482.90 / 443.24 / 490.28 | 3,626.2 / 3,768.0 / 3,577.6 |

统计检验（配对 Wilcoxon，12 个比较，Holm 校正）全部 p=0.755：在 5 个配对种子上，没有任何方法与 FixedTime 的差异达到显著；效应量最大为 BH_s1/MTNB_s1 的约 2.1%–2.6%。**种子方差（同方法内 3.6%–5.6%）大于方法间差异**是这批结果最重要的特征，三者（BH、MTNB、MP_EcoRoute）在最好种子下均在 3,380–3,400 kg 区间，无法区分。此结论必须原样写入论文，不得只报最好种子。

## Phase 7 补充 — 反事实价值验证 · 已实现（结果见 Phase 11）

- `scripts/validate_counterfactual.py`：在指定路径决策时刻对同一回合做 4 条配对分支（11/10/01/00），前缀完全一致（同种子、同车队、确定性策略），自该时刻起替换模块，比较联合 Critic 的预测与仿真实际回报。
- 报告指标：MAE、RMSE、中心化 MAE/RMSE、4 组合的 Spearman 秩相关、交互项符号一致率。
- 小规模试跑（10 回合检查点，600 s，2 个决策时刻）已得到结果，暴露两个事实：(i) 联合 Critic 对路径动作不敏感（Q11≡Q01、Q10≡Q00），(ii) 该检查点的路径策略使 CO₂ 相对参照路径 **上升** 约 1%。两者都必须如实写入论文，不得隐藏。

---

## 已知问题与修复记录

| # | 问题 | 状态 |
|---|---|---|
| 1 | `sumolib.net.readNet` 缺 `withPrograms=True` → TLS 相位为空 | 已修 |
| 2 | `Edge.getConnections()` 新版签名变更 | 改用 `edge.getOutgoing()`，已修 |
| 3 | vType 必须插在 vehicle 之前 | 已修（`root.insert`） |
| 4 | SUMO 无效值哨兵 `-2^30` 导致 CO₂ 为负 | 已修（clamp） |
| 5 | `tc.VAR_CO2EMISSION` 放入 edge 订阅导致 19 ms/步 | 改为按需查询，降至 8.5 ms/s |
| 6 | `trip_stats()["unfinished"]` 为负 | 已修（用需求总数减完成数） |
| 7 | **需求批次随 `sim.end` 截断**，导致 1800 s 训练与 3600 s 评估使用不同车队 | 已修（`max_depart=None`，场景文件加 `v2_` 前缀） |
| 8 | 最大压力基线劣于定配时（平均绿 24 s + 3 s 黄灯 → 损失 13% 通行能力） | 已修（最小绿 15 s + 切换滞回 margin 0.5） |
| 9 | 下游阻塞硬约束可能冻结交叉口 | 改为软约束，已修 |
| 10 | 路径候选数不等导致 `np.stack` 失败 | 已修（补零到 K） |
| 11 | `multinomial` 概率和浮点误差 | 已修（`_safe_prob`） |
| 12 | **`Composition.shares()` 未按 `agg_share_hdv` 归一化**：`calm_share_hdv + agg_share_hdv = 0.9212 + 0.2125 > 1` → neutral 份额为负，被 `assign_classes` 的 `max(...,0)` 截断并把该份额转给 calm。所有 `_m24` 训练与早期标定都在"neutral=0、calm 偏多 4.4%"的退化构成下运行 | 已修（`rest = 1 - agg_share_hdv` 乘到 calm/neutral）；`_m24` 与 `_m24b` 全部训练作废并重跑为 `_v3` |
| 13 | 饱和流率标定初版用 3 车道 + 1 s 步长 → 跨车道汇总的车头时距被压到 0.93 s，且 1 s 步长把 AV 截断在 1.0 s（量化下限），无法分辨 | 改为单车道、0.1 s 步长，见 Phase 3 |
| 14 | 评估时未使用学习策略（`and training` 残留） | 已修 |
| 15 | `bh_mtcrl` 在 β_cf=0.5、warmup=3 下发散（CO₂ 5,455–5,918，q 267–312），而 `mt_no_behavior` 稳定在 4,636–4,835 | 训练协议改为 β_cf=0.25、warmup=8；β 的影响作为超参敏感性如实报告，最终 Proposed 用 β=0.25 |

## 资源限制记录

- CPU-only（torch 2.1.1+cpu），无 GPU 加速；24 逻辑核。
- 单进程 SUMO，5 进程并行时单任务放慢约 1.4–1.6 倍。
- 全量实验矩阵（8 基线 × 8 消融 × 7 渗透率 × 5 行为构成 × 4 需求 × 3 种子 = 数千回合）在本机不可行。本报告只承诺已完成的部分，未完成项在论文中以"资源限制"说明。
- 已跑的评估规模：主对比 21 方法 × 5 种子 = 105 回合（3600 s + 1200 s 清空），2×2 分解 12 回合，渗透率 63 回合，行为构成 45 回合，需求 36 回合，响应曲面 36 回合。按 5 进程并行估计约 60 分钟。

---

## Session close-out (Phase 11–12 finalisation)

### Counterfactual validation completed (Phase 7, formal)

`scripts/validate_counterfactual.py --ckpt results/raw/bh_mtcrl_v3/seed1/model_final.pt
--seeds 0,1 --epochs 300,900 --end 1800` finished with 4 states x 4 branch replays
(16 deterministic replays of 1,800 s). Output: `results/statistics/counterfactual_validation.json`
and `..._summary.json`.

| Quantity | Value |
|---|---|
| global MAE / RMSE (return units) | 53.56 / 55.67 |
| centred MAE / RMSE | 0.197 / 0.234 |
| Spearman rank correlation (16 branches) | -0.40 |
| interaction sign agreement | 0 / 4 states (0 %) |
| route sensitivity | Q11 = Q01, Q10 = Q00 in every state |
| signal sensitivity | Q11 != Q10 (present) |
| realised interaction term | -0.18 to -0.61 (all four states negative) |

Verdict: the joint critic fits the state value but carries no route-action
information; the module is reported as a failed component, not as a validated
innovation. The manuscript's 5.7.2 (Chinese) and results.tex (English) were rewritten
from the pilot numbers to these formal numbers.

### Figures completed

`figures/{png,pdf,svg}/fig08_spacetime.*` — corridor space-time diagram and phase
timeline (TraCI recording, fixed-time plan, seed 7, 900 s, 1 s resolution; data in
`results/statistics/fig08_spacetime.npz`, script `scripts/make_fig08_spacetime.py`).

`figures/{png,pdf,svg}/fig14_counterfactual_validation.*` — four-panel critic
validation (script `scripts/make_fig14_counterfactual.py`).

Figure inventory now: fig01–fig15 with fig08 and fig14 added; nine figure floats are
included in the English LaTeX (`fig:matrix`, `fig:spacetime`, `fig:decomp`,
`fig:spatial`, `fig:surface`, `fig:pareto`, `fig:ablation`, `fig:cf`, plus fig05 in the
experimental section).

### Manuscripts

* Chinese: `manuscript/chinese/manuscript_zh.md` (6 chapters, 5.1–5.8, conclusions)
  and `manuscript_zh.docx` generated by `scripts/md_to_docx.py` (5.7 MB, figures in an
  appendix).
* English: `manuscript/english/main.tex` + `sections/{abstract,introduction,
  related_work,methodology,experimental_design,results,conclusions}.tex`.
  `conclusions.tex` written; abstract aligned with the measured result (9.75 % above
  fixed time over three seeds; best seed within 2.1 % at the training horizon).
  All `\ref` targets resolve (checked by script); `tab:params` added with the real
  vType parameters from `src/bhmtcrl/behavior.py`.
* LaTeX could not be compiled in this environment: no TeX distribution is installed
  (`pdflatex`/`xelatex` absent). The source is complete and consistent; compilation is
  a reproduction step for the user.

### Packaging

`BH_MTCRL_TRC_delivery.zip` at the project root contains code, configs, manuscripts,
figures, statistics tables and the audit documents. Raw simulation outputs
(`results/eval/*`, `results/raw/*`) are included as CSV/JSON/checkpoint files; the
SUMO binaries and the 820 MB raw behaviour table are excluded.
