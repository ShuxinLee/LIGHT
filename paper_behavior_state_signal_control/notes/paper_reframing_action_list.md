# 论文重构执行清单：从实验报告改为信号控制论文

生成日期：2026-06-07

## A. 需要推翻重写的部分

1. **摘要**
   - 当前问题：像工程总结，缺少信控对象和行为机理。
   - 重写方向：先写“信号交叉口控制需要感知到达-排队-放行过程”，再引出驾驶行为异质性状态。

2. **引言 1.1-1.3**
   - 当前问题：RL 和行为异质性并列出现，但没有交通机理桥梁。
   - 重写方向：从交叉口排队、放行、饱和流率、相位需求讲起，再说明传统状态变量为什么不够。

3. **文献综述**
   - 当前问题：算法罗列味重。
   - 重写方向：按“传统/感应/MaxPressure/RL/MARL/行为异质性/benchmark”组织。

4. **方法 3.2 驾驶行为状态**
   - 当前问题：只定义比例和熵。
   - 重写方向：增加“行为类别选取依据”和“交通影响路径”：加速度波动、急加急减、起步响应、跟驰间距、队列消散。

5. **方法 3.4 算法部分**
   - 当前问题：算法描述像通用 PPO 教程。
   - 重写方向：说明 PPO/IPPO+BS 与 PPO/IPPO 的唯一差异是行为状态输入；算法不是创新主体。

6. **结果部分**
   - 当前问题：按实验流程写，交通解释不足。
   - 重写方向：按交通问题写：排队、延误、通行、稳定性、行为状态增益、压力型方法敏感性。

## B. 需要新增的关键内容

1. **信号控制问题定义小节**
   - network, intersection, incoming lane, movement, phase, action, queue, delay, throughput。

2. **行为选取与识别依据小节**
   - Calm / Neutral / Aggressive 对应哪些原始驾驶特征；
   - Noise 如何处理；
   - 为什么三类比例适合进入状态，而不是进入路径选择。

3. **行为影响机制图**
   - `Driving style features → discharge behavior / arrival variability → queue-delay dynamics → signal phase demand`。

4. **研究假设小节**
   - H1：行为状态增强降低排队/延误；
   - H2：actor-critic 比 pressure-based RL 更稳定利用行为状态；
   - H3：行为覆盖率限制增益上界。

5. **算法适配性讨论**
   - DQN+BS 强；
   - PPO/IPPO+BS 综合最好；
   - PressLight+BS seed 敏感；
   - BHA-DDQN 不作为主线。

## C. 结果应该怎么写

1. 不写“算法显著领先所有方法”。
2. 写“PPO/IPPO+BS 在当前候选方法中综合主指标表现最好”。
3. 写“DQN+BS 是非常接近的强基线”。
4. 写“行为状态对 PPO/IPPO 的增益最清晰，因为有 PPO base 对照”。
5. 写“behavior reward 不作为主贡献，因为实验证据不足或不稳定”。
6. 写“PressLight+BS 的波动说明行为状态与压力型控制器耦合仍需研究”。

## D. 算法创新应如何调整

当前不应把 BHA-DDQN 写成算法创新。建议改为：

> 本文不提出新的强化学习优化目标，而提出一种驾驶行为异质性状态增强框架，并系统评估其在不同信号控制算法族中的适配性。

如果需要“创新点”，可以写：

1. 行为状态构建与对齐方法；
2. 仅信号控制实验隔离设计；
3. 多算法适配性 benchmark；
4. PPO/IPPO+BS 的实证筛选结果；
5. 行为覆盖率和压力型控制器敏感性讨论。

## E. 下一步具体产物

建议下一步生成：

1. `paper_behavior_state_signal_control/manuscript/full_manuscript_signal_control_reframed_cn.md`
2. `paper_behavior_state_signal_control/manuscript/section_behavior_style_selection_and_traffic_mechanism.md`
3. `paper_behavior_state_signal_control/figures_redesigned/fig_behavior_mechanism_chain.png/.svg/.pdf`
4. `paper_behavior_state_signal_control/references/signal_control_verified_reference_tasks.md`
5. `paper_behavior_state_signal_control/word/manuscript_signal_control_reframed_v3.docx`

## F. 是否需要继续实验

暂时不建议因为“论文不像信控”而继续训练。当前问题首先是论文主线和交通解释，而不是实验长度。若重构后仍觉得证据不足，再考虑新增：

1. 高覆盖行为时间窗；
2. 单交叉口行为状态敏感性；
3. behavior state ablation by feature；
4. pressure-based 方法参数稳健性。

