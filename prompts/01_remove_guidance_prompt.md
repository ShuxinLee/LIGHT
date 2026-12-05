# 阶段 1 提示：移除训练期路径诱导，保留仅信号控制

你正在修改本地 LibSignal 仓库，目标是把实验平台限定为“仅信号控制”。本阶段只处理路径诱导旁路，不接入驾驶行为状态，不改算法结构。

## 目标

新增或完善 `ONLY_SIGNAL_CONTROL=true` 同类配置开关，使训练过程中车辆 OD、route 文件、路径选择保持不变。智能体动作只能是交叉口信号相位，不允许任何车辆重路由、route guidance、DSTA、Logit 分流、dynamic assignment 或 OD redistribution。

## 执行要求

1. 先扫描相关文件并列出将改动的最小文件清单。
2. 优先使用配置开关旁路原有模块，不删除原始文件。
3. 在 SUMO world 初始化和 step 逻辑中明确禁止：
   - `vehicle.setRoute`
   - `vehicle.changeTarget`
   - `vehicle.rerouteTraveltime`
   - SUMO rerouting device
   - `EMVRouteGuidance`
   - `EMVroute/ppo_route.py` 控制器参与训练动作
4. 如果保留 EMV 注入或抢占逻辑会改变基础需求或动作含义，本阶段应默认关闭。
5. 日志必须输出当前是否为 only signal control。
6. 不允许修改 `.rou.xml`、`.net.xml`、`.sumocfg` 原始数据文件。
7. 添加最小 smoke test 或可运行检查，证明基础 DQN/固定时长能在 only signal control 模式下启动。

## 验收问题

完成后必须能回答：

1. 当前训练是否完全没有车辆诱导？
2. 智能体动作空间是否只包含信号控制？
3. route 文件是否在训练过程中保持不变？
4. 哪些原路径诱导模块被配置旁路？

## 输出格式

```text
完成内容：
修改文件：
新增文件：
测试命令：
测试结果：
仍需人工确认：
下一步建议：
```
