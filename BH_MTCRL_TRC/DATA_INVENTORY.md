# DATA_INVENTORY — 数据清单与字段说明

生成日期：2026-12-05。所有条目均对应本机可访问的真实文件；不可访问的数据单独列出并说明后果。

---

## 1. 路网数据

### 1.1 `data/raw/changsha4x4/changsha4x4.net.xml`

长沙市 4×4 信号交叉口子网（SUMO network，XML）。

| 统计量 | 实测值 |
|---|---|
| 节点数 | 32（16 个内部信号节点，度 (4,4)；16 个边界节点，度 (1,1)） |
| 非内部边数 | 80 |
| 车道数 | 240 |
| 信号交叉口（TLS） | 16 |
| 边长 | 304.8 – 1708.0 m（中位 846.9 m） |
| 限速 | 统一 13.89 m/s（50 km/h） |
| TLS 编号 | J3, J15, J16, J4, J19, J18, J21, J7, J23, J24, J25, J28, J20, J17, J37, J6 |
| 每 TLS 绿灯相位 | 4 个 |
| 默认配时 | 每相位 2 个 movement（直行对 + 左转对）；时长 [30, 15, 30, 15] s；黄灯 3 s；周期 102 s |
| 相位状态串示例（J3） | `srrsGrsrrsGr` / `srrsrGsrrsrG` / `sGrsrrsGrsrr` / `srGsrrsrGsrr` |

单位：长度 m，速度 m/s，时间 s。

### 1.2 `data/raw/changsha4x4/changsha4x4.rou.xml`

| 统计量 | 实测值 |
|---|---|
| 车辆数 | 9,310 |
| 发车时间范围 | 0 – 3400.8 s |
| 平均发车率 | 9,855 veh/h |
| 5 分钟分箱发车数 | 762, 804, 831, 752, 897, 902, 894, 845, 799, 790, 752, 282 |

分箱明细见 `data/processed/demand_profile.json`。最后 300 s 分箱仅 282 辆（需求自然收尾）。

### 1.3 `data/raw/changsha4x4/changsha4x4.turns.xml`、`flows.xml`

转向流量与 OD 流量文件，随路网一同复制；主实验未直接使用（需求以 `rou.xml` 逐车发车为准）。

### 1.4 车辆类型 `data/raw/vtypes/*.vtype.xml`

4 个场景的 vType 定义（原有资产）。新项目的行为异质性车辆类型由 `src/bhmtcrl/behavior.py` 重新生成，不复用原文件中的参数，原因见 §4。

---

## 2. 驾驶行为分类数据

### 2.1 `data/raw/behavior/grid_time_style_distribution_wide_formal.csv`

| 项 | 值 |
|---|---|
| 文件大小 | 820 MB |
| 行数（grid × 时间窗单元） | 7,157,757 |
| 已分类行程数 | 4,524,420 |
| 列 | `grid_x`, `grid_y`, `time_bin`, `total_trip_count`, `calm_count`, `neutral_count`, `aggressive_count`, 各 `*_share`（formal 版） |
| 缺失值 | 无显式缺失；`total_trip_count = 0` 的单元占比高（空单元） |
| 采样频率 | 按 `time_bin` 聚合（非逐秒轨迹） |

**该表为行程级聚合结果，不含逐车轨迹**，因此无法由它反推反应时间、车头时距等微观参数。

### 2.2 `data/processed/behavior_composition_full.json`（由 2.1 全量流式聚合）

```json
{
  "source_file": "data\\raw\\behavior\\grid_time_style_distribution_wide_formal.csv",
  "n_grid_time_cells": 7157757,
  "n_trips_classified": 4524420,
  "n_multitrip_cells": 45940,
  "trip_weighted_shares": {...},
  "cell_level_shares_multitrip": {...},
  "per_intersection": {...}
}
```

| 指标 | 值 | 用途 |
|---|---|---|
| 行程加权份额 calm / neutral / aggressive | **0.7254 / 0.0621 / 0.2125** | 全体车辆行为构成 |
| 人类驾驶车辆内部 calm : neutral | **0.9212 : 0.0788** | HDV 内部再分配比例（代码默认值） |
| 激进份额（≥3 行程单元）均值 / 标准差 | 0.628 / 0.358 | 空间异质性证据 |
| 每交叉口构成 | `per_intersection` | 交叉口层面的行为组成输入 |

> 注意：`data/processed/behavior_composition.json` 由仅 20 条行程的 `main_subset` 生成，**样本量不足，禁止用于论文**。

### 2.3 `data/raw/behavior/intersection_grid_mapping.csv`、`behavior_grid_metadata.json`

将长沙 4×4 路网的 16 个交叉口映射到行为数据的网格单元，用于 `per_intersection` 构成。

### 2.4 不可访问数据（必须声明）

| 数据 | 预期路径 | 状态 | 后果 |
|---|---|---|---|
| 私家车原始 GPS 轨迹（22 城市，单文件 1.12–9.72 GB） | `G:\私家车数据\processed` | **G: 盘未挂载，不可读** | 无法做轨迹级微观参数标定 |
| `aggregated_panel.csv` | 同上 | 不可读 | 无法做面板级行为回归 |
| `graph_matrices.npz`、`series_data.npz` | 同上 | 不可读 | 无法复用图结构先验 |

**处理方式**：车辆动力学参数改用文献区间 + 受控敏感性剖面（见 `behavior.py` 与论文 4.1 节），论文中明确声明为"文献标定，非轨迹标定"。

---

## 3. 排放数据

| 项 | 值 |
|---|---|
| 可用排放模型 | SUMO 1.23.1 内置 `PHEMlight5` |
| 使用的 emissionClass | **`PHEMlight5/PC_EU4_G`**（汽油 Euro-4 乘用车） |
| 不可用 | `HBEFA3/*`、`HBEFA4/*`（本机 SUMO 安装无对应数据目录） |
| 输出单位 | `getCO2Emission` 返回 mg/s；项目内统一换算为 **kg**（×1e-6，再乘决策间隔） |
| 实测数据 | **无**。全部排放为模型估算，论文中不得称为实测 |

排放因子曲线（`routing.EF_SPEED` / `EF_VALUE`）当前为占位值，需用恒定速度实验标定后替换，标定脚本为 `scripts/build_emission_curve.py`（见 `IMPLEMENTATION_STATUS.md`）。

---

## 4. 缺失与质量控制

| 问题 | 影响 | 处理 |
|---|---|---|
| 无逐车轨迹 | 无法标定 `tau`/`accel`/`decel`/`sigma`/`minGap` | 文献值 + 敏感性分析，明确声明 |
| 无实测排放/油耗 | 无法验证 PHEMlight5 绝对精度 | 声明为模型估算；仅比较方法间相对差异 |
| 无 AV 实车轨迹 | AV 跟驰参数无数据支撑 | 采用 AV 专用参数（非 calm 复制）+ 参数敏感性 |
| 无第二个真实城市路网 | 无法做真实路网泛化 | 用 6×6 规则路网做可扩展性验证，明确标注为"规则生成路网" |
| 无原 DP-TSR 检查点 | 无法复现原论文数值 | 不引用原数值，仅作方法对照 |

---

## 5. 文件清单（新项目内）

```
data/
  raw/
    changsha4x4/{net,rou,turns,flows}.xml
    vtypes/*.vtype.xml
    behavior/{grid_time_style_distribution_wide_formal.csv,
              grid_time_style_distribution_main_subset.csv,
              grid_time_style_distribution_filtered.csv,
              intersection_grid_mapping.csv,
              behavior_grid_metadata.json,
              behavior_vehicle_profiles.json}
  processed/
    behavior_composition_full.json     # 4,524,420 行程，论文用
    behavior_composition.json          # 20 行程，禁用
    demand_profile.json                # 9310 辆，发车画像
    scenarios/*.rou.xml                # 按 (p_av, agg, depart_scale, seed) 缓存的场景需求
  metadata/
    network_summary.json               # 路网统计
    tls_summary.json                   # 16 个 TLS 的相位与配时
```
