# -*- coding: utf-8 -*-
"""
直接在代码里填写参数，画 SUMO TSC 训练日志（*DTL.log）曲线图。

日志行格式（空格/Tab 分隔）示例（新版，多了 3 列）：
colight TRAIN 0 490.8 0.0 -115.85 7.42 0.14 2591 249.0 0.0 22.3
= agent, type, iter, avg_travel_time, avg_loss, reward, queue_len, delay, throughput, Temv, Temv-waiting, Temv-speed

兼容旧版（前 9 列）：
colight TRAIN 0 490.8 0.0 -115.85 7.42 0.14 2591
"""

from __future__ import annotations

from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt


# =========================
# ✅ 在这里填写参数（CONFIG）
# =========================
CONFIG = {
    # tsc输出根目录（按你截图：data/output_data/tsc...）
    "root": "data/output_data/tsc_preemption_routeEMV_cs4x4_dynamic",

    # 路网名称，如：sumohz4x4_hetero / sumohz4x4 / changsha4x4
    "network": "changsha4x4",

    # agent名称列表：可以一个或多个
    "agents": ["colight", "ma2c", "mplight", "dp-tsr"],

    # "agents": [ "mappo", "dp-tsr"],

    # 指标：支持英文/中文别名，或直接填列号 3~11
    # 可用：
    #   reward/奖励值
    #   avg_travel_time/平均旅行时间
    #   loss/平均loss
    #   queue_len/排队长度
    #   delay/延时
    #   throughput/吞吐量
    #   Temv / Temv-waiting / Temv-speed（新增）
    "metric": "avg_travel_time",

    # 过滤类型：一般就 TRAIN（你截图里是 TRAIN）
    "mode": "TRAIN",

    # 平滑：滑动平均窗口，1表示不平滑
    "smooth_window": 1,

    # 标题：留空则自动生成
    "title": "",

    # 输出：留空则弹窗显示；填路径则保存图片，例如 "plots/reward.png"
    "output": "",
}


def _norm_key(s: str) -> str:
    """把 metric key 归一化：大小写无关，'-'/' ' 统一为 '_'。"""
    return str(s).strip().lower().replace("-", "_").replace(" ", "_")


# 日志列号（按 parts 下标）：0 agent, 1 mode, 2 iter, 3..是指标
METRIC_COL = {
    # ===== Old metrics =====
    "avg_travel_time": 3,
    "travel_time": 3,
    "tt": 3,

    "avg_loss": 4,
    "loss": 4,

    "reward": 5,
    "r": 5,

    "queue_len": 6,
    "queue": 6,
    "qlen": 6,

    "delay": 7,

    "throughput": 8,
    "tp": 8,

    # ===== New EMV metrics (added columns) =====
    # 你描述的列名：Temv / Temv-waiting / Temv-speed
    "temv": 9,
    "emv_travel_time": 9,
    "emv_tt": 9,

    "temv_waiting": 10,
    "temv_waiting_time": 10,
    "temv_waitingtime": 10,
    "emv_waiting_time": 10,
    "emv_wt": 10,

    "temv_speed": 11,
    "temv_avg_speed": 11,
    "emv_speed": 11,
    "emv_avg_speed": 11,
    "emv_as": 11,

    # ===== Chinese aliases =====
    "平均旅行时间": 3,
    "平均loss": 4,
    "奖励值": 5,
    "排队长度": 6,
    "延时": 7,
    "吞吐量": 8,

    "应急车旅行时间": 9,
    "应急车行程时间": 9,
    "temv旅行时间": 9,

    "应急车等待时间": 10,
    "temv等待时间": 10,

    "应急车速度": 11,
    "temv速度": 11,
}

METRIC_LABEL = {
    3: "Avg Travel Time",
    4: "Avg Loss",
    5: "Reward",
    6: "Queue Length",
    7: "Delay",
    8: "Throughput",
    9: "Temv (EMV Travel Time)",
    10: "Temv-waiting (EMV Waiting Time)",
    11: "Temv-speed (EMV Speed)",
}


def resolve_metric(metric: str) -> int:
    m = str(metric).strip()
    if m.isdigit():
        col = int(m)
        if col not in METRIC_LABEL:
            raise ValueError(f"metric列号仅支持 3~11（当前: {col}）")
        return col

    key = _norm_key(m)
    if key in METRIC_COL:
        return METRIC_COL[key]
    # 兼容中文不做 norm 也能命中
    if m in METRIC_COL:
        return METRIC_COL[m]

    raise ValueError(
        f"未知metric: {metric}\n"
        f"可用: {sorted(set(METRIC_COL.keys()))} 或直接填列号(3~11)"
    )


def find_latest_dlt_log(root: Path, agent: str, network: str) -> Path:
    """
    默认结构（与你截图一致）：
      root/
        sumo_{agent}/
          {network}/
            logger/
              xxxx_DTL.log
    """
    candidates = []

    agent_dirs = []
    for name in [f"sumo_{agent}", agent, f"sumo_{agent.lower()}", agent.lower()]:
        p = root / name
        if p.exists() and p.is_dir():
            agent_dirs.append(p)

    if not agent_dirs:
        agent_dirs = [p for p in root.rglob(f"sumo_{agent}") if p.is_dir()]
        if not agent_dirs:
            raise FileNotFoundError(
                f"找不到agent目录: {agent}\n"
                f"期望存在: {root / ('sumo_' + agent)}"
            )

    for ad in agent_dirs:
        for lf in ad.rglob("*DTL.log"):
            parts = set(lf.parts)
            if network in parts and "logger" in parts:
                candidates.append(lf)

    if not candidates:
        raise FileNotFoundError(
            f"未找到 {agent} / {network} 的 *DTL.log\n"
            f"已搜索目录: {', '.join(str(d) for d in agent_dirs)}"
        )

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _is_na_token(x: str) -> bool:
    t = str(x).strip().lower()
    return t in {"na", "nan", "none", "null", ""}


def parse_dlt_log(log_path: Path, metric_col: int, mode: str = "TRAIN"):
    """
    返回 xs(list[int]), ys(list[float])
    若同一iter多条记录，则做平均。
    会跳过 NA/nan 值。
    """
    vals = defaultdict(list)

    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split()  # 支持空格/Tab

            # 至少要有 iter(2) 和目标 metric_col
            if len(parts) <= max(2, metric_col):
                continue

            if mode and parts[1] != mode:
                continue

            it_token = parts[2]
            y_token = parts[metric_col]

            if _is_na_token(it_token) or _is_na_token(y_token):
                continue

            try:
                it = int(float(it_token))
                y = float(y_token)
            except Exception:
                continue

            vals[it].append(y)

    if not vals:
        raise ValueError(f"{log_path} 中未解析到任何 {mode} 的有效数据行（metric_col={metric_col}）。")

    xs = sorted(vals.keys())
    ys = [sum(vals[i]) / len(vals[i]) for i in xs]
    return xs, ys


def moving_average(y, window: int):
    if window <= 1:
        return y
    out = []
    s = 0.0
    q = []
    for v in y:
        q.append(v)
        s += v
        if len(q) > window:
            s -= q.pop(0)
        out.append(s / len(q))
    return out


def main():
    root = Path(CONFIG["root"]).resolve()
    network = str(CONFIG["network"]).strip()
    agents = [str(a).strip() for a in CONFIG["agents"]]
    metric_col = resolve_metric(CONFIG["metric"])
    ylabel = METRIC_LABEL.get(metric_col, f"Metric(col={metric_col})")
    mode = str(CONFIG.get("mode", "TRAIN")).strip()
    smooth_window = int(CONFIG.get("smooth_window", 1))
    title = str(CONFIG.get("title", "")).strip()
    output = str(CONFIG.get("output", "")).strip()

    plt.figure(figsize=(10, 6))

    for agent in agents:
        log_path = find_latest_dlt_log(root, agent, network)
        xs, ys = parse_dlt_log(log_path, metric_col, mode=mode)
        ys_plot = moving_average(ys, smooth_window)

        label = f"{agent} ({log_path.name})"
        plt.plot(xs, ys_plot, label=label)

    plt.xlabel("Iteration")
    plt.ylabel(ylabel)
    plt.title(title if title else f"{network} - {ylabel} vs Iteration")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    if output:
        out = Path(output).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=200)
        print(f"[OK] Saved: {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
