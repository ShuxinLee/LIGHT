# -*- coding: utf-8 -*-
"""
把多个 agent_dir（如 sumo_dp-tsr、sumo_mappo）下同一路网的 DTL.log 画在同一张图上。
- dp-tsr 可画全部log（每个log一条线）
- mappo 可画最新log（或全部）

兼容旧版(9列)与新版(新增 Temv/Temv-waiting/Temv-speed 共12列)日志。
"""

from __future__ import annotations

from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt


# =========================
# ✅ 在这里填写参数（CONFIG）
# =========================
CONFIG = {
    "root": "data/output_data/tsc_preemption_routeEMV",
    "network": "changsha4x4",

    # 这里把 mappo 也加进去
    "agent_dirs": ["sumo_dp-tsr", "sumo_mappo"],

    # 每个 agent 的 log 选择策略：all / latest
    # 想让 mappo 也画全部，就把 "latest" 改成 "all"
    "agent_policy": {
        "sumo_dp-tsr": "all",
        "sumo_mappo": "latest",
    },

    # 指标：支持英文/中文别名，或直接填列号 3~11
    "metric": "avg_travel_time",
    "mode": "TRAIN",
    "smooth_window": 1,

    "title": "",
    "output": "",

    "show_legend": True,
    "sort_by": "mtime",  # mtime / name（当 policy=all 时的排序方式）
}


def _norm_key(s: str) -> str:
    return str(s).strip().lower().replace("-", "_").replace(" ", "_")


METRIC_COL = {
    "avg_travel_time": 3, "travel_time": 3, "tt": 3,
    "avg_loss": 4, "loss": 4,
    "reward": 5, "r": 5,
    "queue_len": 6, "queue": 6, "qlen": 6,
    "delay": 7,
    "throughput": 8, "tp": 8,

    # 新增 EMV 指标
    "temv": 9, "emv_travel_time": 9, "emv_tt": 9,
    "temv_waiting": 10, "temv_waiting_time": 10, "emv_waiting_time": 10, "emv_wt": 10,
    "temv_speed": 11, "emv_speed": 11, "emv_avg_speed": 11, "emv_as": 11,

    # 中文别名
    "平均旅行时间": 3, "平均loss": 4, "奖励值": 5, "排队长度": 6, "延时": 7, "吞吐量": 8,
    "应急车旅行时间": 9, "应急车行程时间": 9, "temv旅行时间": 9,
    "应急车等待时间": 10, "temv等待时间": 10,
    "应急车速度": 11, "temv速度": 11,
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
    if m in METRIC_COL:
        return METRIC_COL[m]

    raise ValueError(f"未知metric: {metric}")


def _logger_dir(root: Path, agent_dir: str, network: str) -> Path:
    d = root / agent_dir / network / "logger"
    if d.exists():
        return d
    # 兜底：rglob
    candidates = list(root.rglob(f"{agent_dir}/{network}/logger"))
    if not candidates:
        raise FileNotFoundError(f"找不到 logger 目录: {d}")
    return candidates[0]


def find_dlt_logs(root: Path, agent_dir: str, network: str, policy: str) -> list[Path]:
    logger_dir = _logger_dir(root, agent_dir, network)
    logs = sorted(logger_dir.glob("*DTL.log"))
    if not logs:
        raise FileNotFoundError(f"{logger_dir} 下未找到 *DTL.log")

    policy = str(policy).strip().lower()
    sort_by = str(CONFIG.get("sort_by", "mtime")).strip().lower()

    if policy == "latest":
        logs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return [logs[0]]

    # all
    if sort_by == "name":
        logs.sort(key=lambda p: p.name)
    else:
        logs.sort(key=lambda p: p.stat().st_mtime)  # 从旧到新
    return logs


def _is_na_token(x: str) -> bool:
    t = str(x).strip().lower()
    return t in {"na", "nan", "none", "null", ""}


def parse_dlt_log(log_path: Path, metric_col: int, mode: str = "TRAIN"):
    vals = defaultdict(list)
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split()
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
        raise ValueError(f"{log_path} 中未解析到任何 {mode} 的有效数据（metric_col={metric_col}）。")

    xs = sorted(vals.keys())
    ys = [sum(vals[i]) / len(vals[i]) for i in xs]
    return xs, ys


def moving_average(y, window: int):
    if window <= 1:
        return y
    out, s, q = [], 0.0, []
    for v in y:
        q.append(v)
        s += v
        if len(q) > window:
            s -= q.pop(0)
        out.append(s / len(q))
    return out


def _nice_agent_name(agent_dir: str) -> str:
    # sumo_mappo -> mappo ; sumo_dp-tsr -> dp-tsr
    if agent_dir.startswith("sumo_"):
        return agent_dir[len("sumo_"):]
    return agent_dir


def main():
    root = Path(CONFIG["root"]).resolve()
    network = str(CONFIG["network"]).strip()
    agent_dirs = [str(a).strip() for a in CONFIG["agent_dirs"]]
    policy_map = dict(CONFIG.get("agent_policy", {}))

    metric_col = resolve_metric(CONFIG["metric"])
    ylabel = METRIC_LABEL.get(metric_col, f"Metric(col={metric_col})")
    mode = str(CONFIG.get("mode", "TRAIN")).strip()
    smooth_window = int(CONFIG.get("smooth_window", 1))
    title = str(CONFIG.get("title", "")).strip()
    output = str(CONFIG.get("output", "")).strip()
    show_legend = bool(CONFIG.get("show_legend", True))

    plt.figure(figsize=(10, 6))

    for agent_dir in agent_dirs:
        policy = policy_map.get(agent_dir, "latest")
        logs = find_dlt_logs(root, agent_dir, network, policy=policy)

        for log_path in logs:
            xs, ys = parse_dlt_log(log_path, metric_col, mode=mode)
            ys_plot = moving_average(ys, smooth_window)

            agent_name = _nice_agent_name(agent_dir)
            log_tag = log_path.name.replace("_DTL.log", "")
            label = f"{agent_name} | {log_tag}"
            plt.plot(xs, ys_plot, label=label)

    plt.xlabel("Iteration")
    plt.ylabel(ylabel)
    plt.title(title if title else f"{network} - {ylabel} ({mode})")
    plt.grid(True)
    if show_legend:
        plt.legend(fontsize=8)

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
