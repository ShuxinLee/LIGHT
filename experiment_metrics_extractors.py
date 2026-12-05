#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
实验数据提取脚本（整合版）

包含 4 个功能函数：
1) extract_metric_train：从 DTL.log 提取 TRAIN 指标（200×n）
2) extract_metric_test：从 STEP.jsonl 提取 TEST 指标（t=1..3600，3600×n）
3) extract_metrics_agents：从 BRF.log 末尾提取每个智能体的最终汇总 metrics（1×n 智能体行表）
4) extract_lane_density_step：从 STEP.jsonl 提取车道密度 lane_density_veh_per_km（每个智能体输出 3600×lane 的表）

注意：
- 按你的要求，实验路径/路网/智能体列表等“固定参数”都写在各自功能函数内部（不放 main 里）。
- 输出统一保存到：data/output_data/<EXP_FOLDER>/extracted_metrics/
"""

import os
import glob
import re
import json
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
from collections import deque

import pandas as pd


# =========================
# Common constants & helpers
# =========================
TRAIN_METRICS = {"travel_time", "emv_tt", "emv_wt", "emv_as"}

# TEST: 支持与 TRAIN 一致的别名；也支持直接传 STEP.jsonl 的任意顶层 key
TEST_METRIC_ALIASES = {
    "emv_tt": "emv_travel_time",
    "emv_wt": "emv_waiting_time",
    "emv_as": "emv_avg_speed",
}


def _pick_latest_file(files: List[str]) -> Optional[str]:
    if not files:
        return None
    return max(files, key=lambda p: os.path.getmtime(p))


def _to_cell_value(v: Any):
    """json 值转成适合写表格的值：None->NA；dict/list->json字符串；其余原样。"""
    if v is None:
        return pd.NA
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return v


def _normalize_key(k: str) -> str:
    """BRF 的 key 规范化成列名"""
    k = k.strip().lower()
    k = k.replace(" ", "_")
    k = re.sub(r"[^a-z0-9_]+", "", k)
    return k


def _to_number_or_raw(v: str):
    """把字符串尽量转成数值，否则保持原样"""
    v = v.strip()
    try:
        if re.fullmatch(r"[-+]?\d+", v):
            return int(v)
        if re.fullmatch(r"[-+]?\d*\.?\d+(e[-+]?\d+)?", v, flags=re.IGNORECASE):
            return float(v)
    except Exception:
        pass
    return v


# =========================
# 1) TRAIN: parse DTL.log
# =========================
def _parse_dtl_for_metric(
    dtl_path: str,
    metric: str,
    mode_filter: Optional[str] = "TRAIN",
) -> Dict[int, float]:
    """
    解析 DTL.log，返回 {iteration -> metric_value}

    DTL 每行（按你的描述）：
      前4列：agent_name, mode, iter, travel_time
      最后3列：emv_tt, emv_wt, emv_as
    """
    if metric not in TRAIN_METRICS:
        raise ValueError(f"metric must be one of {TRAIN_METRICS}, got {metric}")

    it2val: Dict[int, float] = {}
    with open(dtl_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 7:
                continue

            mode = parts[1]
            if mode_filter is not None and mode != mode_filter:
                continue

            try:
                it = int(parts[2])
            except ValueError:
                continue

            try:
                if metric == "travel_time":
                    val = float(parts[3])
                elif metric == "emv_tt":
                    val = float(parts[-3])
                elif metric == "emv_wt":
                    val = float(parts[-2])
                elif metric == "emv_as":
                    val = float(parts[-1])
                else:
                    continue
            except ValueError:
                continue

            # 同一迭代多次出现时取最后一次
            it2val[it] = val

    return it2val


# =========================
# 2) TEST: parse STEP.jsonl by t(1..3600)
# =========================
def _parse_step_jsonl_for_metric_by_t(
    step_path: str,
    metric: str,
    mode_filter: Optional[str] = "FINAL_TEST",
    t_key: str = "t",
) -> Dict[int, Any]:
    """
    解析 STEP.jsonl，返回 {t_second(1..3600) -> metric_value}

    - metric 可传：
        1) emv_tt/emv_wt/emv_as（映射到 emv_travel_time/emv_waiting_time/emv_avg_speed）
        2) 或直接传 json 顶层字段名（如 total_waiting_time, stopped_vehicle_count 等）
    """
    json_key = TEST_METRIC_ALIASES.get(metric, metric)

    t2val: Dict[int, Any] = {}
    with open(step_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            if mode_filter is not None and obj.get("mode", None) != mode_filter:
                continue

            if t_key not in obj:
                continue

            try:
                t_sec = int(float(obj[t_key]))  # 1.0/2.0 -> 1/2
            except (ValueError, TypeError):
                continue

            t2val[t_sec] = _to_cell_value(obj.get(json_key, None))

    return t2val


# =========================
# 3) BRF: parse final summary metrics
# =========================
def _parse_brf_final_metrics(brf_path: str, tail_lines: int = 3000) -> Dict[str, Any]:
    """
    从 BRF.log 末尾解析 final summary metrics。
    重点抓两类行：
      1) Final Travel Time is ...
      2) Total time taken: ...
    """
    buf = deque(maxlen=tail_lines)
    with open(brf_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            buf.append(line.rstrip("\n"))

    metrics: Dict[str, Any] = {}
    final_line = None
    total_time_line = None

    for line in reversed(buf):
        if total_time_line is None and "Total time taken" in line:
            total_time_line = line
        if final_line is None and ("Final Travel Time" in line and "is" in line):
            final_line = line
        if final_line is not None and total_time_line is not None:
            break

    if final_line:
        # Final Travel Time is 351.9740, ...
        m = re.search(
            r"Final\s+Travel\s+Time\s+is\s+([-+]?\d*\.?\d+(?:e[-+]?\d+)?)",
            final_line,
            re.IGNORECASE,
        )
        if m:
            metrics["travel_time"] = float(m.group(1))

        # 解析逗号分隔的 key: value
        parts = [p.strip() for p in final_line.split(",")]
        for p in parts:
            if ":" in p:
                k, v = p.split(":", 1)
                metrics[_normalize_key(k)] = _to_number_or_raw(v)

    if total_time_line:
        m = re.search(
            r"Total\s+time\s+taken\s*:\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)",
            total_time_line,
            re.IGNORECASE,
        )
        if m:
            metrics["total_time_taken"] = float(m.group(1))

    return metrics


# =========================
# 4) Lane density: parse STEP.jsonl lane_density_veh_per_km by t
# =========================
def _parse_step_jsonl_lane_density_by_t(
    step_path: str,
    mode_filter: Optional[str] = "FINAL_TEST",
    t_key: str = "t",
    density_key: str = "lane_density_veh_per_km",
    max_t: int = 3600,
) -> pd.DataFrame:
    """
    解析 STEP.jsonl，抽取 lane_density_veh_per_km
    返回：DataFrame，index=t(1..max_t)，columns=lane_id，values=density
    """
    records: Dict[int, Dict[str, Any]] = {}

    with open(step_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            if mode_filter is not None and obj.get("mode") != mode_filter:
                continue

            if t_key not in obj:
                continue

            try:
                t_sec = int(float(obj[t_key]))
            except (ValueError, TypeError):
                continue

            if not (1 <= t_sec <= max_t):
                continue

            dens = obj.get(density_key, None)
            if isinstance(dens, dict):
                clean = {}
                for k, v in dens.items():
                    try:
                        clean[k] = float(v)
                    except Exception:
                        clean[k] = v
                records[t_sec] = clean
            else:
                records.setdefault(t_sec, {})

    df = pd.DataFrame.from_dict(records, orient="index")
    df.index.name = "t"
    df = df.reindex(range(1, max_t + 1))
    df = df.reindex(sorted(df.columns), axis=1)

    return df


# =========================================================
# 功能函数 1：extract_metric_train
# =========================================================
def extract_metric_train(
    metric: str = "emv_tt",
    out_format: str = "csv",      # "csv" 或 "xlsx"
    also_save_xlsx: bool = False, # True 时：即使 out_format=csv 也额外保存 xlsx
) -> Path:
    """
    提取 TRAIN 模式下 DTL.log 指标，输出 200×n（iteration=0..199，n=智能体数）
    """

    # =========================
    # ✅ 参数写在函数内部（不要放 main）
    # =========================
    EXP_FOLDER = "tsc_preemption_routeEMV_cs4x4_dynamic"
    NET_NAME = "changsha4x4"
    AGENTS: Dict[str, str] = {
        "sumo_colight": "CoLight",
        "sumo_dp-tsr": "DP-TSR",
        "sumo_ma2c": "MA2C",
        "sumo_mplight": "MPLight",
        # "sumo_fixedtime": "fixedtime",
        # "sumo_mappo": "mappo",
    }
    BASE_DIR = "data/output_data"
    MAX_ITERS = 200
    MODE_FILTER = "TRAIN"
    # =========================

    if metric not in TRAIN_METRICS:
        raise ValueError(f"metric must be one of {TRAIN_METRICS}, got {metric}")
    if out_format not in {"csv", "xlsx"}:
        raise ValueError("out_format must be 'csv' or 'xlsx'")

    root = Path(BASE_DIR) / EXP_FOLDER
    if not root.exists():
        raise FileNotFoundError(f"Experiment folder not found: {root}")

    df = pd.DataFrame(index=range(MAX_ITERS))
    used_files, missing_agents = {}, []

    for agent_folder, col_name in AGENTS.items():
        agent_root = root / agent_folder / NET_NAME
        if not agent_root.exists():
            missing_agents.append((agent_folder, f"not found: {agent_root}"))
            df[col_name] = pd.NA
            continue

        pattern = str(agent_root / "**" / "logger" / "*DTL.log")
        dtl_files = glob.glob(pattern, recursive=True)
        latest = _pick_latest_file(dtl_files)

        if latest is None:
            missing_agents.append((agent_folder, "no *.DTL.log under logger/"))
            df[col_name] = pd.NA
            continue

        used_files[agent_folder] = latest
        it2val = _parse_dtl_for_metric(latest, metric=metric, mode_filter=MODE_FILTER)

        col = [pd.NA] * MAX_ITERS
        for it, val in it2val.items():
            if 0 <= it < MAX_ITERS:
                col[it] = val
        df[col_name] = col

    out_dir = root / "extracted_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{metric}_{NET_NAME}.{out_format}"
    if out_format == "csv":
        df.to_csv(out_path, index_label="iteration", encoding="utf-8-sig")
    else:
        df.to_excel(out_path, index_label="iteration")

    if also_save_xlsx and out_format != "xlsx":
        df.to_excel(out_dir / f"{metric}_{NET_NAME}.xlsx", index_label="iteration")

    print(f"[OK][TRAIN] saved: {out_path}")
    return out_path


# =========================================================
# 功能函数 2：extract_metric_test（行索引 t=1..3600）
# =========================================================
def extract_metric_test(
    metric: str = "emv_tt",
    out_format: str = "csv",
    also_save_xlsx: bool = False,
) -> Path:
    """
    提取 TEST 模式下 STEP.jsonl 指标，输出 3600×n（t=1..3600，n=智能体数）
    - metric：可传 emv_tt/emv_wt/emv_as（别名），或 STEP.jsonl 的任意顶层字段名
    """

    # =========================
    # ✅ 参数写在函数内部（不要放 main）
    # =========================
    EXP_FOLDER = "tsc_preemption_routeEMV_cs4x4_dynamic"
    NET_NAME = "changsha4x4"
    AGENTS: Dict[str, str] = {
        "sumo_colight": "CoLight",
        "sumo_dp-tsr": "DP-TSR",
        "sumo_fixedtime": "Fixed Time",
        "sumo_ma2c": "MA2C",
        "sumo_maxpressure": "Max Pressure",
        "sumo_mplight": "MPLight"
    }
    BASE_DIR = "data/output_data"
    MAX_T = 3600
    MODE_FILTER = "FINAL_TEST"
    # =========================

    if out_format not in {"csv", "xlsx"}:
        raise ValueError("out_format must be 'csv' or 'xlsx'")

    root = Path(BASE_DIR) / EXP_FOLDER
    if not root.exists():
        raise FileNotFoundError(f"Experiment folder not found: {root}")

    df = pd.DataFrame(index=range(1, MAX_T + 1))
    used_files, missing_agents = {}, []

    for agent_folder, col_name in AGENTS.items():
        agent_root = root / agent_folder / NET_NAME
        if not agent_root.exists():
            missing_agents.append((agent_folder, f"not found: {agent_root}"))
            df[col_name] = pd.NA
            continue

        pattern = str(agent_root / "**" / "logger" / "*STEP.jsonl")
        step_files = glob.glob(pattern, recursive=True)
        latest = _pick_latest_file(step_files)

        if latest is None:
            missing_agents.append((agent_folder, "no *STEP.jsonl under logger/"))
            df[col_name] = pd.NA
            continue

        used_files[agent_folder] = latest
        t2val = _parse_step_jsonl_for_metric_by_t(
            latest, metric=metric, mode_filter=MODE_FILTER, t_key="t"
        )

        col = [pd.NA] * MAX_T  # 对应 t=1..MAX_T
        for t_sec, val in t2val.items():
            if 1 <= t_sec <= MAX_T:
                col[t_sec - 1] = val
        df[col_name] = col

    out_dir = root / "extracted_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{metric}_{NET_NAME}.{out_format}"
    if out_format == "csv":
        df.to_csv(out_path, index_label="t", encoding="utf-8-sig")
    else:
        df.to_excel(out_path, index_label="t")

    if also_save_xlsx and out_format != "xlsx":
        df.to_excel(out_dir / f"{metric}_{NET_NAME}.xlsx", index_label="t")

    print(f"[OK][TEST] saved: {out_path}")
    return out_path


# =========================================================
# 功能函数 3：extract_metrics_agents（行=智能体，列=所有 final metrics）
# =========================================================
def extract_metrics_agents(
    out_format: str = "csv",
    also_save_xlsx: bool = False,
) -> Path:
    """
    提取每个智能体最新 BRF.log 末尾的 final summary metrics，
    输出 1 个表：行=智能体，列=所有 metrics。
    """

    # =========================
    # ✅ 参数写在函数内部（不要放 main）
    # =========================
    EXP_FOLDER = "tsc_preemption_routeEMV_cs4x4_static"
    NET_NAME = "changsha4x4"
    AGENTS: Dict[str, str] = {
        "sumo_colight": "CoLight",
        # "sumo_dp-tsr": "DP-TSR",
        "sumo_fixedtime": "Fixed time",
        "sumo_ma2c": "MA2C",
        "sumo_maxpressure": "Max Pressure",
        "sumo_mplight": "MPLight"
    }
    BASE_DIR = "data/output_data"
    # =========================

    if out_format not in {"csv", "xlsx"}:
        raise ValueError("out_format must be 'csv' or 'xlsx'")

    root = Path(BASE_DIR) / EXP_FOLDER
    if not root.exists():
        raise FileNotFoundError(f"Experiment folder not found: {root}")

    rows = []
    used_files, missing_agents = {}, []

    for agent_folder, agent_name in AGENTS.items():
        agent_root = root / agent_folder / NET_NAME
        if not agent_root.exists():
            missing_agents.append((agent_folder, f"not found: {agent_root}"))
            rows.append({"agent": agent_name})
            continue

        pattern = str(agent_root / "**" / "logger" / "*BRF.log")
        brf_files = glob.glob(pattern, recursive=True)
        latest = _pick_latest_file(brf_files)

        if latest is None:
            missing_agents.append((agent_folder, "no *BRF.log under logger/"))
            rows.append({"agent": agent_name})
            continue

        used_files[agent_folder] = latest
        metrics = _parse_brf_final_metrics(latest)

        row = {"agent": agent_name}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("agent")

    out_dir = root / "extracted_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ✅ 输出命名：metrics_agents_<NET_NAME>.csv/.xlsx
    out_path = out_dir / f"metrics_agents_{NET_NAME}.{out_format}"
    if out_format == "csv":
        df.to_csv(out_path, encoding="utf-8-sig")
    else:
        df.to_excel(out_path)

    if also_save_xlsx and out_format != "xlsx":
        df.to_excel(out_dir / f"metrics_agents_{NET_NAME}.xlsx")

    print(f"[OK][AGENTS_METRICS] saved: {out_path}")
    return out_path


# =========================================================
# 功能函数 4：extract_lane_density_step（每个智能体生成一个文件）
# =========================================================
def extract_lane_density_step(
    agents: Union[str, List[str]],
    out_format: str = "csv",       # "csv" 或 "xlsx"
    also_save_xlsx: bool = False,  # True 时：即使 out_format=csv 也额外保存 xlsx
) -> List[Path]:
    """
    从 STEP.jsonl 提取 lane_density_veh_per_km（车道密度）。

    - agents: 传入一个智能体短名(如 'ma2c') 或多个(['ma2c','colight'])
              也支持直接传文件夹名如 'sumo_ma2c'
    - 每个智能体生成一个文件：
        lane_density_<agent>_<net>.csv/.xlsx
    - 输出：t(1..3600) × lane_id(所有车道) 的宽表
    """

    # =========================
    # ✅ 参数写在函数内部（保持与之前一致）
    # =========================
    EXP_FOLDER = "tsc_preemption_routeEMV_cs4x4_dynamic"
    NET_NAME = "changsha4x4"
    BASE_DIR = "data/output_data"
    MODE_FILTER = "FINAL_TEST"
    MAX_T = 3600

    # 智能体“短名”到文件夹名映射（按你实际目录补全/修改）
    AGENT_FOLDER_MAP: Dict[str, str] = {
        "colight": "sumo_colight",
        "dp-tsr": "sumo_dp-tsr",
        "fixedtime": "sumo_fixedtime",
        "ma2c": "sumo_ma2c",
        "mappo": "sumo_mappo",
        "maxpressure": "sumo_maxpressure",
        "mplight": "sumo_mplight",
    }
    # =========================

    if out_format not in {"csv", "xlsx"}:
        raise ValueError("out_format must be 'csv' or 'xlsx'")

    # 统一为 list
    if isinstance(agents, str):
        agents_list = [agents]
    else:
        agents_list = list(agents)

    root = Path(BASE_DIR) / EXP_FOLDER
    if not root.exists():
        raise FileNotFoundError(f"Experiment folder not found: {root}")

    out_dir = root / "extracted_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: List[Path] = []

    for agent in agents_list:
        # 允许传短名或直接传 sumo_xxx 文件夹名
        if agent in AGENT_FOLDER_MAP:
            agent_folder = AGENT_FOLDER_MAP[agent]
            agent_tag = agent
        elif agent.startswith("sumo_"):
            agent_folder = agent
            agent_tag = agent.replace("sumo_", "")
        else:
            raise ValueError(
                f"Unknown agent '{agent}'. Please add it into AGENT_FOLDER_MAP or pass folder name like 'sumo_xxx'."
            )

        agent_root = root / agent_folder / NET_NAME
        if not agent_root.exists():
            raise FileNotFoundError(f"Agent path not found: {agent_root}")

        pattern = str(agent_root / "**" / "logger" / "*STEP.jsonl")
        step_files = glob.glob(pattern, recursive=True)
        latest = _pick_latest_file(step_files)

        if latest is None:
            raise FileNotFoundError(f"No *STEP.jsonl found under: {agent_root}")

        df = _parse_step_jsonl_lane_density_by_t(
            latest,
            mode_filter=MODE_FILTER,
            t_key="t",
            density_key="lane_density_veh_per_km",
            max_t=MAX_T,
        )

        out_path = out_dir / f"lane_density_{agent_tag}_{NET_NAME}.{out_format}"
        if out_format == "csv":
            df.to_csv(out_path, encoding="utf-8-sig")
        else:
            df.to_excel(out_path)

        if also_save_xlsx and out_format != "xlsx":
            df.to_excel(out_dir / f"lane_density_{agent_tag}_{NET_NAME}.xlsx")

        print(f"[OK][LANE_DENSITY] {agent_tag} saved: {out_path}")
        saved_paths.append(out_path)

    return saved_paths


def main():
    # main 里不放固定参数；只演示如何调用（需要哪个就放开）

    # 生成训练数据、metrics包含{"travel_time", "emv_tt", "emv_wt", "emv_as"}
    # extract_metric_train(metric="travel_time", out_format="csv")

    # # 生成测试过程中的metrics，包含emv_speed、emv_travel_time、emv_waiting_time、emv_avg_speed、
    # # stopped_vehicle_count、total_waiting_time
    # extract_metric_test(metric="emv_speed", out_format="csv")

    # # 提取智能体的测试表现，Final Travel Time is 424.1724, mean rewards: -27.9318, queue: 21.3340, delay: 0.3349, throughput: 8565, emv_tt:414.0, emv_wt:3.0, emv_as:18.091
    # extract_metrics_agents(out_format="csv")

    # # 车道密度：单个智能体一个文件
    extract_lane_density_step("mplight", out_format="csv")
    # # 多个智能体生成多个文件
    # extract_lane_density_step(["colight", "dp-tsr", "fixedtime"], out_format="csv")


if __name__ == "__main__":
    main()
