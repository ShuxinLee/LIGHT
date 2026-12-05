import os
import glob
import re
import json
from pathlib import Path
from typing import Dict, Any, Optional
from collections import deque

import pandas as pd


# =========================
# Common helpers
# =========================
TRAIN_METRICS = {"travel_time", "emv_tt", "emv_wt", "emv_as"}

# TEST: 支持与 TRAIN 一致的别名；也支持直接传 STEP.jsonl 的任意顶层 key
TEST_METRIC_ALIASES = {
    "emv_tt": "emv_travel_time",
    "emv_wt": "emv_waiting_time",
    "emv_as": "emv_avg_speed",
}


def _pick_latest_file(files):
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
# TRAIN: parse DTL.log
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

            it2val[it] = val

    return it2val


# =========================
# TEST: parse STEP.jsonl by t(1..3600)
# =========================
def _parse_step_jsonl_for_metric_by_t(
    step_path: str,
    metric: str,
    mode_filter: Optional[str] = "FINAL_TEST",
    t_key: str = "t",
) -> Dict[int, Any]:
    """
    解析 STEP.jsonl，返回 {t_second(1..3600) -> metric_value}
    - metric 可传：emv_tt/emv_wt/emv_as（映射到 emv_travel_time/emv_waiting_time/emv_avg_speed）
             或直接传 json 的顶层字段名（如 total_waiting_time, stopped_vehicle_count 等）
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
# BRF: parse final summary metrics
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


# =========================================================
# 1) TRAIN 功能函数：extract_metric_train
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
        "sumo_colight": "colight",
        "sumo_dp-tsr": "dp-tsr",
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

        pattern = str(agent_root / "**" / "logger" / "*.DTL.log")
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
# 2) TEST 功能函数：extract_metric_test（行索引 t=1..3600）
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
        "sumo_colight": "colight",
        "sumo_dp-tsr": "dp-tsr",
        "sumo_fixedtime": "fixedtime",
        "sumo_mappo": "mappo",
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
# 3) BRF 功能函数：extract_metrics_agents（行=智能体，列=所有 final metrics）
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
    EXP_FOLDER = "tsc_preemption_routeEMV_cs4x4_dynamic"
    NET_NAME = "changsha4x4"
    AGENTS: Dict[str, str] = {
        "sumo_colight": "colight",
        "sumo_dp-tsr": "dp-tsr",
        "sumo_fixedtime": "fixedtime",
        "sumo_mappo": "mappo",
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


def main():
    # main 里不放参数，只调用功能函数
    extract_metric_train(metric="emv_tt", out_format="csv")
    extract_metric_test(metric="total_waiting_time", out_format="csv")
    extract_metrics_agents(out_format="csv")


if __name__ == "__main__":
    main()