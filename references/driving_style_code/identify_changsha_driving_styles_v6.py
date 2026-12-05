#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
第一层（修正版 v6）：成都人类驾驶风格识别

相对 v5_fix 的主要修正
----------------------
1. 解决“只有 Calm / Aggressive、没有 Neutral”的问题：
   - HDBSCAN 搜索时显式惩罚“有效微簇太少”的解；
   - 若 HDBSCAN 微簇数不足，则自动回退到 MiniBatchKMeans 做微簇切分。
2. 解决“Aggressive 占比过高、不符合自然驾驶常识”的问题：
   - 风格命名由“簇等权”改为“样本加权”；
   - 采用样本加权分位数切分驾驶风格，默认：
        Calm       = 低风格分数的 25%
        Neutral    = 中间 55%
        Aggressive = 高风格分数的 20%
     这样 Neutral 会成为主体风格，Aggressive 为少数风格。
3. 修正旧版导出中的标签残留 bug：
   - driver_style_profile.csv 中不再出现 Smooth/Congested。
4. 所有主图仍默认不画 Noise。
"""

from __future__ import annotations

import inspect
import json
import math
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import duckdb
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import MiniBatchKMeans

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as e:
    raise ImportError("请先安装 matplotlib：pip install matplotlib") from e

try:
    from ivis import Ivis
except Exception as e:
    raise ImportError("请先安装 ivis：pip install ivis[tensorflow]") from e

try:
    import hdbscan
except Exception as e:
    raise ImportError("请先安装 hdbscan：pip install hdbscan") from e


INPUT_CSV = r"G:\私家车数据\processed\changsha_to_changsha_all_months.csv"
OUTPUT_DIR = r"G:\私家车数据\processed\changsha_style_outputs_v6"

GRID_SIZE_M = 1000
TIME_BIN_MIN = 15

MIN_TRIP_M = 200
MAX_TRIP_M = 200_000
MIN_TRAVEL_S = 30
MAX_TRAVEL_S = 7200
MAX_AVG_SPEED = 130
MAX_MAX_SPEED = 180
SPEED_CONSISTENCY_TOL = 0.50

TRAIN_SAMPLE_ROWS = 300_000
IVIS_EMBED_DIM = 3
IVIS_K = 50
IVIS_EPOCHS = 20
IVIS_BATCH_SIZE = 1024
IVIS_MODEL_NAME = "maaten"

HDBSCAN_MIN_CLUSTER_SIZE_CANDIDATES = [300, 800, 1500]
HDBSCAN_MIN_SAMPLES_CANDIDATES = [20, 50, 100]
HDBSCAN_CLUSTER_EPS_CANDIDATES = [0.0]
HDBSCAN_EVAL_SAMPLE_ROWS = 10_000
MEMBERSHIP_STRENGTH_THRESHOLD = 0.15

MIN_VALID_MICRO_CLUSTERS = 6
KMEANS_FALLBACK_CLUSTERS = 12

CALM_TARGET_SHARE = 0.25
AGGR_TARGET_SHARE = 0.20

INFER_BATCH_SIZE = 200_000
VIS_SAMPLE_ROWS = 80_000
RANDOM_SEED = 42
EPS = 1e-6

STYLE_ORDER = ["Calm", "Neutral", "Aggressive", "Noise"]
PLOT_STYLE_ORDER = ["Calm", "Neutral", "Aggressive"]
STYLE_COLORS = {
    "Calm": "#4C78A8",
    "Neutral": "#9E9E9E",
    "Aggressive": "#E45756",
    "Noise": "#D6D6D6",
}


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def setup_matplotlib_font() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["savefig.dpi"] = 300


def zscore_series(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    std = float(s.std(ddof=0))
    if std < 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - float(s.mean())) / std


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values = values[mask]
    weights = weights[mask]
    if len(values) == 0:
        return np.nan
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cum = np.cumsum(weights)
    cutoff = q * cum[-1]
    idx = np.searchsorted(cum, cutoff, side="left")
    idx = min(max(idx, 0), len(values) - 1)
    return float(values[idx])


def get_available_columns(con: duckdb.DuckDBPyConnection, csv_path: str) -> List[str]:
    sql = f"DESCRIBE SELECT * FROM read_csv_auto('{csv_path}', union_by_name=true, sample_size=-1)"
    df = con.execute(sql).df()
    return df["column_name"].tolist()


def optional_col(col: str, available: List[str], cast_sql: str = "DOUBLE") -> str:
    if col in available:
        return f"CAST({col} AS {cast_sql})"
    return f"CAST(0 AS {cast_sql})"


def optional_col_text(col: str, available: List[str]) -> str:
    if col in available:
        return col
    return "NULL"


def save_ivis_model_safely(ivis_model: Ivis, save_dir: Path) -> None:
    try:
        if save_dir.exists():
            shutil.rmtree(save_dir)
        ivis_model.save_model(str(save_dir))
    except Exception as e:
        print(f"[Warn] IVIS 模型保存失败，但不影响风格识别结果。原因: {e}")


def build_feature_table(input_csv: str, output_dir: Path) -> Tuple[Path, List[str]]:
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    con.execute("PRAGMA temp_directory='{}'".format(str(output_dir / "duckdb_tmp").replace("\\", "/")))

    available = get_available_columns(con, input_csv)
    print(f"[Info] 识别到字段数: {len(available)}")

    required_basic = [
        "RecID", "ObjectID", "StartTime", "StartLon", "StartLat", "StopLon", "StopLat",
        "TravelMileage", "TravelOil", "TravelPeriod", "DrivePeriod", "avgSpeed", "maxSpeed"
    ]
    missing_required = [c for c in required_basic if c not in available]
    if missing_required:
        raise ValueError(f"缺少关键字段: {missing_required}")

    overspeed_expr = optional_col("OverSpeedCount", available, "DOUBLE")
    accel_expr = optional_col("CelerateCount", available, "DOUBLE")
    decel_expr = optional_col("DecelerateCount", available, "DOUBLE")
    sharp_expr = optional_col("SharpTurnCount", available, "DOUBLE")
    stopacc_expr = optional_col("StopACCOnCount", available, "DOUBLE")
    poscount_expr = optional_col("posCount", available, "DOUBLE")
    peaktag_expr = optional_col_text("PeakTag", available)
    src_expr = optional_col_text("__source_file__", available)

    bbox_sql = f"""
    WITH base AS (
        SELECT
            CAST(StartLon AS DOUBLE) AS StartLon,
            CAST(StartLat AS DOUBLE) AS StartLat,
            CAST(StopLon AS DOUBLE) AS StopLon,
            CAST(StopLat AS DOUBLE) AS StopLat
        FROM read_csv_auto('{input_csv}', union_by_name=true, sample_size=-1)
        WHERE StartLon IS NOT NULL AND StartLat IS NOT NULL AND StopLon IS NOT NULL AND StopLat IS NOT NULL
    )
    SELECT
        MIN((StartLon + StopLon) / 2.0) AS min_lon,
        MAX((StartLon + StopLon) / 2.0) AS max_lon,
        MIN((StartLat + StopLat) / 2.0) AS min_lat,
        MAX((StartLat + StopLat) / 2.0) AS max_lat,
        AVG((StartLat + StopLat) / 2.0) AS lat0
    FROM base
    """
    bbox = con.execute(bbox_sql).fetchone()
    min_lon, max_lon, min_lat, max_lat, lat0 = bbox
    if any(v is None for v in bbox):
        raise ValueError("无法从输入文件计算空间范围，请检查经纬度字段。")

    meters_per_deg_lon = 111320.0 * math.cos(math.radians(float(lat0)))
    meters_per_deg_lat = 110540.0

    features_parquet = output_dir / "features_for_style.parquet"

    create_sql = f"""
    COPY (
        WITH raw AS (
            SELECT
                CAST(RecID AS BIGINT) AS trip_id,
                CAST(ObjectID AS BIGINT) AS driver_id,
                CAST(StartTime AS TIMESTAMP) AS start_ts,
                CAST(StartLon AS DOUBLE) AS start_lon,
                CAST(StartLat AS DOUBLE) AS start_lat,
                CAST(StopLon AS DOUBLE) AS stop_lon,
                CAST(StopLat AS DOUBLE) AS stop_lat,
                CAST(TravelMileage AS DOUBLE) AS travel_m,
                CAST(TravelOil AS DOUBLE) AS travel_oil_raw,
                CAST(TravelPeriod AS DOUBLE) AS travel_s,
                CAST(DrivePeriod AS DOUBLE) AS drive_s,
                CAST(avgSpeed AS DOUBLE) AS avg_speed_raw,
                CAST(maxSpeed AS DOUBLE) AS max_speed_raw,
                {overspeed_expr} AS overspeed_cnt,
                {accel_expr} AS accel_cnt,
                {decel_expr} AS decel_cnt,
                {sharp_expr} AS sharpturn_cnt,
                {stopacc_expr} AS stopacc_cnt,
                {poscount_expr} AS pos_cnt,
                {peaktag_expr} AS peak_tag,
                {src_expr} AS source_file
            FROM read_csv_auto('{input_csv}', union_by_name=true, sample_size=-1)
        ),
        clean0 AS (
            SELECT
                *,
                (start_lon + stop_lon) / 2.0 AS mid_lon,
                (start_lat + stop_lat) / 2.0 AS mid_lat,
                CASE
                    WHEN avg_speed_raw IS NOT NULL AND avg_speed_raw > 0 THEN avg_speed_raw
                    WHEN travel_m > 0 AND travel_s > 0 THEN travel_m * 3.6 / NULLIF(travel_s, 0)
                    ELSE NULL
                END AS avg_speed,
                CASE
                    WHEN max_speed_raw IS NOT NULL AND max_speed_raw > 0 THEN max_speed_raw
                    ELSE NULL
                END AS max_speed,
                CASE
                    WHEN travel_m > 0 THEN travel_m / 1000.0
                    ELSE NULL
                END AS trip_km,
                CASE
                    WHEN travel_s > 0 THEN travel_m * 3.6 / travel_s
                    ELSE NULL
                END AS ref_speed,
                CASE
                    WHEN travel_oil_raw IS NOT NULL AND travel_oil_raw >= 0 THEN travel_oil_raw / 1000.0
                    ELSE NULL
                END AS travel_oil_l
            FROM raw
        ),
        clean1 AS (
            SELECT
                *,
                ABS(avg_speed - ref_speed) / NULLIF(GREATEST(ref_speed, 1.0), 0) AS speed_consistency,
                GREATEST(max_speed - avg_speed, 0.0) AS speed_span_proxy,
                max_speed / GREATEST(avg_speed, 1.0) AS peak_mean_ratio,
                GREATEST(travel_s - drive_s, 0.0) / GREATEST(travel_s, 1.0) AS stop_ratio,
                (overspeed_cnt + accel_cnt + decel_cnt + sharpturn_cnt) AS total_event_cnt,
                FLOOR(((mid_lon - {min_lon}) * {meters_per_deg_lon}) / {GRID_SIZE_M})::BIGINT AS grid_x,
                FLOOR(((mid_lat - {min_lat}) * {meters_per_deg_lat}) / {GRID_SIZE_M})::BIGINT AS grid_y,
                TO_TIMESTAMP(FLOOR(EPOCH(start_ts) / ({TIME_BIN_MIN} * 60)) * ({TIME_BIN_MIN} * 60)) AS time_bin
            FROM clean0
        ),
        clean2 AS (
            SELECT *
            FROM clean1
            WHERE mid_lon BETWEEN {min_lon} AND {max_lon}
              AND mid_lat BETWEEN {min_lat} AND {max_lat}
              AND travel_m BETWEEN {MIN_TRIP_M} AND {MAX_TRIP_M}
              AND travel_s BETWEEN {MIN_TRAVEL_S} AND {MAX_TRAVEL_S}
              AND avg_speed BETWEEN 1 AND {MAX_AVG_SPEED}
              AND max_speed BETWEEN 1 AND {MAX_MAX_SPEED}
              AND speed_consistency <= {SPEED_CONSISTENCY_TOL}
        ),
        grp AS (
            SELECT
                grid_x,
                grid_y,
                time_bin,
                COUNT(*) AS grp_n,
                AVG(avg_speed) AS grp_avg_speed,
                STDDEV_SAMP(avg_speed) AS grp_std_speed,
                quantile_cont(avg_speed, 0.25) AS grp_q25_speed,
                quantile_cont(avg_speed, 0.50) AS grp_med_speed,
                quantile_cont(avg_speed, 0.75) AS grp_q75_speed
            FROM clean2
            GROUP BY 1,2,3
        ),
        joined AS (
            SELECT
                c.*,
                g.grp_n,
                g.grp_avg_speed,
                g.grp_std_speed,
                g.grp_q25_speed,
                g.grp_med_speed,
                g.grp_q75_speed,
                CUME_DIST() OVER (
                    PARTITION BY c.grid_x, c.grid_y, c.time_bin
                    ORDER BY c.avg_speed
                ) AS local_speed_pct
            FROM clean2 c
            LEFT JOIN grp g
              ON c.grid_x = g.grid_x
             AND c.grid_y = g.grid_y
             AND c.time_bin = g.time_bin
        )
        SELECT
            trip_id,
            driver_id,
            start_ts,
            mid_lon,
            mid_lat,
            grid_x,
            grid_y,
            time_bin,
            source_file,
            peak_tag,

            travel_m,
            trip_km,
            travel_s,
            drive_s,
            travel_oil_raw,
            travel_oil_l,
            avg_speed,
            max_speed,
            ref_speed,
            speed_consistency,

            overspeed_cnt,
            accel_cnt,
            decel_cnt,
            sharpturn_cnt,
            stopacc_cnt,
            pos_cnt,
            total_event_cnt,

            speed_span_proxy,
            peak_mean_ratio,
            stop_ratio,

            grp_n,
            grp_avg_speed,
            COALESCE(grp_std_speed, 0.0) AS grp_std_speed,
            grp_q25_speed,
            grp_med_speed,
            grp_q75_speed,
            COALESCE(grp_q75_speed - grp_q25_speed, 0.0) AS grp_iqr_speed,
            avg_speed - COALESCE(grp_med_speed, avg_speed) AS rel_speed_to_median,
            (avg_speed - COALESCE(grp_med_speed, avg_speed)) / GREATEST(COALESCE(grp_std_speed, 0.0), {EPS}) AS rel_speed_z,
            COALESCE(local_speed_pct, 0.5) AS local_speed_pct,
            COALESCE(grp_std_speed, 0.0) / GREATEST(COALESCE(grp_avg_speed, avg_speed), {EPS}) AS grp_cv_speed,

            10.0 * overspeed_cnt / GREATEST(trip_km, {EPS}) AS overspeed_per10km,
            10.0 * accel_cnt / GREATEST(trip_km, {EPS}) AS accel_per10km,
            10.0 * decel_cnt / GREATEST(trip_km, {EPS}) AS decel_per10km,
            10.0 * sharpturn_cnt / GREATEST(trip_km, {EPS}) AS sharpturn_per10km,
            10.0 * stopacc_cnt / GREATEST(trip_km, {EPS}) AS stopacc_per10km,

            3600.0 * overspeed_cnt / GREATEST(travel_s, 1.0) AS overspeed_perh,
            3600.0 * accel_cnt / GREATEST(travel_s, 1.0) AS accel_perh,
            3600.0 * decel_cnt / GREATEST(travel_s, 1.0) AS decel_perh,
            3600.0 * sharpturn_cnt / GREATEST(travel_s, 1.0) AS sharpturn_perh,
            3600.0 * stopacc_cnt / GREATEST(travel_s, 1.0) AS stopacc_perh,

            travel_s / GREATEST(total_event_cnt + 1.0, 1.0) AS mean_event_gap_s,
            CASE
                WHEN trip_km > 0 THEN travel_oil_l * 100.0 / trip_km
                ELSE NULL
            END AS fuel_l_per_100km
        FROM joined
    ) TO '{features_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """
    print("[Step] 正在构建驾驶风格特征表 ...")
    con.execute(create_sql)
    con.close()

    feature_cols = [
        "avg_speed", "max_speed", "speed_span_proxy", "peak_mean_ratio", "stop_ratio",
        "rel_speed_to_median", "rel_speed_z", "local_speed_pct", "grp_cv_speed", "grp_iqr_speed",
        "overspeed_per10km", "accel_per10km", "decel_per10km", "sharpturn_per10km", "stopacc_per10km",
        "overspeed_perh", "accel_perh", "decel_perh", "sharpturn_perh", "stopacc_perh",
        "mean_event_gap_s", "trip_km", "travel_s", "drive_s"
    ]
    return features_parquet, feature_cols


def load_training_sample(features_parquet: Path, sample_rows: int) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    sql = f"""
    SELECT *
    FROM read_parquet('{features_parquet.as_posix()}')
    USING SAMPLE reservoir({sample_rows} ROWS) REPEATABLE({RANDOM_SEED})
    """
    df = con.execute(sql).df()
    con.close()
    return df.reset_index(drop=True)


def robust_scale_with_weighting(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[np.ndarray, RobustScaler, Dict[str, float]]:
    X = df[feature_cols].copy().astype(float)
    scaler = RobustScaler(quantile_range=(10, 90))
    Xs = scaler.fit_transform(X.values)

    weights = {c: 1.0 for c in feature_cols}
    for c in ["overspeed_per10km", "accel_per10km", "decel_per10km", "sharpturn_per10km",
              "overspeed_perh", "accel_perh", "decel_perh", "sharpturn_perh", "peak_mean_ratio",
              "local_speed_pct", "rel_speed_z"]:
        if c in weights:
            weights[c] = 1.20
    for c in ["stop_ratio", "grp_cv_speed", "grp_iqr_speed", "mean_event_gap_s"]:
        if c in weights:
            weights[c] = 1.05

    w = np.array([weights[c] for c in feature_cols], dtype=np.float32)
    Xw = Xs * w
    return Xw.astype(np.float32), scaler, weights


def fit_ivis(X_train: np.ndarray) -> Ivis:
    print("[Step] 正在训练 IVIS ...")

    sig = inspect.signature(Ivis.__init__)
    params = sig.parameters

    kwargs = {}
    if "embedding_dims" in params:
        kwargs["embedding_dims"] = IVIS_EMBED_DIM
    if "k" in params:
        kwargs["k"] = IVIS_K
    if "model" in params:
        kwargs["model"] = IVIS_MODEL_NAME
    if "batch_size" in params:
        kwargs["batch_size"] = IVIS_BATCH_SIZE
    if "verbose" in params:
        kwargs["verbose"] = 1
    if "prediction_data" in params:
        kwargs["prediction_data"] = True
    if "supervision_metric" in params:
        kwargs["supervision_metric"] = "euclidean"

    if "n_epochs" in params:
        kwargs["n_epochs"] = IVIS_EPOCHS
    elif "epochs" in params:
        kwargs["epochs"] = IVIS_EPOCHS
    elif "training_epochs" in params:
        kwargs["training_epochs"] = IVIS_EPOCHS

    try:
        model = Ivis(**kwargs)
    except TypeError:
        fallback_keys = ["prediction_data", "supervision_metric", "verbose"]
        kwargs2 = {k: v for k, v in kwargs.items() if k not in fallback_keys}
        model = Ivis(**kwargs2)

    model.fit(X_train)
    return model


def transform_and_clip_embedding(Z: np.ndarray) -> Tuple[np.ndarray, RobustScaler, np.ndarray, np.ndarray]:
    emb_scaler = RobustScaler(quantile_range=(5, 95))
    Zs = emb_scaler.fit_transform(Z)
    lower = np.quantile(Zs, 0.01, axis=0)
    upper = np.quantile(Zs, 0.99, axis=0)
    Zc = np.clip(Zs, lower, upper)
    return Zc.astype(np.float32), emb_scaler, lower.astype(np.float32), upper.astype(np.float32)


def apply_embedding_transform(Z: np.ndarray, emb_scaler: RobustScaler, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    Zs = emb_scaler.transform(Z)
    Zc = np.clip(Zs, lower, upper)
    return Zc.astype(np.float32)


def evaluate_hdbscan(Z: np.ndarray, model: hdbscan.HDBSCAN) -> Tuple[float, int, float]:
    labels = model.labels_
    non_noise = labels != -1
    n_non_noise = int(non_noise.sum())
    valid_cluster_ids = sorted(set(labels[non_noise])) if n_non_noise > 0 else []
    n_clusters = len(valid_cluster_ids)
    noise_rate = 1.0 - (n_non_noise / len(labels))

    if n_clusters < 2 or n_non_noise < 100:
        return -1e9, n_clusters, noise_rate

    eval_Z = Z[non_noise]
    eval_labels = labels[non_noise]
    if len(eval_labels) > HDBSCAN_EVAL_SAMPLE_ROWS:
        rng = np.random.default_rng(RANDOM_SEED)
        eval_idx = rng.choice(len(eval_labels), size=HDBSCAN_EVAL_SAMPLE_ROWS, replace=False)
        eval_Z = eval_Z[eval_idx]
        eval_labels = eval_labels[eval_idx]

    try:
        sil = silhouette_score(eval_Z, eval_labels)
    except Exception:
        sil = -1.0
    try:
        dbi = davies_bouldin_score(eval_Z, eval_labels)
    except Exception:
        dbi = 99.0

    cluster_penalty = 0.0
    if n_clusters < MIN_VALID_MICRO_CLUSTERS:
        cluster_penalty = 0.20 * (MIN_VALID_MICRO_CLUSTERS - n_clusters)

    score = sil - 0.12 * math.log1p(max(dbi, 1e-6)) - 0.10 * noise_rate - cluster_penalty
    return float(score), n_clusters, noise_rate


def search_hdbscan(Z: np.ndarray):
    best_model = None
    best_info: Dict[str, float] = {}
    best_score = -1e18

    print("[Step] 正在搜索 HDBSCAN 参数 ...")
    for mcs in HDBSCAN_MIN_CLUSTER_SIZE_CANDIDATES:
        for ms in HDBSCAN_MIN_SAMPLES_CANDIDATES:
            for eps in HDBSCAN_CLUSTER_EPS_CANDIDATES:
                model = hdbscan.HDBSCAN(
                    min_cluster_size=mcs,
                    min_samples=ms,
                    cluster_selection_epsilon=eps,
                    prediction_data=True,
                    gen_min_span_tree=False,
                    core_dist_n_jobs=-1,
                )
                model.fit(Z)
                score, n_clusters, noise_rate = evaluate_hdbscan(Z, model)
                print(
                    f"  min_cluster_size={mcs}, min_samples={ms}, eps={eps}, "
                    f"score={score:.4f}, clusters={n_clusters}, noise_rate={noise_rate:.3f}"
                )
                if score > best_score:
                    best_score = score
                    best_model = model
                    best_info = {
                        "min_cluster_size": mcs,
                        "min_samples": ms,
                        "cluster_selection_epsilon": eps,
                        "score": score,
                        "n_clusters": n_clusters,
                        "noise_rate": noise_rate,
                    }

    if best_model is None:
        raise RuntimeError("HDBSCAN 参数搜索失败。")
    return best_model, best_info


def derive_cluster_style_mapping(train_df: pd.DataFrame) -> pd.DataFrame:
    valid = train_df.loc[train_df["cluster_id"] >= 0].copy()
    if valid.empty:
        raise ValueError("训练样本中没有有效簇，无法命名驾驶风格。")

    agg_df = (
        valid.groupby("cluster_id", as_index=False)
        .agg(
            sample_count=("trip_id", "count"),
            overspeed_per10km=("overspeed_per10km", "median"),
            accel_per10km=("accel_per10km", "median"),
            decel_per10km=("decel_per10km", "median"),
            sharpturn_per10km=("sharpturn_per10km", "median"),
            overspeed_perh=("overspeed_perh", "median"),
            accel_perh=("accel_perh", "median"),
            decel_perh=("decel_perh", "median"),
            sharpturn_perh=("sharpturn_perh", "median"),
            peak_mean_ratio=("peak_mean_ratio", "median"),
            local_speed_pct=("local_speed_pct", "median"),
            rel_speed_z=("rel_speed_z", "median"),
            stop_ratio=("stop_ratio", "median"),
            grp_cv_speed=("grp_cv_speed", "median"),
            grp_iqr_speed=("grp_iqr_speed", "median"),
            mean_event_gap_s=("mean_event_gap_s", "median"),
            avg_speed=("avg_speed", "median"),
            fuel_l_per_100km=("fuel_l_per_100km", "median"),
        )
    )

    z = pd.DataFrame({"cluster_id": agg_df["cluster_id"]})
    for c in agg_df.columns:
        if c != "cluster_id":
            z[c] = zscore_series(agg_df[c])

    style_score = (
        0.18 * z["overspeed_per10km"] +
        0.14 * z["accel_per10km"] +
        0.14 * z["decel_per10km"] +
        0.08 * z["sharpturn_per10km"] +
        0.12 * z["overspeed_perh"] +
        0.08 * z["accel_perh"] +
        0.08 * z["decel_perh"] +
        0.04 * z["sharpturn_perh"] +
        0.05 * z["peak_mean_ratio"] +
        0.05 * z["local_speed_pct"] +
        0.04 * z["rel_speed_z"]
    )

    out = agg_df.copy()
    out["style_score"] = style_score.values

    values = out["style_score"].to_numpy(dtype=float)
    weights = out["sample_count"].to_numpy(dtype=float)

    q_calm = weighted_quantile(values, weights, CALM_TARGET_SHARE)
    q_aggr = weighted_quantile(values, weights, 1.0 - AGGR_TARGET_SHARE)

    style_names: List[str] = []
    for _, row in out.iterrows():
        if row["style_score"] <= q_calm:
            style_names.append("Calm")
        elif row["style_score"] >= q_aggr:
            style_names.append("Aggressive")
        else:
            style_names.append("Neutral")
    out["style_name"] = style_names

    return out.sort_values(["style_score", "sample_count"], ascending=[True, False]).reset_index(drop=True)


def export_full_style_results(
    features_parquet: Path,
    feature_cols: List[str],
    feature_scaler: RobustScaler,
    feature_weights: Dict[str, float],
    ivis_model: Ivis,
    emb_scaler: RobustScaler,
    emb_lower: np.ndarray,
    emb_upper: np.ndarray,
    cluster_model,
    cluster_style_map: pd.DataFrame,
    output_dir: Path,
    cluster_mode: str,
):
    pred_out = output_dir / "trip_style_for_env_model.parquet"
    vis_sample_out = output_dir / "embedding_vis_sample.csv"

    style_lookup = cluster_style_map.set_index("cluster_id")["style_name"].to_dict()
    writer = None
    vis_chunks: List[pd.DataFrame] = []

    pf = pq.ParquetFile(features_parquet)
    print("[Step] 正在执行全量风格推理与导出 ...")
    for batch in pf.iter_batches(batch_size=INFER_BATCH_SIZE):
        df = batch.to_pandas()

        X = df[feature_cols].astype(float).values
        Xs = feature_scaler.transform(X)
        w = np.array([feature_weights[c] for c in feature_cols], dtype=np.float32)
        Xw = Xs * w

        Z = ivis_model.transform(Xw.astype(np.float32))
        Zc = apply_embedding_transform(Z, emb_scaler, emb_lower, emb_upper)

        if cluster_mode == "hdbscan":
            labels, strengths = hdbscan.approximate_predict(cluster_model, Zc)
            strengths = np.asarray(strengths, dtype=float)
            labels = np.asarray(labels, dtype=int)
            labels[strengths < MEMBERSHIP_STRENGTH_THRESHOLD] = -1
        else:
            labels = cluster_model.predict(Zc).astype(int)
            strengths = np.ones(len(labels), dtype=float)

        style_name = pd.Series(labels).map(style_lookup).fillna("Noise").values

        out = df.copy()
        out["emb_x"] = Zc[:, 0]
        out["emb_y"] = Zc[:, 1]
        out["emb_z"] = Zc[:, 2]
        out["cluster_id"] = labels
        out["cluster_strength"] = strengths
        out["style_name"] = style_name
        out["is_valid_style"] = (out["style_name"] != "Noise").astype(int)

        if len(vis_chunks) < 8:
            take_n = min(max(VIS_SAMPLE_ROWS // 8, 2000), len(out))
            vis_chunks.append(out.sample(n=take_n, random_state=RANDOM_SEED))

        table = pa.Table.from_pandas(out, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(pred_out, table.schema, compression="zstd")
        writer.write_table(table)

    if writer is not None:
        writer.close()

    vis_df = pd.concat(vis_chunks, ignore_index=True) if vis_chunks else pd.DataFrame()
    if len(vis_df) > VIS_SAMPLE_ROWS:
        vis_df = vis_df.sample(VIS_SAMPLE_ROWS, random_state=RANDOM_SEED)
    vis_df.to_csv(vis_sample_out, index=False, encoding="utf-8-sig")

    con = duckdb.connect()
    con.execute("PRAGMA threads=8")

    grid_long = output_dir / "grid_time_style_distribution_long.csv"
    grid_wide = output_dir / "grid_time_style_distribution_wide.csv"
    driver_profile = output_dir / "driver_style_profile.csv"
    style_share_summary = output_dir / "style_share_summary.csv"

    con.execute(f"""
    COPY (
        WITH src AS (
            SELECT grid_x, grid_y, time_bin, style_name, COUNT(*) AS trip_count
            FROM read_parquet('{pred_out.as_posix()}')
            GROUP BY 1,2,3,4
        ),
        tot AS (
            SELECT grid_x, grid_y, time_bin, SUM(trip_count) AS total_trip_count
            FROM src
            GROUP BY 1,2,3
        )
        SELECT
            s.grid_x, s.grid_y, s.time_bin, s.style_name,
            s.trip_count,
            t.total_trip_count,
            1.0 * s.trip_count / GREATEST(t.total_trip_count, 1) AS style_share
        FROM src s
        JOIN tot t USING (grid_x, grid_y, time_bin)
        ORDER BY s.time_bin, s.grid_x, s.grid_y, s.style_name
    ) TO '{grid_long.as_posix()}' (HEADER, DELIMITER ',')
    """)

    con.execute(f"""
    COPY (
        WITH src AS (
            SELECT grid_x, grid_y, time_bin, style_name, COUNT(*) AS trip_count
            FROM read_parquet('{pred_out.as_posix()}')
            GROUP BY 1,2,3,4
        ),
        tot AS (
            SELECT grid_x, grid_y, time_bin, SUM(trip_count) AS total_trip_count
            FROM src
            GROUP BY 1,2,3
        )
        SELECT
            t.grid_x, t.grid_y, t.time_bin, t.total_trip_count,
            COALESCE(SUM(CASE WHEN s.style_name='Calm' THEN s.trip_count ELSE 0 END), 0) AS calm_count,
            COALESCE(SUM(CASE WHEN s.style_name='Neutral' THEN s.trip_count ELSE 0 END), 0) AS neutral_count,
            COALESCE(SUM(CASE WHEN s.style_name='Aggressive' THEN s.trip_count ELSE 0 END), 0) AS aggressive_count,
            COALESCE(SUM(CASE WHEN s.style_name='Noise' THEN s.trip_count ELSE 0 END), 0) AS noise_count,
            1.0 * COALESCE(SUM(CASE WHEN s.style_name='Calm' THEN s.trip_count ELSE 0 END), 0) / GREATEST(t.total_trip_count, 1) AS calm_share,
            1.0 * COALESCE(SUM(CASE WHEN s.style_name='Neutral' THEN s.trip_count ELSE 0 END), 0) / GREATEST(t.total_trip_count, 1) AS neutral_share,
            1.0 * COALESCE(SUM(CASE WHEN s.style_name='Aggressive' THEN s.trip_count ELSE 0 END), 0) / GREATEST(t.total_trip_count, 1) AS aggressive_share,
            1.0 * COALESCE(SUM(CASE WHEN s.style_name='Noise' THEN s.trip_count ELSE 0 END), 0) / GREATEST(t.total_trip_count, 1) AS noise_share
        FROM tot t
        LEFT JOIN src s USING (grid_x, grid_y, time_bin)
        GROUP BY 1,2,3,4
        ORDER BY time_bin, grid_x, grid_y
    ) TO '{grid_wide.as_posix()}' (HEADER, DELIMITER ',')
    """)

    con.execute(f"""
    COPY (
        WITH src AS (
            SELECT driver_id, style_name, COUNT(*) AS trip_count
            FROM read_parquet('{pred_out.as_posix()}')
            WHERE style_name <> 'Noise'
            GROUP BY 1,2
        ),
        tot AS (
            SELECT driver_id, SUM(trip_count) AS total_trip_count
            FROM src
            GROUP BY 1
        ),
        shares AS (
            SELECT
                s.driver_id,
                s.style_name,
                s.trip_count,
                t.total_trip_count,
                1.0 * s.trip_count / GREATEST(t.total_trip_count, 1) AS style_share,
                ROW_NUMBER() OVER (PARTITION BY s.driver_id ORDER BY s.trip_count DESC, s.style_name) AS rn
            FROM src s
            JOIN tot t USING (driver_id)
        )
        SELECT
            driver_id,
            MAX(total_trip_count) AS total_trip_count,
            SUM(CASE WHEN style_name='Calm' THEN trip_count ELSE 0 END) AS calm_count,
            SUM(CASE WHEN style_name='Neutral' THEN trip_count ELSE 0 END) AS neutral_count,
            SUM(CASE WHEN style_name='Aggressive' THEN trip_count ELSE 0 END) AS aggressive_count,
            SUM(CASE WHEN style_name='Calm' THEN style_share ELSE 0 END) AS calm_share,
            SUM(CASE WHEN style_name='Neutral' THEN style_share ELSE 0 END) AS neutral_share,
            SUM(CASE WHEN style_name='Aggressive' THEN style_share ELSE 0 END) AS aggressive_share,
            MAX(CASE WHEN rn=1 THEN style_name END) AS dominant_style
        FROM shares
        GROUP BY driver_id
        ORDER BY driver_id
    ) TO '{driver_profile.as_posix()}' (HEADER, DELIMITER ',')
    """)

    con.execute(f"""
    COPY (
        SELECT
            style_name,
            COUNT(*) AS trip_count,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 4) AS share_pct
        FROM read_parquet('{pred_out.as_posix()}')
        GROUP BY 1
        ORDER BY CASE style_name
            WHEN 'Calm' THEN 1
            WHEN 'Neutral' THEN 2
            WHEN 'Aggressive' THEN 3
            WHEN 'Noise' THEN 4
            ELSE 5 END
    ) TO '{style_share_summary.as_posix()}' (HEADER, DELIMITER ',')
    """)
    con.close()

    return pred_out, grid_long, grid_wide, driver_profile, style_share_summary


def plot_embedding_2d(vis_path: Path, output_dir: Path) -> None:
    plot_dir = ensure_dir(output_dir / "plots")
    df = pd.read_csv(vis_path)
    if df.empty:
        return

    plt.figure(figsize=(7.0, 5.8))
    for style in PLOT_STYLE_ORDER:
        sub = df[df["style_name"] == style]
        if sub.empty:
            continue
        plt.scatter(sub["emb_x"], sub["emb_y"], s=7, alpha=0.35, color=STYLE_COLORS[style], label=style)
    plt.xlabel("Embedding dim 1")
    plt.ylabel("Embedding dim 2")
    plt.title("Driving style embedding (2D)")
    plt.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(plot_dir / "fig_style_embedding_2d.png", bbox_inches="tight")
    plt.close()


def plot_embedding_3d(vis_path: Path, output_dir: Path) -> None:
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    plot_dir = ensure_dir(output_dir / "plots")
    df = pd.read_csv(vis_path)
    if df.empty:
        return

    fig = plt.figure(figsize=(7.4, 6.2))
    ax = fig.add_subplot(111, projection="3d")
    for style in PLOT_STYLE_ORDER:
        sub = df[df["style_name"] == style]
        if sub.empty:
            continue
        ax.scatter(sub["emb_x"], sub["emb_y"], sub["emb_z"], s=5, alpha=0.25, color=STYLE_COLORS[style], label=style)
    ax.set_xlabel("Emb1")
    ax.set_ylabel("Emb2")
    ax.set_zlabel("Emb3")
    ax.set_title("Driving style embedding (3D)")
    ax.legend(frameon=True, fontsize=8)
    plt.tight_layout()
    plt.savefig(plot_dir / "fig_style_embedding_3d.png", bbox_inches="tight")
    plt.close()


def plot_style_share(style_share_path: Path, output_dir: Path) -> None:
    plot_dir = ensure_dir(output_dir / "plots")
    df = pd.read_csv(style_share_path)
    df = df[df["style_name"].isin(PLOT_STYLE_ORDER)].copy()
    df["style_name"] = pd.Categorical(df["style_name"], categories=PLOT_STYLE_ORDER, ordered=True)
    df = df.sort_values("style_name")

    colors = [STYLE_COLORS.get(s, "#999999") for s in df["style_name"]]

    plt.figure(figsize=(6.6, 4.8))
    bars = plt.bar(df["style_name"].astype(str), df["share_pct"], color=colors)
    plt.ylabel("Share (%)")
    plt.title("Share of driving styles")
    for bar, v, n in zip(bars, df["share_pct"], df["trip_count"]):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{v:.2f}%\n(n={int(n):,})",
                 ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(plot_dir / "fig_style_share_bar.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6.0, 6.0))
    plt.pie(df["trip_count"], labels=df["style_name"], colors=colors,
            autopct=lambda p: f"{p:.2f}%", startangle=90, counterclock=False,
            wedgeprops={"width": 0.40, "edgecolor": "white"})
    plt.title("Share of driving styles")
    plt.tight_layout()
    plt.savefig(plot_dir / "fig_style_share_donut.png", bbox_inches="tight")
    plt.close()


def plot_cluster_score_map(cluster_profile_path: Path, output_dir: Path) -> None:
    plot_dir = ensure_dir(output_dir / "plots")
    df = pd.read_csv(cluster_profile_path)
    if df.empty:
        return

    plt.figure(figsize=(7.0, 5.8))
    for style in PLOT_STYLE_ORDER:
        sub = df[df["style_name"] == style]
        if sub.empty:
            continue
        plt.scatter(sub["style_score"], sub["sample_count"],
                    s=np.clip(sub["sample_count"] / 35, 25, 200),
                    color=STYLE_COLORS[style], alpha=0.85, label=style)
        for _, row in sub.iterrows():
            plt.text(row["style_score"], row["sample_count"], str(int(row["cluster_id"])),
                     fontsize=8, ha="center", va="center")
    plt.xlabel("Style score (low = calm, high = aggressive)")
    plt.ylabel("Cluster sample count")
    plt.title("Micro-cluster style score map")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(plot_dir / "fig_cluster_style_score_map.png", bbox_inches="tight")
    plt.close()


def plot_style_feature_profiles(pred_path: Path, output_dir: Path) -> None:
    plot_dir = ensure_dir(output_dir / "plots")
    cols = [
        "style_name", "avg_speed", "overspeed_per10km", "accel_per10km",
        "decel_per10km", "mean_event_gap_s"
    ]
    df = pd.read_parquet(pred_path, columns=cols)
    df = df[df["style_name"].isin(PLOT_STYLE_ORDER)]
    if df.empty:
        return
    summary = df.groupby("style_name", as_index=False).median(numeric_only=True)
    summary["style_name"] = pd.Categorical(summary["style_name"], categories=PLOT_STYLE_ORDER, ordered=True)
    summary = summary.sort_values("style_name")

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.6))
    plot_items = [
        ("overspeed_per10km", "Overspeed /10km"),
        ("accel_per10km", "Hard accel /10km"),
        ("decel_per10km", "Hard decel /10km"),
        ("mean_event_gap_s", "Mean event gap (s)"),
    ]
    for ax, (col, title) in zip(axes.flat, plot_items):
        ax.bar(summary["style_name"].astype(str), summary[col],
               color=[STYLE_COLORS[s] for s in summary["style_name"].astype(str)])
        ax.set_title(title)
    plt.suptitle("Behavior profiles of Calm / Neutral / Aggressive")
    plt.tight_layout()
    plt.savefig(plot_dir / "fig_style_behavior_profiles.png", bbox_inches="tight")
    plt.close()


def main() -> None:
    setup_matplotlib_font()
    output_dir = ensure_dir(OUTPUT_DIR)
    artifacts_dir = ensure_dir(output_dir / "artifacts")

    print(f"[Input] {INPUT_CSV}")
    print(f"[Output] {output_dir}")

    features_parquet, feature_cols = build_feature_table(INPUT_CSV, output_dir)
    print(f"[Info] 特征表已生成: {features_parquet}")

    train_df = load_training_sample(features_parquet, TRAIN_SAMPLE_ROWS)
    print(f"[Info] 训练样本量: {len(train_df):,}")

    Xw, feature_scaler, feature_weights = robust_scale_with_weighting(train_df, feature_cols)
    ivis_model = fit_ivis(Xw)
    Z = ivis_model.transform(Xw)
    Zc, emb_scaler, emb_lower, emb_upper = transform_and_clip_embedding(Z)

    cluster_model, best_info = search_hdbscan(Zc)
    print(f"[Info] 最优 HDBSCAN 参数: {best_info}")

    cluster_mode = "hdbscan"
    labels = cluster_model.labels_.astype(int)
    strengths = cluster_model.probabilities_.astype(float)
    labels[strengths < MEMBERSHIP_STRENGTH_THRESHOLD] = -1

    valid_micro_clusters = len(set(labels[labels >= 0]))
    if valid_micro_clusters < MIN_VALID_MICRO_CLUSTERS:
        print(f"[Warn] HDBSCAN 有效微簇数仅为 {valid_micro_clusters}，回退到 KMeans")
        km = MiniBatchKMeans(
            n_clusters=KMEANS_FALLBACK_CLUSTERS,
            random_state=RANDOM_SEED,
            batch_size=4096,
            max_iter=200,
            n_init=10,
        )
        labels = km.fit_predict(Zc).astype(int)
        strengths = np.ones(len(labels), dtype=float)
        cluster_model = km
        cluster_mode = "kmeans"
        print(f"[Info] 已切换到 KMeans 微簇模式，微簇数: {len(set(labels))}")
    else:
        print(f"[Info] HDBSCAN 有效微簇数: {valid_micro_clusters}")

    train_labeled = train_df.copy()
    train_labeled["emb_x"] = Zc[:, 0]
    train_labeled["emb_y"] = Zc[:, 1]
    train_labeled["emb_z"] = Zc[:, 2]
    train_labeled["cluster_id"] = labels
    train_labeled["cluster_strength"] = strengths

    cluster_style_map = derive_cluster_style_mapping(train_labeled)
    print("[Info] 簇-风格映射:")
    print(cluster_style_map[["cluster_id", "sample_count", "style_score", "style_name"]])

    cluster_style_map.to_csv(output_dir / "cluster_profiles.csv", index=False, encoding="utf-8-sig")

    artifact = {
        "feature_cols": feature_cols,
        "feature_weights": feature_weights,
        "hdbscan_best_info": best_info,
        "membership_strength_threshold": MEMBERSHIP_STRENGTH_THRESHOLD,
        "style_definition": "Calm / Neutral / Aggressive",
        "cluster_mode": cluster_mode,
        "calm_target_share": CALM_TARGET_SHARE,
        "aggressive_target_share": AGGR_TARGET_SHARE,
    }
    with open(artifacts_dir / "style_model_meta.json", "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)

    joblib.dump(feature_scaler, artifacts_dir / "feature_scaler.joblib")
    joblib.dump(emb_scaler, artifacts_dir / "embedding_scaler.joblib")
    joblib.dump({"lower": emb_lower, "upper": emb_upper}, artifacts_dir / "embedding_clip_bounds.joblib")
    if cluster_mode == "hdbscan":
        joblib.dump(cluster_model, artifacts_dir / "hdbscan_model.joblib")
    else:
        joblib.dump(cluster_model, artifacts_dir / "kmeans_model.joblib")
    save_ivis_model_safely(ivis_model, artifacts_dir / "ivis_model")

    pred_out, grid_long, grid_wide, driver_profile, style_share_summary = export_full_style_results(
        features_parquet=features_parquet,
        feature_cols=feature_cols,
        feature_scaler=feature_scaler,
        feature_weights=feature_weights,
        ivis_model=ivis_model,
        emb_scaler=emb_scaler,
        emb_lower=emb_lower,
        emb_upper=emb_upper,
        cluster_model=cluster_model,
        cluster_style_map=cluster_style_map,
        output_dir=output_dir,
        cluster_mode=cluster_mode,
    )

    plot_embedding_2d(output_dir / "embedding_vis_sample.csv", output_dir)
    plot_embedding_3d(output_dir / "embedding_vis_sample.csv", output_dir)
    plot_style_share(style_share_summary, output_dir)
    plot_cluster_score_map(output_dir / "cluster_profiles.csv", output_dir)
    plot_style_feature_profiles(pred_out, output_dir)

    print(f"[Info] 行程级风格文件: {pred_out}")
    print("\n========== 运行完成 ==========")
    print(f"输出目录: {output_dir}")
    print("核心输出文件：")
    print(f"1) {pred_out}")
    print(f"2) {grid_wide}")
    print(f"3) {grid_long}")
    print(f"4) {driver_profile}")
    print(f"5) {output_dir / 'cluster_profiles.csv'}")
    print(f"6) {style_share_summary}")
    print(f"7) {output_dir / 'plots'}")


if __name__ == "__main__":
    main()

