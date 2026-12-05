"""Load grid-time driving behavior style distributions.

This module only provides behavior heterogeneity data access. It does not
change RL state, reward, or action in Stage 2.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, Optional

import pandas as pd


STANDARD_COLUMNS = [
    "grid_x",
    "grid_y",
    "time_bin",
    "total_trip_count",
    "calm_share",
    "neutral_share",
    "aggressive_share",
    "behavior_entropy",
    "dominant_style",
]

STYLE_NAMES = ("calm", "neutral", "aggressive")
EPS = 1e-12


def _normalize_column_name(name: object) -> str:
    text = str(name).strip().lower()
    for token in (" ", "-", "."):
        text = text.replace(token, "_")
    while "__" in text:
        text = text.replace("__", "_")
    return text


def _first_existing(columns: Dict[str, str], aliases: Iterable[str]) -> Optional[str]:
    for alias in aliases:
        normalized = _normalize_column_name(alias)
        if normalized in columns:
            return columns[normalized]
    return None


def _empty_behavior_frame() -> pd.DataFrame:
    frame = pd.DataFrame(columns=STANDARD_COLUMNS)
    frame["time_bin"] = pd.to_datetime(frame["time_bin"])
    return frame


class BehaviorLoader:
    """Read and standardize grid-time driving style distribution CSV files."""

    def __init__(self, style_distribution_file: str):
        self.style_distribution_file = style_distribution_file
        self.warning: Optional[str] = None
        self.data: pd.DataFrame = _empty_behavior_frame()

    def load(self) -> pd.DataFrame:
        path = Path(self.style_distribution_file)
        if not self.style_distribution_file or not path.exists():
            self.warning = (
                "Behavior style distribution file is missing; "
                "uniform fallback values will be used."
            )
            self.data = _empty_behavior_frame()
            return self.data

        raw = pd.read_csv(path)
        self.data = self._standardize(raw)
        return self.data

    def _standardize(self, raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            return _empty_behavior_frame()

        original_by_normalized = {
            _normalize_column_name(column): column for column in raw.columns
        }
        grid_x_col = _first_existing(original_by_normalized, ("grid_x", "gridx", "x"))
        grid_y_col = _first_existing(original_by_normalized, ("grid_y", "gridy", "y"))
        time_col = _first_existing(
            original_by_normalized,
            ("time_bin", "timebin", "time", "datetime", "timestamp"),
        )
        if not grid_x_col or not grid_y_col or not time_col:
            raise ValueError(
                "Behavior CSV must contain grid_x, grid_y, and time_bin columns."
            )

        frame = pd.DataFrame()
        frame["grid_x"] = raw[grid_x_col]
        frame["grid_y"] = raw[grid_y_col]
        frame["time_bin"] = pd.to_datetime(raw[time_col])

        count_columns = self._find_style_columns(
            original_by_normalized,
            suffix="count",
            include_bare_style=True,
            raw=raw,
        )
        share_columns = self._find_style_columns(
            original_by_normalized,
            suffix="share",
            include_bare_style=True,
            raw=raw,
        )

        total_col = _first_existing(
            original_by_normalized,
            ("total_trip_count", "trip_count", "total_count", "total"),
        )
        if total_col:
            frame["total_trip_count"] = pd.to_numeric(raw[total_col], errors="coerce").fillna(0.0)
        else:
            frame["total_trip_count"] = 0.0

        has_counts = all(count_columns[style] is not None for style in STYLE_NAMES)
        has_shares = all(share_columns[style] is not None for style in STYLE_NAMES)

        if has_counts:
            for style in STYLE_NAMES:
                frame[f"{style}_count"] = pd.to_numeric(
                    raw[count_columns[style]], errors="coerce"
                ).fillna(0.0)
            frame["total_trip_count"] = frame[
                [f"{style}_count" for style in STYLE_NAMES]
            ].sum(axis=1)
            grouped = self._aggregate_counts(frame)
        elif has_shares:
            for style in STYLE_NAMES:
                frame[f"{style}_share"] = pd.to_numeric(
                    raw[share_columns[style]], errors="coerce"
                ).fillna(0.0)
            grouped = self._aggregate_shares(frame)
        else:
            raise ValueError(
                "Behavior CSV must contain either style count columns or style share columns."
            )

        return self._finalize(grouped)

    def _find_style_columns(
        self,
        columns: Dict[str, str],
        suffix: str,
        include_bare_style: bool,
        raw: pd.DataFrame,
    ) -> Dict[str, Optional[str]]:
        found: Dict[str, Optional[str]] = {}
        for style in STYLE_NAMES:
            aliases = [f"{style}_{suffix}", f"{suffix}_{style}"]
            if include_bare_style:
                aliases.append(style)
            candidate = _first_existing(columns, aliases)
            if candidate and include_bare_style and _normalize_column_name(candidate) == style:
                looks_like_count = self._bare_style_column_looks_like_count(raw[candidate])
                if suffix == "count" and not looks_like_count:
                    candidate = None
                if suffix == "share" and looks_like_count:
                    candidate = None
            found[style] = candidate
        return found

    @staticmethod
    def _bare_style_column_looks_like_count(series: pd.Series) -> bool:
        values = pd.to_numeric(series, errors="coerce").dropna()
        if values.empty:
            return True
        return bool((values > 1.0).any())

    @staticmethod
    def _aggregate_counts(frame: pd.DataFrame) -> pd.DataFrame:
        grouped = frame.groupby(["grid_x", "grid_y", "time_bin"], as_index=False)[
            ["calm_count", "neutral_count", "aggressive_count"]
        ].sum()
        grouped["total_trip_count"] = grouped[
            ["calm_count", "neutral_count", "aggressive_count"]
        ].sum(axis=1)
        for style in STYLE_NAMES:
            grouped[f"{style}_share"] = grouped[f"{style}_count"].where(
                grouped["total_trip_count"] <= 0,
                grouped[f"{style}_count"] / grouped["total_trip_count"],
            )
        zero_total = grouped["total_trip_count"] <= 0
        for style in STYLE_NAMES:
            grouped.loc[zero_total, f"{style}_share"] = 1.0 / 3.0
        return grouped

    @staticmethod
    def _aggregate_shares(frame: pd.DataFrame) -> pd.DataFrame:
        share_cols = [f"{style}_share" for style in STYLE_NAMES]
        grouped_rows = []
        for keys, group in frame.groupby(["grid_x", "grid_y", "time_bin"], sort=False):
            weights = group["total_trip_count"].astype(float)
            row = {
                "grid_x": keys[0],
                "grid_y": keys[1],
                "time_bin": keys[2],
                "total_trip_count": float(weights.sum()),
            }
            if weights.sum() > 0:
                for col in share_cols:
                    row[col] = float((group[col] * weights).sum() / weights.sum())
            else:
                for col in share_cols:
                    row[col] = float(group[col].mean())
            grouped_rows.append(row)
        return pd.DataFrame(grouped_rows)

    @staticmethod
    def _finalize(grouped: pd.DataFrame) -> pd.DataFrame:
        if grouped.empty:
            return _empty_behavior_frame()

        share_cols = [f"{style}_share" for style in STYLE_NAMES]
        grouped[share_cols] = grouped[share_cols].clip(lower=0.0)
        share_sum = grouped[share_cols].sum(axis=1)
        valid = share_sum > 0
        grouped.loc[valid, share_cols] = grouped.loc[valid, share_cols].div(
            share_sum[valid], axis=0
        )
        grouped.loc[~valid, share_cols] = 1.0 / 3.0

        grouped["behavior_entropy"] = grouped.apply(
            lambda row: -sum(
                float(row[col]) * math.log(float(row[col]) + EPS) for col in share_cols
            ),
            axis=1,
        )
        grouped["dominant_style"] = grouped[share_cols].idxmax(axis=1).str.replace(
            "_share", "", regex=False
        )
        grouped["total_trip_count"] = grouped["total_trip_count"].round().astype(int)

        return grouped[STANDARD_COLUMNS].sort_values(
            ["grid_x", "grid_y", "time_bin"]
        ).reset_index(drop=True)
