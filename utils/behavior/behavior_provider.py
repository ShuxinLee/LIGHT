"""Query driving behavior heterogeneity by intersection and simulation time.

This module only provides behavior heterogeneity data access. It does not
change RL state, reward, or action in Stage 2.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Tuple, Union

import pandas as pd

from .behavior_loader import BehaviorLoader
from .intersection_mapping import IntersectionGridMapping


BehaviorDict = Dict[str, Union[float, int, str]]
DEFAULT_BEHAVIOR: BehaviorDict = {
    "calm_share": 1.0 / 3.0,
    "neutral_share": 1.0 / 3.0,
    "aggressive_share": 1.0 / 3.0,
    "behavior_entropy": math.log(3.0),
    "dominant_style": "neutral",
    "total_trip_count": 0,
    "trip_count": 0,
    "is_default": True,
    "valid": False,
    "mapped_grid_id": "",
    "time_bin": "",
}


class BehaviorProvider:
    """Provide behavior distributions without touching RL state/reward/action."""

    def __init__(
        self,
        style_distribution_file: str,
        intersection_mapping_file: str,
        simulation_start_time: str = "",
        time_bin_minutes: int = 15,
        default_behavior: str = "uniform",
    ):
        self.style_distribution_file = style_distribution_file
        self.intersection_mapping_file = intersection_mapping_file
        self.simulation_start_time = simulation_start_time
        self.time_bin_minutes = int(time_bin_minutes or 15)
        self.default_behavior = default_behavior or "uniform"

        self.loader = BehaviorLoader(style_distribution_file)
        self.behavior_data = self.loader.load()
        self.mapping = IntersectionGridMapping(intersection_mapping_file).load()
        self._index = self._build_index()
        self._global_default = self._build_global_default()

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "BehaviorProvider":
        return cls(
            style_distribution_file=str(config.get("style_distribution_file", "")),
            intersection_mapping_file=str(config.get("intersection_mapping_file", "")),
            simulation_start_time=str(config.get("simulation_start_time", "")),
            time_bin_minutes=int(config.get("time_bin_minutes", 15) or 15),
            default_behavior=str(config.get("default_behavior", "uniform")),
        )

    def get_behavior(
        self,
        intersection_id: str,
        sim_time: Union[int, float, str, datetime, pd.Timestamp],
    ) -> BehaviorDict:
        grid = self.mapping.get_grid(intersection_id)
        if grid is None:
            return self._default()

        time_bin = self._align_time_bin(sim_time)
        key = (self._key_value(grid[0]), self._key_value(grid[1]), time_bin)
        behavior = self._index.get(key)
        if behavior is None:
            return self._default()
        return dict(behavior)

    def _build_index(self) -> Dict[Tuple[str, str, pd.Timestamp], BehaviorDict]:
        index: Dict[Tuple[str, str, pd.Timestamp], BehaviorDict] = {}
        if self.behavior_data.empty:
            return index
        for _, row in self.behavior_data.iterrows():
            key = (
                self._key_value(row["grid_x"]),
                self._key_value(row["grid_y"]),
                pd.Timestamp(row["time_bin"]),
            )
            index[key] = {
                "calm_share": float(row["calm_share"]),
                "neutral_share": float(row["neutral_share"]),
                "aggressive_share": float(row["aggressive_share"]),
                "behavior_entropy": float(row["behavior_entropy"]),
                "dominant_style": str(row["dominant_style"]),
                "total_trip_count": int(row["total_trip_count"]),
                "trip_count": int(row["total_trip_count"]),
                "is_default": False,
                "valid": True,
                "mapped_grid_id": f"{self._key_value(row['grid_x'])},{self._key_value(row['grid_y'])}",
                "time_bin": str(pd.Timestamp(row["time_bin"])),
            }
        return index

    def _build_global_default(self) -> BehaviorDict:
        if self.behavior_data.empty:
            return dict(DEFAULT_BEHAVIOR)

        total = float(self.behavior_data["total_trip_count"].sum())
        if total > 0:
            calm = float(
                (self.behavior_data["calm_share"] * self.behavior_data["total_trip_count"]).sum()
                / total
            )
            neutral = float(
                (self.behavior_data["neutral_share"] * self.behavior_data["total_trip_count"]).sum()
                / total
            )
            aggressive = float(
                (
                    self.behavior_data["aggressive_share"]
                    * self.behavior_data["total_trip_count"]
                ).sum()
                / total
            )
        else:
            calm = float(self.behavior_data["calm_share"].mean())
            neutral = float(self.behavior_data["neutral_share"].mean())
            aggressive = float(self.behavior_data["aggressive_share"].mean())

        shares = {
            "calm_share": calm,
            "neutral_share": neutral,
            "aggressive_share": aggressive,
        }
        dominant = max(shares, key=shares.get).replace("_share", "")
        entropy = -sum(value * math.log(value + 1e-12) for value in shares.values())
        return {
            **shares,
            "behavior_entropy": entropy,
            "dominant_style": dominant,
            "total_trip_count": 0,
            "trip_count": 0,
            "is_default": True,
            "valid": False,
            "mapped_grid_id": "",
            "time_bin": "",
        }

    def _default(self) -> BehaviorDict:
        if self.default_behavior.strip().lower() == "global_mean":
            return dict(self._global_default)
        return dict(DEFAULT_BEHAVIOR)

    def _align_time_bin(
        self,
        sim_time: Union[int, float, str, datetime, pd.Timestamp],
    ) -> pd.Timestamp:
        if isinstance(sim_time, (int, float)):
            timestamp = self._simulation_start_timestamp() + timedelta(seconds=float(sim_time))
        else:
            timestamp = pd.Timestamp(sim_time)

        minutes = max(self.time_bin_minutes, 1)
        if self.simulation_start_time:
            start = self._simulation_start_timestamp()
            elapsed = (timestamp - start).total_seconds()
            bin_index = math.floor(elapsed / (minutes * 60.0))
            return start + pd.Timedelta(minutes=bin_index * minutes)
        return pd.Timestamp(timestamp).floor(f"{minutes}min")

    def _simulation_start_timestamp(self) -> pd.Timestamp:
        if self.simulation_start_time:
            return pd.Timestamp(self.simulation_start_time)
        if not self.behavior_data.empty:
            return pd.Timestamp(self.behavior_data["time_bin"].min())
        return pd.Timestamp("1970-01-01 00:00:00")

    @staticmethod
    def _key_value(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)
