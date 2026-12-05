"""Intersection-to-grid mapping reader.

This module only provides behavior heterogeneity data access. It does not
change RL state, reward, or action in Stage 2.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd


def _normalize_column_name(name: object) -> str:
    text = str(name).strip().lower()
    for token in (" ", "-", "."):
        text = text.replace(token, "_")
    while "__" in text:
        text = text.replace("__", "_")
    return text


def _find_column(columns: Dict[str, str], *aliases: str) -> Optional[str]:
    for alias in aliases:
        normalized = _normalize_column_name(alias)
        if normalized in columns:
            return columns[normalized]
    return None


class IntersectionGridMapping:
    """Load intersection_id, grid_x, grid_y mappings from CSV."""

    def __init__(self, mapping_file: str):
        self.mapping_file = mapping_file
        self.warning: Optional[str] = None
        self.mapping: Dict[str, Tuple[object, object]] = {}

    def load(self) -> "IntersectionGridMapping":
        path = Path(self.mapping_file)
        if not self.mapping_file or not path.exists():
            self.warning = (
                "Intersection grid mapping file is missing. "
                "BehaviorProvider will return default behavior values."
            )
            self.mapping = {}
            return self

        raw = pd.read_csv(path)
        columns = {_normalize_column_name(column): column for column in raw.columns}
        intersection_col = _find_column(
            columns,
            "intersection_id",
            "intersection",
            "intersectionid",
            "junction_id",
            "junction",
            "id",
        )
        grid_x_col = _find_column(columns, "grid_x", "gridx", "x")
        grid_y_col = _find_column(columns, "grid_y", "gridy", "y")
        if not intersection_col or not grid_x_col or not grid_y_col:
            raise ValueError(
                "intersection_grid_mapping.csv must contain intersection_id, grid_x, grid_y."
            )

        self.mapping = {
            str(row[intersection_col]): (row[grid_x_col], row[grid_y_col])
            for _, row in raw.iterrows()
        }
        return self

    def get_grid(self, intersection_id: str) -> Optional[Tuple[object, object]]:
        return self.mapping.get(str(intersection_id))
