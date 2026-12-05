"""Small dense behavior graph helpers for signal intersections."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd


REQUIRED_MAPPING_COLUMNS = {"intersection_id", "grid_x", "grid_y"}


def load_intersection_mapping(mapping_file: str) -> pd.DataFrame:
    path = Path(mapping_file)
    if not path.exists():
        raise FileNotFoundError(f"Intersection mapping file not found: {mapping_file}")
    frame = pd.read_csv(path)
    missing = REQUIRED_MAPPING_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Intersection mapping missing columns: {sorted(missing)}")
    if "intersection_x" not in frame.columns or "intersection_y" not in frame.columns:
        frame["intersection_x"] = pd.to_numeric(frame["grid_x"], errors="coerce")
        frame["intersection_y"] = pd.to_numeric(frame["grid_y"], errors="coerce")
    return frame


def build_knn_edges(frame: pd.DataFrame, k: int = 4) -> pd.DataFrame:
    """Build directed k-nearest-neighbor edges plus self loops."""
    ids = frame["intersection_id"].astype(str).tolist()
    xy = frame[["intersection_x", "intersection_y"]].astype(float).to_numpy()
    n = len(ids)
    edges = []
    for i in range(n):
        distances = np.linalg.norm(xy - xy[i], axis=1)
        order = np.argsort(distances)
        for j in order[: min(k + 1, n)]:
            edge_type = "self" if i == j else "knn"
            edges.append(
                {
                    "source": ids[i],
                    "target": ids[j],
                    "source_index": i,
                    "target_index": int(j),
                    "distance": float(distances[j]),
                    "edge_type": edge_type,
                }
            )
    return pd.DataFrame(edges)


def adjacency_from_edges(edges: pd.DataFrame, num_nodes: int) -> np.ndarray:
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for _, row in edges.iterrows():
        adj[int(row["source_index"]), int(row["target_index"])] = 1.0
    np.fill_diagonal(adj, 1.0)
    return adj


def build_behavior_graph(
    mapping_file: str,
    edge_file: str,
    adjacency_file: str,
    k: int = 4,
) -> Tuple[pd.DataFrame, np.ndarray]:
    frame = load_intersection_mapping(mapping_file)
    edges = build_knn_edges(frame, k=k)
    adjacency = adjacency_from_edges(edges, len(frame))

    edge_path = Path(edge_file)
    edge_path.parent.mkdir(parents=True, exist_ok=True)
    edges.to_csv(edge_path, index=False)

    adjacency_path = Path(adjacency_file)
    adjacency_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(adjacency_path, adjacency)
    return edges, adjacency


def graph_summary(edges: pd.DataFrame, adjacency: np.ndarray) -> dict:
    return {
        "num_nodes": int(adjacency.shape[0]),
        "num_edges": int(len(edges)),
        "self_loops": int(np.trace(adjacency)),
        "density": float(adjacency.sum() / max(adjacency.size, 1)),
        "symmetric": bool(np.allclose(adjacency, adjacency.T)),
    }

