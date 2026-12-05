"""Configuration loading and path resolution."""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def project_path(*parts: str) -> str:
    return os.path.join(PROJECT_ROOT, *parts)


def _deep_update(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML config, resolving ``includes`` (relative to PROJECT_ROOT)."""
    if not os.path.isabs(path) and not os.path.exists(path):
        path = project_path(path)
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    merged: Dict[str, Any] = {}
    for inc in cfg.pop("includes", []) or []:
        merged = _deep_update(merged, load_config(project_path(inc)))
    merged = _deep_update(merged, cfg)
    data_root = os.environ.get("TRC_DATA_ROOT")
    if data_root and "network" in merged:
        for key in ("net_file", "route_file"):
            value = merged["network"].get(key, "")
            if value.replace("\\", "/").startswith("data/"):
                merged["network"][key] = os.path.join(data_root, *value.replace("\\", "/").split("/")[1:])
    if os.environ.get("SUMO_BINARY") and "sim" in merged:
        merged["sim"]["sumo_bin"] = os.environ["SUMO_BINARY"]
    return merged


def resolve(cfg: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def dump_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
