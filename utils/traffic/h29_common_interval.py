"""Match native trainer's temporal averaging without changing reward algebra."""

from __future__ import annotations

from typing import Sequence
import numpy as np


class NativeIntervalRewards:
    def __init__(self, nodes: int = 16, ticks: int = 20) -> None:
        if nodes <= 0 or ticks <= 0:
            raise ValueError("positive node and tick counts required")
        self.nodes = nodes
        self.ticks = ticks
        self.samples: list[np.ndarray] = []

    def add(self, rewards: Sequence[float]) -> None:
        values = np.asarray(rewards, dtype=np.float64)
        if values.shape != (self.nodes,) or not np.isfinite(values).all():
            raise ValueError("finite scalar reward required for each node")
        if len(self.samples) >= self.ticks:
            raise ValueError("too many ticks in one reward interval")
        self.samples.append(values.copy())

    def mean(self) -> np.ndarray:
        if len(self.samples) != self.ticks:
            raise ValueError("incomplete reward interval")
        return np.mean(np.stack(self.samples), axis=0)
