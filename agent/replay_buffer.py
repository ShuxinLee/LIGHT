"""Small replay buffer utilities for DQN-family agents.

This module keeps the replay semantics simple: fixed capacity, FIFO overwrite,
and uniform random mini-batch sampling without replacement. It is used only to
reduce Python overhead compared with deque + random.sample in long DQN runs.
"""

from __future__ import annotations

from typing import Any, List

import numpy as np


class RingReplayBuffer:
    """Fixed-size ring buffer with uniform random sampling."""

    def __init__(self, capacity: int):
        if int(capacity) <= 0:
            raise ValueError("Replay buffer capacity must be positive.")
        self.capacity = int(capacity)
        self._data: List[Any] = []
        self._next_idx = 0

    def __len__(self) -> int:
        return len(self._data)

    def append(self, item: Any) -> None:
        if len(self._data) < self.capacity:
            self._data.append(item)
        else:
            self._data[self._next_idx] = item
        self._next_idx = (self._next_idx + 1) % self.capacity

    def sample(self, batch_size: int) -> List[Any]:
        if int(batch_size) > len(self._data):
            raise ValueError(
                "Cannot sample batch_size={} from replay buffer with {} records.".format(
                    batch_size, len(self._data)
                )
            )
        indexes = np.random.choice(len(self._data), size=int(batch_size), replace=False)
        return [self._data[int(index)] for index in indexes]
