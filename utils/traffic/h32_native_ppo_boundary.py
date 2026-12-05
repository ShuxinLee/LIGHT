"""External native PPO comparator: explicit reset GAE, original optimizer loop."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from agent.ppo import PPOAgent
from utils.traffic.h32_on_policy_interface import segmented_gae


class BoundaryAwareNativePPO(PPOAgent):
    """Preserve native1024/128/128/4epochs; disclose corrected reset semantics."""

    def __init__(self, world: Any, rank: int) -> None:
        super().__init__(world, rank)
        self.reset_after: list[bool] = []
        self.native_updates = 0

    def remember_boundary(self, last_obs: Any, last_phase: Any, actions: Any,
                          actions_prob: Any, rewards: Any, obs: Any, cur_phase: Any,
                          *, terminal: bool, truncated: bool, key: Any = None) -> None:
        if not isinstance(terminal, bool) or not isinstance(truncated, bool) or terminal and truncated:
            raise ValueError("true terminal and time-limit truncation must be distinct")
        super().remember(last_obs, last_phase, actions, actions_prob, rewards, obs,
                         cur_phase, terminal, key)
        self.reset_after.append(terminal or truncated)

    def _compute_gae(self, rewards: Tensor, dones: Tensor, values: Tensor,
                     next_values: Tensor) -> tuple[Tensor, Tensor]:
        if len(self.reset_after) != len(rewards):
            raise ValueError("native comparator explicit boundary receipts missing")
        zeros = torch.zeros_like(rewards)
        pack = lambda x: torch.stack((x, zeros, zeros), -1)
        advantage, targets = segmented_gae(pack(rewards), pack(values), pack(next_values),
            dones.bool(), torch.tensor(self.reset_after, dtype=torch.bool, device=self.device),
            gamma=self.gamma, gae_lambda=self.gae_lambda)
        advantage = advantage[:, 0]
        return (advantage - advantage.mean()) / (advantage.std() + 1e-8), targets[:, 0]

    def train(self) -> float:
        ready = self.buffer.ready()
        result = super().train()
        if ready:
            self.reset_after.clear()
            self.native_updates += 1
        return result
