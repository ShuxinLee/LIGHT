"""PFRL DoubleDQN integration, isolated from existing registered agents."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pfrl
import torch
from torch import nn

from utils.traffic.movement_competition_q import MovementCompetitionQ


def batch_movements(observations: Sequence[Any], device: torch.device, phi: Any) -> tuple[torch.Tensor, ...]:
    observations = [phi(observation) for observation in observations]
    width = max(observation[0].shape[0] for observation in observations)
    phases = max(observation[2].shape[0] for observation in observations)
    traffic = np.zeros((len(observations), width, 10), dtype=np.float32)
    behavior = np.zeros((len(observations), width, 15), dtype=np.float32)
    allowed = np.zeros((len(observations), phases, width), dtype=bool)
    for index, (x, b, mask) in enumerate(observations):
        traffic[index, :len(x)] = x
        behavior[index, :len(x)] = b
        allowed[index, :len(mask), :len(x)] = mask
    return tuple(torch.as_tensor(value, device=device) for value in (traffic, behavior, allowed))


class PFRLMovementQ(nn.Module):
    def __init__(self, use_behavior: bool) -> None:
        super().__init__()
        self.core = MovementCompetitionQ(use_behavior=use_behavior)

    def forward(self, batch: tuple[torch.Tensor, ...]) -> Any:
        traffic, behavior, mask = batch
        return pfrl.action_value.DiscreteActionValue(self.core(traffic, mask, behavior))


def build_learner(use_behavior: bool, settings: dict[str, Any]) -> Any:
    model = PFRLMovementQ(use_behavior)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    explorer = pfrl.explorers.LinearDecayEpsilonGreedy(
        settings["epsilon_start"], settings["epsilon_end"],
        settings["epsilon_decay_transitions"], lambda: int(np.random.randint(4)))
    return pfrl.agents.DoubleDQN(
        model, optimizer, pfrl.replay_buffers.ReplayBuffer(settings["replay_capacity"]),
        settings["gamma"], explorer, gpu=-1, batch_states=batch_movements,
        replay_start_size=settings["replay_start_size"], minibatch_size=settings["minibatch_size"],
        update_interval=settings["update_interval"], target_update_interval=settings["target_update_interval"],
        max_grad_norm=settings["max_grad_norm"], clip_delta=True)
