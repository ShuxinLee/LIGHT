"""H29 phase-value prototype; not a registered or validated traffic controller."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from utils.traffic.phase_pressure import build_phase_topology


@dataclass(frozen=True)
class MovementLayout:
    intersection_id: str
    movements: tuple[tuple[str, str], ...]
    phase_movement_mask: np.ndarray


def build_movement_layout(intersection: Any) -> MovementLayout:
    """Preserve runtime action order rather than copying an example grid map."""
    phases = build_phase_topology(intersection)
    movements = tuple(sorted({link for phase in phases for link in phase.links}))
    indices = {movement: index for index, movement in enumerate(movements)}
    mask = np.zeros((len(phases), len(movements)), dtype=bool)
    for phase in phases:
        for link in phase.links:
            mask[phase.action_index, indices[link]] = True
    mask.setflags(write=False)
    return MovementLayout(str(intersection.id), movements, mask)


class MovementCompetitionQ(nn.Module):
    """Small shared phase-competition network with a capacity-matched ablation.

    The subsequent agent must use PFRL's DoubleDQN and the frozen reward adapter.
    This module neither queries SUMO nor chooses or applies simulator actions.
    """

    def __init__(
        self,
        traffic_dim: int = 10,
        behavior_dim: int = 15,
        hidden_dim: int = 20,
        use_behavior: bool = False,
    ) -> None:
        super().__init__()
        if min(traffic_dim, behavior_dim, hidden_dim) <= 0:
            raise ValueError("positive feature and hidden dimensions required")
        self.traffic_dim = traffic_dim
        self.behavior_dim = behavior_dim
        self.use_behavior = use_behavior
        self.movement_encoder = nn.Sequential(
            nn.Linear(traffic_dim + behavior_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.phase_head = nn.Linear(hidden_dim, 1)
        self.competition = nn.Sequential(
            nn.Linear(3 * hidden_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Both arms start with exactly the same behavior-neutral phase values.
        with torch.no_grad():
            self.movement_encoder[0].weight[:, traffic_dim:].zero_()

    def forward(
        self,
        traffic: Tensor,
        allowed: Tensor,
        behavior: Tensor | None = None,
    ) -> Tensor:
        if traffic.ndim != 3 or traffic.shape[-1] != self.traffic_dim:
            raise ValueError("traffic must be [batch, movements, traffic_dim]")
        if not torch.is_floating_point(traffic) or not torch.isfinite(traffic).all():
            raise ValueError("traffic must contain finite floating-point features")
        if allowed.dtype != torch.bool or allowed.ndim != 3:
            raise ValueError("allowed must be a boolean [batch, phases, movements] mask")
        if (
            allowed.shape[0] != traffic.shape[0]
            or allowed.shape[2] != traffic.shape[1]
            or min(allowed.shape) <= 0
            or allowed.device != traffic.device
        ):
            raise ValueError("phase/movement batch or device mismatch")
        valid = allowed.any(dim=-1)
        if not valid.any(dim=-1).all():
            raise ValueError("every intersection needs at least one legal phase")
        if self.use_behavior and behavior is not None:
            expected = (*traffic.shape[:2], self.behavior_dim)
            if (
                behavior.shape != expected
                or behavior.dtype != traffic.dtype
                or behavior.device != traffic.device
                or not torch.isfinite(behavior).all()
            ):
                raise ValueError("behavior feature shape/dtype/device/value mismatch")
            context = behavior
        else:
            context = traffic.new_zeros((*traffic.shape[:2], self.behavior_dim))

        features = self.movement_encoder(torch.cat((traffic, context), dim=-1))
        membership = allowed.to(traffic.dtype)
        phases = torch.bmm(membership, features)
        count = allowed.shape[1]
        own = phases.unsqueeze(2).expand(-1, -1, count, -1)
        other = phases.unsqueeze(1).expand(-1, count, -1, -1)
        overlap = (torch.bmm(membership, membership.transpose(1, 2)) > 0)
        pair_input = torch.cat(
            (own, other, own - other, overlap.to(traffic.dtype).unsqueeze(-1)), dim=-1
        )
        pair_values = self.competition(pair_input).squeeze(-1)
        pair_mask = valid.unsqueeze(2) & valid.unsqueeze(1)
        diagonal = torch.eye(count, dtype=torch.bool, device=traffic.device)
        pair_mask = pair_mask & ~diagonal.unsqueeze(0)
        competition = (pair_values * pair_mask).sum(dim=-1)
        competition = competition / pair_mask.sum(dim=-1).clamp_min(1)
        scores = self.phase_head(phases).squeeze(-1) + competition
        return scores.masked_fill(~valid, float("-inf"))
