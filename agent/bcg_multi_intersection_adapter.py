"""Network-level batch adapter for BCG-PPO graph forward.

The adapter collects per-intersection observations from existing independent
agents and exposes a graph-batch forward path. It does not change environment
stepping, reward, action space, routing, or the PPO objective.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import torch


class BCGMultiIntersectionForwardAdapter:
    """Collect all intersection features and provide adjacency on device."""

    def __init__(self, owner, adjacency_file: str = "", agents: Optional[Iterable] = None):
        self.owner = owner
        self.world = owner.world
        self.device = owner.device
        self.agents: List = list(agents) if agents is not None else [owner]
        self.adjacency_file = adjacency_file
        self.adjacency = self._load_adjacency(adjacency_file)

    def link_agents(self, agents: Iterable) -> None:
        self.agents = list(agents)
        self.adjacency = self._load_adjacency(self.adjacency_file)

    def _load_adjacency(self, adjacency_file: str) -> torch.Tensor:
        n = max(len(self.agents), 1)
        if adjacency_file and Path(adjacency_file).exists():
            adjacency = np.load(adjacency_file).astype(np.float32)
            if adjacency.shape == (n, n):
                return torch.as_tensor(adjacency, dtype=torch.float32, device=self.device)
        return torch.eye(n, dtype=torch.float32, device=self.device)

    def feature_matrix(self, current_agent=None, ob=None, phase=None) -> np.ndarray:
        rows = []
        for agent in self.agents:
            if current_agent is agent and ob is not None and phase is not None:
                agent_ob = ob
                agent_phase = phase
            else:
                agent_ob = agent.get_ob()
                agent_phase = agent.get_phase()
            rows.append(np.squeeze(agent._build_feature(agent_ob, agent_phase), axis=0))
        return np.asarray(rows, dtype=np.float32)

    def tensor_feature_matrix(self, current_agent=None, ob=None, phase=None) -> torch.Tensor:
        matrix = self.feature_matrix(current_agent=current_agent, ob=ob, phase=phase)
        return torch.as_tensor(matrix, dtype=torch.float32, device=self.device)

    def node_index(self, agent) -> int:
        try:
            return self.agents.index(agent)
        except ValueError:
            return int(getattr(agent, "rank", 0))

