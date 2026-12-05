"""Learning components: MAPPO signal policy, group-based PPO routing policy,
shared joint action-value critic and counterfactual credit assignment.

The implementation keeps the standard PPO machinery intact (clipped surrogate,
GAE, value clipping) and adds the multi-timescale aggregation and the
counterfactual advantage on top of it, rather than replacing it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(dims: Sequence[int], out_act: bool = False) -> nn.Sequential:
    layers: List[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or out_act:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class SignalActor(nn.Module):
    """Shared-parameter policy with an intersection embedding (MAPPO actor)."""

    def __init__(self, obs_dim: int, n_actions: int, n_agents: int, hidden: int = 128):
        super().__init__()
        self.emb = nn.Embedding(n_agents, 16)
        self.body = mlp([obs_dim + 16, hidden, hidden])
        self.head = nn.Linear(hidden, n_actions)
        nn.init.orthogonal_(self.head.weight, 0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs: torch.Tensor, agent_ids: torch.Tensor) -> torch.Tensor:
        h = torch.cat([obs, self.emb(agent_ids)], dim=-1)
        return self.head(self.body(h))


class CentralCritic(nn.Module):
    def __init__(self, state_dim: int, hidden: int = 256):
        super().__init__()
        self.body = mlp([state_dim, hidden, hidden])
        self.head = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.head.weight, 1.0)
        nn.init.zeros_(self.head.bias)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(s)).squeeze(-1)


class RouteActor(nn.Module):
    """Group-level policy: one allocation distribution over K candidates per group."""

    def __init__(self, feat_dim: int, k: int, hidden: int = 128):
        super().__init__()
        self.body = mlp([feat_dim, hidden, hidden])
        self.head = nn.Linear(hidden, k)
        nn.init.orthogonal_(self.head.weight, 0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(feat))


class JointQCritic(nn.Module):
    """Q(S, e_r, e_s): shared action-value function over the two policy heads."""

    def __init__(self, state_dim: int, route_emb_dim: int, signal_emb_dim: int,
                 hidden: int = 256):
        super().__init__()
        self.s_body = mlp([state_dim, hidden])
        self.j_body = mlp([hidden + route_emb_dim + signal_emb_dim, hidden, hidden])
        self.head = nn.Linear(hidden, 1)

    def forward(self, s: torch.Tensor, e_r: torch.Tensor, e_s: torch.Tensor) -> torch.Tensor:
        h = self.s_body(s)
        h = torch.cat([h, e_r, e_s], dim=-1)
        return self.head(self.j_body(h)).squeeze(-1)


# --------------------------------------------------------------------- buffers
@dataclass
class SignalBatch:
    obs: List[np.ndarray] = field(default_factory=list)
    aids: List[int] = field(default_factory=list)
    act: List[int] = field(default_factory=list)
    logp: List[float] = field(default_factory=list)
    mask: List[np.ndarray] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    dones: List[float] = field(default_factory=list)
    t: List[int] = field(default_factory=list)
    q_cf: List[float] = field(default_factory=list)

    def clear(self):
        for f in self.__dataclass_fields__:
            getattr(self, f).clear()

    def __len__(self):
        return len(self.act)


@dataclass
class RouteBatch:
    feats: List[np.ndarray] = field(default_factory=list)        # (n_groups, F)
    probs: List[np.ndarray] = field(default_factory=list)        # (n_groups, K)
    counts: List[np.ndarray] = field(default_factory=list)       # (n_groups, K)
    masks: List[np.ndarray] = field(default_factory=list)
    logp: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    dones: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    t: List[int] = field(default_factory=list)
    emb: List[np.ndarray] = field(default_factory=list)
    n_veh: List[int] = field(default_factory=list)

    def clear(self):
        for f in self.__dataclass_fields__:
            getattr(self, f).clear()

    def __len__(self):
        return len(self.logp)


# ------------------------------------------------------------------- utilities
def masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logits = logits.masked_fill(~mask, -1e9)
    return torch.softmax(logits, dim=-1)


def gae(rewards: np.ndarray, values: np.ndarray, next_values: np.ndarray,
        dones: np.ndarray, gamma: float, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values[t] * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values
