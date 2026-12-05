"""Behavior-confidence modules for signal-control-only RL agents.

These modules encode driving behavior heterogeneity as an observation-side
representation. They do not change reward, action space, route choice, or
traffic assignment logic.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


EPS = 1e-8


def split_behavior_tail(x: torch.Tensor, behavior_dim: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split an observation into traffic features and behavior tail features."""
    if behavior_dim <= 0:
        empty = x.new_zeros((*x.shape[:-1], 0))
        return x, empty
    if x.shape[-1] < behavior_dim:
        raise ValueError(
            f"Observation dimension {x.shape[-1]} is smaller than behavior_dim={behavior_dim}."
        )
    return x[..., :-behavior_dim], x[..., -behavior_dim:]


def compute_behavior_confidence(
    behavior_obs: torch.Tensor,
    trip_count: Optional[torch.Tensor] = None,
    max_trip_count: float = 10.0,
) -> torch.Tensor:
    """Estimate confidence from entropy and optional sample count.

    The default behavior tail is [calm, neutral, aggressive, entropy_norm].
    Uniform fallback observations therefore have entropy_norm near 1 and low
    confidence; concentrated observed behavior has lower entropy and higher
    confidence. If trip_count is available, it further downweights sparse bins.
    """
    if behavior_obs.shape[-1] == 0:
        return behavior_obs.new_zeros((*behavior_obs.shape[:-1], 1))

    entropy_norm = behavior_obs[..., 3:4] if behavior_obs.shape[-1] >= 4 else None
    if entropy_norm is None:
        shares = behavior_obs[..., :3].clamp_min(EPS)
        entropy = -(shares * shares.log()).sum(dim=-1, keepdim=True)
        entropy_norm = entropy / math.log(3.0)
    confidence = 1.0 - entropy_norm.clamp(0.0, 1.0)

    if trip_count is not None:
        count = trip_count.to(dtype=behavior_obs.dtype, device=behavior_obs.device)
        if count.ndim == behavior_obs.ndim - 1:
            count = count.unsqueeze(-1)
        count_conf = (count / max(float(max_trip_count), 1.0)).clamp(0.0, 1.0)
        confidence = confidence * count_conf

    return confidence.clamp(0.0, 1.0)


class TrafficEncoder(nn.Module):
    """Traffic observation encoder."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: Optional[int] = None):
        super().__init__()
        output_dim = int(output_dim or hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BehaviorEncoder(nn.Module):
    """Behavior share/entropy encoder."""

    def __init__(self, input_dim: int = 4, hidden_dim: int = 32, output_dim: Optional[int] = None):
        super().__init__()
        output_dim = int(output_dim or hidden_dim)
        if int(input_dim) <= 0:
            self.net = None
            self.output_dim = output_dim
        else:
            self.net = nn.Sequential(
                nn.Linear(int(input_dim), int(hidden_dim)),
                nn.ReLU(),
                nn.Linear(int(hidden_dim), output_dim),
                nn.ReLU(),
            )
            self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.net is None or x.shape[-1] == 0:
            return x.new_zeros((*x.shape[:-1], self.output_dim))
        return self.net(x)


class ConfidenceGate(nn.Module):
    """Gate behavior embeddings by data confidence."""

    def __init__(self, behavior_hidden_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(int(behavior_hidden_dim) + 1, int(output_dim))

    def forward(self, behavior_hidden: torch.Tensor, confidence: torch.Tensor) -> torch.Tensor:
        if confidence.ndim == behavior_hidden.ndim - 1:
            confidence = confidence.unsqueeze(-1)
        gate_input = torch.cat([behavior_hidden, confidence], dim=-1)
        gate = torch.sigmoid(self.linear(gate_input))
        return gate * confidence.clamp(0.0, 1.0)


class BehaviorConfidenceFusion(nn.Module):
    """Fuse traffic and behavior embeddings with a confidence-gated residual."""

    def __init__(
        self,
        traffic_dim: int,
        behavior_dim: int,
        fused_dim: int,
        fusion: str = "gated_residual",
    ):
        super().__init__()
        self.fusion = str(fusion or "gated_residual")
        self.gate = ConfidenceGate(behavior_dim, traffic_dim)
        if self.fusion == "concat":
            self.out = nn.Sequential(
                nn.Linear(int(traffic_dim) + int(behavior_dim) + 1, int(fused_dim)),
                nn.ReLU(),
            )
        else:
            self.behavior_to_traffic = nn.Linear(int(behavior_dim), int(traffic_dim))
            self.out = nn.Sequential(nn.Linear(int(traffic_dim), int(fused_dim)), nn.ReLU())
        self.last_diagnostics: Dict[str, float] = {}

    def forward(
        self,
        traffic_hidden: torch.Tensor,
        behavior_hidden: torch.Tensor,
        confidence: torch.Tensor,
    ) -> torch.Tensor:
        if confidence.ndim == traffic_hidden.ndim - 1:
            confidence = confidence.unsqueeze(-1)
        if self.fusion == "concat":
            fused_input = torch.cat([traffic_hidden, behavior_hidden, confidence], dim=-1)
            fused = self.out(fused_input)
            fusion_delta = fused[..., : traffic_hidden.shape[-1]] - traffic_hidden
            gate = confidence
        else:
            gate = self.gate(behavior_hidden, confidence)
            behavior_residual = self.behavior_to_traffic(behavior_hidden)
            fused_base = traffic_hidden + gate * behavior_residual
            fusion_delta = fused_base - traffic_hidden
            fused = self.out(fused_base)

        self.last_diagnostics = {
            "gate_mean": float(gate.detach().mean().cpu().item()),
            "gate_std": float(gate.detach().std(unbiased=False).cpu().item()),
            "confidence_mean": float(confidence.detach().mean().cpu().item()),
            "confidence_min": float(confidence.detach().min().cpu().item()),
            "confidence_max": float(confidence.detach().max().cpu().item()),
            "behavior_embedding_norm": float(behavior_hidden.detach().norm(dim=-1).mean().cpu().item()),
            "traffic_embedding_norm": float(traffic_hidden.detach().norm(dim=-1).mean().cpu().item()),
            "fusion_delta_norm": float(fusion_delta.detach().norm(dim=-1).mean().cpu().item()),
        }
        return fused


class DenseBehaviorGraphAttention(nn.Module):
    """Dense graph attention for small signal networks.

    This intentionally avoids torch_scatter. For single-intersection PPO updates
    it can be bypassed; when a node batch [N, D] is provided, it propagates
    behavior-aware embeddings over the supplied adjacency matrix.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.query = nn.Linear(int(hidden_dim), int(hidden_dim), bias=False)
        self.key = nn.Linear(int(hidden_dim), int(hidden_dim), bias=False)
        self.value = nn.Linear(int(hidden_dim), int(hidden_dim), bias=False)
        self.last_attention_entropy = 0.0
        self.last_attention: Optional[torch.Tensor] = None

    def forward(self, node_hidden: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        if node_hidden.ndim != 2:
            raise ValueError("DenseBehaviorGraphAttention expects node_hidden with shape [N, D].")
        n = node_hidden.shape[0]
        adj = adjacency.to(device=node_hidden.device, dtype=torch.bool)
        if adj.shape != (n, n):
            raise ValueError(f"Adjacency shape {tuple(adj.shape)} does not match node count {n}.")
        adj = adj | torch.eye(n, dtype=torch.bool, device=node_hidden.device)

        q = self.query(node_hidden)
        k = self.key(node_hidden)
        v = self.value(node_hidden)
        scores = torch.matmul(q, k.transpose(0, 1)) / math.sqrt(max(q.shape[-1], 1))
        scores = scores.masked_fill(~adj, -1e9)
        attn = F.softmax(scores, dim=-1)
        entropy = -(attn.clamp_min(EPS) * attn.clamp_min(EPS).log()).sum(dim=-1).mean()
        self.last_attention_entropy = float(entropy.detach().cpu().item())
        self.last_attention = attn.detach().cpu()
        return torch.matmul(attn, v)


class BCGActorCriticBackbone(nn.Module):
    """Backbone shared by BCG-PPO actor and critic heads."""

    def __init__(
        self,
        input_dim: int,
        behavior_dim: int = 4,
        traffic_hidden_dim: int = 128,
        behavior_hidden_dim: int = 32,
        fused_dim: int = 128,
        fusion: str = "gated_residual",
        use_graph: bool = False,
        use_confidence: bool = True,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.behavior_dim = int(max(0, behavior_dim))
        self.traffic_dim = self.input_dim - self.behavior_dim
        if self.traffic_dim <= 0:
            raise ValueError(
                f"input_dim={input_dim} must be larger than behavior_dim={behavior_dim}."
            )
        self.use_graph = bool(use_graph)
        self.use_confidence = bool(use_confidence)
        self.traffic_encoder = TrafficEncoder(self.traffic_dim, traffic_hidden_dim, traffic_hidden_dim)
        self.behavior_encoder = BehaviorEncoder(self.behavior_dim, behavior_hidden_dim, behavior_hidden_dim)
        self.fusion = BehaviorConfidenceFusion(
            traffic_dim=traffic_hidden_dim,
            behavior_dim=behavior_hidden_dim,
            fused_dim=fused_dim,
            fusion=fusion,
        )
        self.graph_attention = DenseBehaviorGraphAttention(fused_dim)
        self.last_diagnostics: Dict[str, float] = {}

    def forward(
        self,
        x: torch.Tensor,
        adjacency: Optional[torch.Tensor] = None,
        trip_count: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        traffic_obs, behavior_obs = split_behavior_tail(x, self.behavior_dim)
        traffic_hidden = self.traffic_encoder(traffic_obs)
        behavior_hidden = self.behavior_encoder(behavior_obs)
        if self.use_confidence:
            confidence = compute_behavior_confidence(behavior_obs, trip_count=trip_count)
        elif self.behavior_dim > 0:
            confidence = behavior_obs.new_ones((*behavior_obs.shape[:-1], 1))
        else:
            confidence = behavior_obs.new_zeros((*behavior_obs.shape[:-1], 1))
        fused = self.fusion(traffic_hidden, behavior_hidden, confidence)

        attention_entropy = 0.0
        if self.use_graph and adjacency is not None:
            if fused.ndim == 2 and fused.shape[0] == adjacency.shape[0]:
                graph_fused = self.graph_attention(fused, adjacency)
                fused = fused + graph_fused
                attention_entropy = self.graph_attention.last_attention_entropy
            elif fused.ndim == 3 and fused.shape[1] == adjacency.shape[0]:
                graph_outputs = []
                entropies = []
                attentions = []
                for batch_idx in range(fused.shape[0]):
                    graph_out = self.graph_attention(fused[batch_idx], adjacency)
                    graph_outputs.append(graph_out)
                    entropies.append(self.graph_attention.last_attention_entropy)
                    if self.graph_attention.last_attention is not None:
                        attentions.append(self.graph_attention.last_attention)
                fused = fused + torch.stack(graph_outputs, dim=0)
                attention_entropy = float(sum(entropies) / max(len(entropies), 1))
                if attentions:
                    self.graph_attention.last_attention = torch.stack(attentions, dim=0)

        self.last_diagnostics = dict(self.fusion.last_diagnostics)
        self.last_diagnostics["attention_entropy"] = float(attention_entropy)
        return fused
