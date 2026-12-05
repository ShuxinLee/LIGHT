"""Reliability-aware PPO candidates for DBH-DRL algorithm redesign.

The candidates in this module preserve PPO's clipped objective, the signal-phase
action space, the existing traffic-control reward, and fixed routes.  They only
change observation construction and actor/critic representation.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim

from common.registry import Registry
from generator import LaneVehicleGenerator
from utils.behavior.observation import get_behavior_or_default_with_config

from . import utils
from .ppo import PPOActor, PPOAgent, PPOCritic, _get_param


BEHAVIOR_DIM = 6


def reliability_aware_behavior_context(
    behavior: Mapping[str, object],
    max_trip_count: float = 20.0,
) -> np.ndarray:
    """Build [shares, entropy_norm, reliability, observed] without conflating fallback.

    High entropy is not treated as low confidence.  Reliability is determined by
    whether the record is observed and by its sample count.  This keeps a genuine
    balanced observation distinct from the uniform missing-data fallback.
    """

    calm = float(behavior.get("calm_share", 1.0 / 3.0))
    neutral = float(behavior.get("neutral_share", 1.0 / 3.0))
    aggressive = float(behavior.get("aggressive_share", 1.0 / 3.0))
    shares = np.asarray([calm, neutral, aggressive], dtype=np.float32)
    shares = np.clip(shares, 0.0, None)
    share_sum = float(shares.sum())
    shares = shares / share_sum if share_sum > 0.0 else np.full(3, 1.0 / 3.0, dtype=np.float32)

    entropy = float(behavior.get("behavior_entropy", math.log(3.0)))
    entropy_norm = float(np.clip(entropy / math.log(3.0), 0.0, 1.0))
    is_default = bool(behavior.get("is_default", not bool(behavior.get("valid", False))))
    observed = 0.0 if is_default else 1.0
    count = max(0.0, float(behavior.get("trip_count", behavior.get("total_trip_count", 0.0))))
    count_reliability = math.log1p(count) / math.log1p(max(float(max_trip_count), 1.0))
    reliability = observed * float(np.clip(count_reliability, 0.0, 1.0))
    return np.asarray(
        [shares[0], shares[1], shares[2], entropy_norm, reliability, observed],
        dtype=np.float32,
    )


def compose_advanced_traffic_state(
    lane_counts: np.ndarray,
    lane_waiting_counts: np.ndarray,
    phase_duration: float,
    count_scale: float = 20.0,
    waiting_scale: float = 20.0,
    phase_duration_scale: float = 60.0,
) -> np.ndarray:
    """Construct a bounded demand/queue state while keeping raw traffic semantics."""

    counts = np.asarray(lane_counts, dtype=np.float32).reshape(-1)
    waiting = np.asarray(lane_waiting_counts, dtype=np.float32).reshape(-1)
    if counts.shape != waiting.shape:
        raise ValueError(
            f"lane count shape {counts.shape} does not match waiting-count shape {waiting.shape}"
        )
    count_scale = max(float(count_scale), 1.0)
    waiting_scale = max(float(waiting_scale), 1.0)
    phase_duration_scale = max(float(phase_duration_scale), 1.0)
    count_feature = np.clip(counts / count_scale, 0.0, 5.0)
    waiting_feature = np.clip(waiting / waiting_scale, 0.0, 5.0)
    queue_ratio = np.clip(waiting / np.maximum(counts, 1.0), 0.0, 1.0)
    duration_feature = np.asarray(
        [np.clip(float(phase_duration) / phase_duration_scale, 0.0, 3.0)],
        dtype=np.float32,
    )
    return np.concatenate([count_feature, waiting_feature, queue_ratio, duration_feature]).astype(
        np.float32
    )


class AdvancedTrafficObservation:
    """Generate advanced local traffic state and optional behavior context."""

    def __init__(self, world, intersection, include_behavior: bool, model_param: Mapping[str, object]):
        self.world = world
        self.intersection = intersection
        self.include_behavior = bool(include_behavior)
        self.model_param = model_param
        self.count_generator = LaneVehicleGenerator(
            world,
            intersection,
            ["lane_count"],
            in_only=True,
            average=None,
            append_behavior_state=False,
        )
        self.waiting_generator = LaneVehicleGenerator(
            world,
            intersection,
            ["lane_waiting_count"],
            in_only=True,
            average=None,
            append_behavior_state=False,
        )
        if self.count_generator.ob_length != self.waiting_generator.ob_length:
            raise ValueError("lane-count and lane-waiting observation lengths differ")
        self.lane_dim = int(self.count_generator.ob_length)
        self.traffic_dim = self.lane_dim * 3 + 1
        self.behavior_dim = BEHAVIOR_DIM if self.include_behavior else 0
        self.ob_length = self.traffic_dim + self.behavior_dim

    def _behavior_config(self) -> Dict[str, object]:
        getter = getattr(self.world, "get_behavior_observation_config", None)
        if callable(getter):
            return getter()
        return {
            "behavior_data": getattr(self.world, "behavior_data_config", {}),
            "behavior_state": getattr(self.world, "behavior_state_config", {}),
            "behavior_perturbation": getattr(self.world, "behavior_perturbation_config", {}),
        }

    def generate(self) -> np.ndarray:
        counts = self.count_generator.generate()
        waiting = self.waiting_generator.generate()
        phase_duration = float(getattr(self.intersection, "current_phase_time", 0.0) or 0.0)
        traffic = compose_advanced_traffic_state(
            counts,
            waiting,
            phase_duration,
            count_scale=float(self.model_param.get("lane_count_scale", 20.0)),
            waiting_scale=float(self.model_param.get("lane_waiting_scale", 20.0)),
            phase_duration_scale=float(self.model_param.get("phase_duration_scale", 60.0)),
        )
        if not self.include_behavior:
            return traffic
        provider = getattr(self.world, "behavior_provider", None)
        sim_time_getter = getattr(self.world, "get_current_time", None)
        sim_time = sim_time_getter() if callable(sim_time_getter) else 0.0
        behavior = get_behavior_or_default_with_config(
            provider,
            self.intersection.id,
            sim_time,
            self._behavior_config(),
        )
        context = reliability_aware_behavior_context(
            behavior,
            max_trip_count=float(self.model_param.get("behavior_max_trip_count", 20.0)),
        )
        return np.concatenate([traffic, context]).astype(np.float32)


class LaneCountBehaviorObservation:
    """Preserve PPO-LC lane counts and append a separate reliability context."""

    def __init__(self, world, intersection, model_param: Mapping[str, object]):
        self.world = world
        self.intersection = intersection
        self.model_param = model_param
        self.count_generator = LaneVehicleGenerator(
            world,
            intersection,
            ["lane_count"],
            in_only=True,
            average=None,
            append_behavior_state=False,
        )
        self.traffic_dim = int(self.count_generator.ob_length)
        self.behavior_dim = BEHAVIOR_DIM
        self.ob_length = self.traffic_dim + self.behavior_dim

    def _behavior_config(self) -> Dict[str, object]:
        getter = getattr(self.world, "get_behavior_observation_config", None)
        if callable(getter):
            return getter()
        return {
            "behavior_data": getattr(self.world, "behavior_data_config", {}),
            "behavior_state": getattr(self.world, "behavior_state_config", {}),
            "behavior_perturbation": getattr(self.world, "behavior_perturbation_config", {}),
        }

    def generate(self) -> np.ndarray:
        counts = np.asarray(self.count_generator.generate(), dtype=np.float32).reshape(-1)
        provider = getattr(self.world, "behavior_provider", None)
        sim_time_getter = getattr(self.world, "get_current_time", None)
        sim_time = sim_time_getter() if callable(sim_time_getter) else 0.0
        behavior = get_behavior_or_default_with_config(
            provider,
            self.intersection.id,
            sim_time,
            self._behavior_config(),
        )
        context = reliability_aware_behavior_context(
            behavior,
            max_trip_count=float(self.model_param.get("behavior_max_trip_count", 20.0)),
        )
        return np.concatenate([counts, context]).astype(np.float32)


class _BaseEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(int(input_dim)),
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AdvancedPPOActor(nn.Module):
    def __init__(self, input_dim: int, act_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.encoder = _BaseEncoder(input_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, act_dim)

    def forward(self, x: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self.out(self.encoder(x))
        with torch.no_grad():
            return self.out(self.encoder(x))


class AdvancedPPOCritic(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.encoder = _BaseEncoder(input_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self.out(self.encoder(x))
        with torch.no_grad():
            return self.out(self.encoder(x))


def _split_control_behavior(
    x: torch.Tensor, control_dim: int, behavior_dim: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    if x.shape[-1] != control_dim + behavior_dim:
        raise ValueError(
            f"expected feature dimension {control_dim + behavior_dim}, got {x.shape[-1]}"
        )
    return x[..., :control_dim], x[..., control_dim:]


class _FiLMBackbone(nn.Module):
    def __init__(self, control_dim: int, behavior_dim: int, hidden_dim: int, film_scale: float):
        super().__init__()
        self.control_dim = int(control_dim)
        self.behavior_dim = int(behavior_dim)
        self.film_scale = float(film_scale)
        self.control_encoder = _BaseEncoder(control_dim, hidden_dim)
        self.behavior_encoder = nn.Sequential(
            nn.LayerNorm(behavior_dim),
            nn.Linear(behavior_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
        )
        self.film = nn.Linear(32, hidden_dim * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.last_diagnostics: Dict[str, float] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        control, behavior = _split_control_behavior(x, self.control_dim, self.behavior_dim)
        hidden = self.control_encoder(control)
        behavior_hidden = self.behavior_encoder(behavior)
        gamma, beta = self.film(behavior_hidden).chunk(2, dim=-1)
        reliability = behavior[..., 4:5].clamp(0.0, 1.0)
        gamma = self.film_scale * reliability * torch.tanh(gamma)
        beta = self.film_scale * reliability * torch.tanh(beta)
        fused = hidden * (1.0 + gamma) + beta
        self.last_diagnostics = {
            "reliability_mean": float(reliability.detach().mean().cpu()),
            "gamma_abs_mean": float(gamma.detach().abs().mean().cpu()),
            "beta_abs_mean": float(beta.detach().abs().mean().cpu()),
        }
        return fused


class FiLMPPOActor(nn.Module):
    def __init__(self, control_dim: int, behavior_dim: int, act_dim: int, hidden_dim: int, film_scale: float):
        super().__init__()
        self.backbone = _FiLMBackbone(control_dim, behavior_dim, hidden_dim, film_scale)
        self.out = nn.Linear(hidden_dim, act_dim)

    def forward(self, x: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self.out(self.backbone(x))
        with torch.no_grad():
            return self.out(self.backbone(x))


class FiLMPPOCritic(nn.Module):
    def __init__(self, control_dim: int, behavior_dim: int, hidden_dim: int, film_scale: float):
        super().__init__()
        self.backbone = _FiLMBackbone(control_dim, behavior_dim, hidden_dim, film_scale)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self.out(self.backbone(x))


class LaneCountFiLMPPOActor(nn.Module):
    """Original PPO actor control path with zero-initialized behavior FiLM."""

    def __init__(
        self,
        control_dim: int,
        behavior_dim: int,
        act_dim: int,
        hidden1: int = 128,
        hidden2: int = 128,
        film_scale: float = 0.25,
    ):
        super().__init__()
        self.control_dim = int(control_dim)
        self.behavior_dim = int(behavior_dim)
        self.film_scale = float(film_scale)
        # Keep these three layers identical to PPOActor, including their order.
        self.fc1 = nn.Linear(control_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.out = nn.Linear(hidden2, act_dim)
        self.behavior_encoder = nn.Sequential(
            nn.LayerNorm(behavior_dim),
            nn.Linear(behavior_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.film = nn.Linear(32, hidden2 * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.last_diagnostics: Dict[str, float] = {}

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        control, behavior = _split_control_behavior(x, self.control_dim, self.behavior_dim)
        hidden = F.relu(self.fc1(control))
        hidden = F.relu(self.fc2(hidden))
        gamma, beta = self.film(self.behavior_encoder(behavior)).chunk(2, dim=-1)
        reliability = behavior[..., 4:5].clamp(0.0, 1.0)
        gamma = self.film_scale * reliability * torch.tanh(gamma)
        beta = self.film_scale * reliability * torch.tanh(beta)
        self.last_diagnostics = {
            "reliability_mean": float(reliability.detach().mean().cpu()),
            "gamma_abs_mean": float(gamma.detach().abs().mean().cpu()),
            "beta_abs_mean": float(beta.detach().abs().mean().cpu()),
        }
        return self.out(hidden * (1.0 + gamma) + beta)

    def forward(self, x: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self._forward(x)
        with torch.no_grad():
            return self._forward(x)


class LaneCountFiLMPPOCritic(nn.Module):
    """Original PPO critic control path with zero-initialized behavior FiLM."""

    def __init__(
        self,
        control_dim: int,
        behavior_dim: int,
        hidden1: int = 128,
        hidden2: int = 128,
        film_scale: float = 0.25,
    ):
        super().__init__()
        self.control_dim = int(control_dim)
        self.behavior_dim = int(behavior_dim)
        self.film_scale = float(film_scale)
        self.fc1 = nn.Linear(control_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.out = nn.Linear(hidden2, 1)
        self.behavior_encoder = nn.Sequential(
            nn.LayerNorm(behavior_dim),
            nn.Linear(behavior_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.film = nn.Linear(32, hidden2 * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        control, behavior = _split_control_behavior(x, self.control_dim, self.behavior_dim)
        hidden = F.relu(self.fc1(control))
        hidden = F.relu(self.fc2(hidden))
        gamma, beta = self.film(self.behavior_encoder(behavior)).chunk(2, dim=-1)
        reliability = behavior[..., 4:5].clamp(0.0, 1.0)
        gamma = self.film_scale * reliability * torch.tanh(gamma)
        beta = self.film_scale * reliability * torch.tanh(beta)
        return self.out(hidden * (1.0 + gamma) + beta)

    def forward(self, x: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self._forward(x)
        with torch.no_grad():
            return self._forward(x)
        with torch.no_grad():
            return self.out(self.backbone(x))


class _ResidualExpertHead(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int, expert_scale: float):
        super().__init__()
        self.base = nn.Linear(hidden_dim, output_dim)
        self.experts = nn.ModuleList([nn.Linear(hidden_dim, output_dim) for _ in range(3)])
        self.expert_scale = float(expert_scale)
        for expert in self.experts:
            nn.init.zeros_(expert.weight)
            nn.init.zeros_(expert.bias)
        self.last_diagnostics: Dict[str, float] = {}

    def forward(self, hidden: torch.Tensor, behavior: torch.Tensor) -> torch.Tensor:
        base = self.base(hidden)
        shares = behavior[..., :3]
        centered = shares - (1.0 / 3.0)
        reliability = behavior[..., 4:5].clamp(0.0, 1.0)
        expert_outputs = torch.stack([expert(hidden) for expert in self.experts], dim=-2)
        residual = (centered.unsqueeze(-1) * expert_outputs).sum(dim=-2)
        residual = self.expert_scale * reliability * residual
        self.last_diagnostics = {
            "reliability_mean": float(reliability.detach().mean().cpu()),
            "residual_abs_mean": float(residual.detach().abs().mean().cpu()),
        }
        return base + residual


class ExpertsPPOActor(nn.Module):
    def __init__(self, control_dim: int, behavior_dim: int, act_dim: int, hidden_dim: int, expert_scale: float):
        super().__init__()
        self.control_dim = int(control_dim)
        self.behavior_dim = int(behavior_dim)
        self.encoder = _BaseEncoder(control_dim, hidden_dim)
        self.head = _ResidualExpertHead(hidden_dim, act_dim, expert_scale)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        control, behavior = _split_control_behavior(x, self.control_dim, self.behavior_dim)
        return self.head(self.encoder(control), behavior)

    def forward(self, x: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self._forward(x)
        with torch.no_grad():
            return self._forward(x)


class ExpertsPPOCritic(nn.Module):
    def __init__(self, control_dim: int, behavior_dim: int, hidden_dim: int, expert_scale: float):
        super().__init__()
        self.control_dim = int(control_dim)
        self.behavior_dim = int(behavior_dim)
        self.encoder = _BaseEncoder(control_dim, hidden_dim)
        self.head = _ResidualExpertHead(hidden_dim, 1, expert_scale)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        control, behavior = _split_control_behavior(x, self.control_dim, self.behavior_dim)
        return self.head(self.encoder(control), behavior)

    def forward(self, x: torch.Tensor, train: bool = True) -> torch.Tensor:
        if train:
            return self._forward(x)
        with torch.no_grad():
            return self._forward(x)


class _DBHPPOV2Base(PPOAgent):
    include_behavior = False
    representation = "advanced"

    def __init__(self, world, rank):
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"], primary="setting", fallback="model_setting"
        )
        self._v2_model_param = model_param
        self.phase = True
        self.one_hot = True
        self._rebuild_observation()
        self.phase_dim = self.action_space.n
        self.control_dim = self.ob_generator.traffic_dim + self.phase_dim
        self.behavior_dim = self.ob_generator.behavior_dim
        self.ob_length = self.control_dim + self.behavior_dim
        hidden_dim = int(model_param.get("hidden_dim", 128))

        if self.representation == "film":
            film_scale = float(model_param.get("film_scale", 0.25))
            self.actor = FiLMPPOActor(
                self.control_dim, self.behavior_dim, self.action_space.n, hidden_dim, film_scale
            ).to(self.device)
            self.critic = FiLMPPOCritic(
                self.control_dim, self.behavior_dim, hidden_dim, film_scale
            ).to(self.device)
        elif self.representation == "experts":
            expert_scale = float(model_param.get("expert_scale", 0.5))
            self.actor = ExpertsPPOActor(
                self.control_dim, self.behavior_dim, self.action_space.n, hidden_dim, expert_scale
            ).to(self.device)
            self.critic = ExpertsPPOCritic(
                self.control_dim, self.behavior_dim, hidden_dim, expert_scale
            ).to(self.device)
        else:
            self.actor = AdvancedPPOActor(self.ob_length, self.action_space.n, hidden_dim).to(self.device)
            self.critic = AdvancedPPOCritic(self.ob_length, hidden_dim).to(self.device)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.learning_rate, eps=1e-7)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-7)
        print(
            "[DBHPPOV2] representation={} device={} traffic_dim={} phase_dim={} "
            "behavior_dim={} only_signal_control={} disable_route_guidance={}".format(
                self.representation,
                self.device,
                self.ob_generator.traffic_dim,
                self.phase_dim,
                self.behavior_dim,
                getattr(world, "only_signal_control", None),
                getattr(world, "disable_route_guidance", None),
            )
        )

    def _rebuild_observation(self) -> None:
        inter_id = self.world.intersection_ids[self.rank]
        self.inter = self.world.id2intersection[inter_id]
        self.ob_generator = AdvancedTrafficObservation(
            self.world,
            self.inter,
            include_behavior=self.include_behavior,
            model_param=self._v2_model_param,
        )

    def reset(self):
        super().reset()
        self._rebuild_observation()

    def _build_feature(self, ob, phase):
        ob = np.asarray(ob, dtype=np.float32).reshape(1, -1)
        traffic_dim = self.ob_generator.traffic_dim
        traffic = ob[:, :traffic_dim]
        behavior = ob[:, traffic_dim:]
        phase_array = np.asarray(phase).reshape(1, -1)
        phase_one_hot = utils.idx2onehot(phase_array, self.action_space.n).astype(np.float32)
        return np.concatenate([traffic, phase_one_hot, behavior], axis=1).astype(np.float32)


@Registry.register_model("smoke_redesign_02_ppo_ats_v2")
@Registry.register_model("exp_redesign_02_ppo_ats_v2")
@Registry.register_model("ppo_ats_v2")
class PPOAdvancedStateAgent(_DBHPPOV2Base):
    include_behavior = False
    representation = "advanced"


@Registry.register_model("smoke_redesign_03_dbh_film_ppo_v2")
@Registry.register_model("exp_redesign_03_dbh_film_ppo_v2")
@Registry.register_model("dbh_film_ppo_v2")
class DBHFiLMPPOAgent(_DBHPPOV2Base):
    include_behavior = True
    representation = "film"


@Registry.register_model("smoke_redesign_04_dbh_experts_ppo_v2")
@Registry.register_model("exp_redesign_04_dbh_experts_ppo_v2")
@Registry.register_model("dbh_experts_ppo_v2")
class DBHExpertsPPOAgent(_DBHPPOV2Base):
    include_behavior = True
    representation = "experts"


@Registry.register_model("smoke_redesign_h5_dbh_lc_film")
@Registry.register_model("exp_redesign_h5_dbh_lc_film")
@Registry.register_model("confirm_redesign_h5_dbh_lc_film")
@Registry.register_model("dbh_lc_film_ppo")
class DBHLaneCountFiLMPPOAgent(PPOAgent):
    """H5: reliability-aware FiLM on the frozen PPO lane-count state."""

    def __init__(self, world, rank):
        initial_cpu_rng_state = torch.get_rng_state()
        super().__init__(world, rank)
        model_param = _get_param(
            Registry.mapping["model_mapping"], primary="setting", fallback="model_setting"
        )
        self._h5_model_param = model_param
        self._rebuild_h5_observation()
        phase_dim = self.action_space.n if self.phase and self.one_hot else int(self.phase)
        self.control_dim = self.ob_generator.traffic_dim + phase_dim
        self.behavior_dim = self.ob_generator.behavior_dim
        self.ob_length = self.control_dim + self.behavior_dim
        hidden1 = int(model_param.get("hidden1", model_param.get("hidden_dim", 128)))
        hidden2 = int(model_param.get("hidden2", model_param.get("hidden_dim", 128)))
        film_scale = float(model_param.get("film_scale", 0.25))
        # Recreate the exact PPO-LC control initialization. The temporary networks
        # use the RNG state from before PPOAgent construction, when behavior append
        # had not yet affected the baseline input width.
        torch.set_rng_state(initial_cpu_rng_state)
        baseline_actor = PPOActor(
            self.control_dim, self.action_space.n, hidden1, hidden2
        )
        baseline_critic = PPOCritic(self.control_dim, hidden1, hidden2)
        # Extra behavior modules must not shift the PPO action-sampling RNG stream.
        with torch.random.fork_rng(devices=[]):
            candidate_actor = LaneCountFiLMPPOActor(
                self.control_dim,
                self.behavior_dim,
                self.action_space.n,
                hidden1,
                hidden2,
                film_scale,
            )
            candidate_critic = LaneCountFiLMPPOCritic(
                self.control_dim,
                self.behavior_dim,
                hidden1,
                hidden2,
                film_scale,
            )
        self.actor = candidate_actor.to(self.device)
        self.critic = candidate_critic.to(self.device)
        for name in ("fc1", "fc2", "out"):
            getattr(self.actor, name).load_state_dict(getattr(baseline_actor, name).state_dict())
            getattr(self.critic, name).load_state_dict(getattr(baseline_critic, name).state_dict())
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.learning_rate, eps=1e-7)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-7)
        print(
            "[DBHPPOH5] representation=lane_count_reliability_film device={} "
            "traffic_dim={} phase_dim={} behavior_dim={} only_signal_control={} "
            "disable_route_guidance={}".format(
                self.device,
                self.ob_generator.traffic_dim,
                phase_dim,
                self.behavior_dim,
                getattr(world, "only_signal_control", None),
                getattr(world, "disable_route_guidance", None),
            )
        )

    def _rebuild_h5_observation(self) -> None:
        inter_id = self.world.intersection_ids[self.rank]
        self.inter = self.world.id2intersection[inter_id]
        self.ob_generator = LaneCountBehaviorObservation(
            self.world, self.inter, self._h5_model_param
        )

    def reset(self):
        super().reset()
        self._rebuild_h5_observation()

    def _build_feature(self, ob, phase):
        observation = np.asarray(ob, dtype=np.float32).reshape(1, -1)
        traffic = observation[:, : self.ob_generator.traffic_dim]
        behavior = observation[:, self.ob_generator.traffic_dim :]
        if self.phase:
            phase_array = np.asarray(phase).reshape(1, -1)
            if self.one_hot:
                phase_feature = utils.idx2onehot(phase_array, self.action_space.n).astype(np.float32)
            else:
                phase_feature = phase_array.astype(np.float32)
            control = np.concatenate([traffic, phase_feature], axis=1)
        else:
            control = traffic
        return np.concatenate([control, behavior], axis=1).astype(np.float32)
