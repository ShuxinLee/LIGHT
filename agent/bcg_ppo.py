"""Behavior-Confidence-Gated PPO for signal-control-only experiments.

BCG-PPO keeps the PPO objective, reward, action space, and route behavior
unchanged. It only replaces the actor/critic feature backbone with a
behavior-confidence-gated representation.
"""

from __future__ import annotations

import os
import csv
import warnings
import math
import numpy as np
from typing import Dict, Optional
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
from torch.distributions import Categorical

from common.registry import Registry
from .ppo import PPOAgent, _get_param
from .behavior_modules import BCGActorCriticBackbone
from .bcg_multi_intersection_adapter import BCGMultiIntersectionForwardAdapter
from utils.behavior.observation import get_behavior_or_default_with_config


class BCGPPOActor(nn.Module):
    """Discrete policy head over a BCG backbone."""

    def __init__(
        self,
        input_dim: int,
        act_dim: int,
        behavior_dim: int = 4,
        traffic_hidden_dim: int = 128,
        behavior_hidden_dim: int = 32,
        fused_dim: int = 128,
        fusion: str = "gated_residual",
        use_graph: bool = False,
        use_confidence: bool = True,
    ):
        super().__init__()
        self.backbone = BCGActorCriticBackbone(
            input_dim=input_dim,
            behavior_dim=behavior_dim,
            traffic_hidden_dim=traffic_hidden_dim,
            behavior_hidden_dim=behavior_hidden_dim,
            fused_dim=fused_dim,
            fusion=fusion,
            use_graph=use_graph,
            use_confidence=use_confidence,
        )
        self.out = nn.Linear(int(fused_dim), int(act_dim))
        self.last_diagnostics: Dict[str, float] = {}

    def _forward(self, x: torch.Tensor, adjacency: Optional[torch.Tensor] = None) -> torch.Tensor:
        hidden = self.backbone(x, adjacency=adjacency)
        self.last_diagnostics = dict(self.backbone.last_diagnostics)
        return self.out(hidden)

    def forward(self, x: torch.Tensor, train: bool = True, adjacency: Optional[torch.Tensor] = None) -> torch.Tensor:
        if train:
            return self._forward(x, adjacency=adjacency)
        with torch.no_grad():
            return self._forward(x, adjacency=adjacency)


class BCGPPOCritic(nn.Module):
    """Value head over a BCG backbone."""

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
        self.backbone = BCGActorCriticBackbone(
            input_dim=input_dim,
            behavior_dim=behavior_dim,
            traffic_hidden_dim=traffic_hidden_dim,
            behavior_hidden_dim=behavior_hidden_dim,
            fused_dim=fused_dim,
            fusion=fusion,
            use_graph=use_graph,
            use_confidence=use_confidence,
        )
        self.out = nn.Linear(int(fused_dim), 1)
        self.last_diagnostics: Dict[str, float] = {}

    def _forward(self, x: torch.Tensor, adjacency: Optional[torch.Tensor] = None) -> torch.Tensor:
        hidden = self.backbone(x, adjacency=adjacency)
        self.last_diagnostics = dict(self.backbone.last_diagnostics)
        return self.out(hidden)

    def forward(self, x: torch.Tensor, train: bool = True, adjacency: Optional[torch.Tensor] = None) -> torch.Tensor:
        if train:
            return self._forward(x, adjacency=adjacency)
        with torch.no_grad():
            return self._forward(x, adjacency=adjacency)


# 7G sensitivity config aliases. These only route experiment-specific YAML names
# to the existing BG-PPO implementation; objective/action/reward logic is unchanged.
@Registry.register_model("exp_7g_behavior_smoke_spatially_heterogeneous_bg_ppo")
@Registry.register_model("exp_7g_behavior_smoke_aggressive_dominant_bg_ppo")
@Registry.register_model("exp_7g_behavior_smoke_balanced_high_entropy_bg_ppo")
@Registry.register_model("exp_7g_behavior_smoke_calm_dominant_bg_ppo")
@Registry.register_model("exp_7g_behavior_200ep_spatially_heterogeneous_bg_ppo")
@Registry.register_model("exp_7g_behavior_200ep_aggressive_dominant_bg_ppo")
@Registry.register_model("exp_7g_behavior_200ep_balanced_high_entropy_bg_ppo")
@Registry.register_model("exp_7g_behavior_200ep_calm_dominant_bg_ppo")
@Registry.register_model("exp_7g_demand_200ep_demand_14_bg_ppo")
@Registry.register_model("exp_7g_demand_200ep_demand_12_bg_ppo")
@Registry.register_model("exp_7g_demand_200ep_demand_08_bg_ppo")
@Registry.register_model("exp_7g_coverage_coverage_100_bg_ppo_smoke")
@Registry.register_model("exp_7g_coverage_coverage_75_bg_ppo_smoke")
@Registry.register_model("exp_7g_coverage_coverage_50_bg_ppo_smoke")
@Registry.register_model("exp_7g_coverage_coverage_25_bg_ppo_smoke")
@Registry.register_model("exp_7g_coverage_coverage_100_bg_ppo")
@Registry.register_model("exp_7g_coverage_coverage_75_bg_ppo")
@Registry.register_model("exp_7g_coverage_coverage_50_bg_ppo")
@Registry.register_model("exp_7g_coverage_coverage_25_bg_ppo")
@Registry.register_model("exp_7g_demand_demand_14_bg_ppo_smoke")
@Registry.register_model("exp_7g_demand_demand_12_bg_ppo_smoke")
@Registry.register_model("exp_7g_demand_demand_10_bg_ppo_smoke")
@Registry.register_model("exp_7g_demand_demand_08_bg_ppo_smoke")
@Registry.register_model("exp_7g_demand_demand_14_bg_ppo")
@Registry.register_model("exp_7g_demand_demand_12_bg_ppo")
@Registry.register_model("exp_7g_demand_demand_10_bg_ppo")
@Registry.register_model("exp_7g_demand_demand_08_bg_ppo")
@Registry.register_model("behavior_confidence_gated_ppo")
@Registry.register_model("behavior_graph_gated_ppo")
@Registry.register_model("bcg_ippo")
@Registry.register_model("bcg_ppo")
@Registry.register_model("smoke_bg_06_ppo_gate_space_shuffle_bs_200ep")
@Registry.register_model("smoke_bg_05_ppo_gate_time_shift_bs_200ep")
@Registry.register_model("smoke_bg_04_ppo_gate_random_bs_200ep")
@Registry.register_model("smoke_bg_03_ppo_gate_200ep")
@Registry.register_model("exp_bg_06_ppo_gate_space_shuffle_bs_200ep")
@Registry.register_model("exp_bg_05_ppo_gate_time_shift_bs_200ep")
@Registry.register_model("exp_bg_04_ppo_gate_random_bs_200ep")
@Registry.register_model("exp_bg_03_ppo_gate_200ep")
@Registry.register_model("smoke_bcg_ppo_full")
@Registry.register_model("smoke_bcg_ppo_gate")
@Registry.register_model("smoke_bcg_ppo_gate_confidence")
@Registry.register_model("smoke_bcg_09_space_shuffle_behavior")
@Registry.register_model("smoke_bcg_08_time_shift_behavior")
@Registry.register_model("smoke_bcg_07_random_behavior")
@Registry.register_model("smoke_bcg_09_bcg_ppo_space_shuffle_behavior")
@Registry.register_model("smoke_bcg_08_bcg_ppo_time_shift_behavior")
@Registry.register_model("smoke_bcg_07_bcg_ppo_random_behavior")
@Registry.register_model("smoke_bcg_06_bcg_ppo_full")
@Registry.register_model("smoke_bcg_05_ppo_graph_no_confidence")
@Registry.register_model("smoke_bcg_04_ppo_gate_confidence")
@Registry.register_model("smoke_bcg_03_ppo_gate")
@Registry.register_model("exp_bcg_03_ppo_gate")
@Registry.register_model("exp_bcg_04_ppo_gate_confidence")
@Registry.register_model("exp_bcg_05_ppo_graph_no_confidence")
@Registry.register_model("exp_bcg_06_bcg_ppo_full")
@Registry.register_model("exp_bcg_07_random_behavior")
@Registry.register_model("exp_bcg_08_time_shift_behavior")
@Registry.register_model("exp_bcg_09_space_shuffle_behavior")
@Registry.register_model("exp_bcg_07_bcg_ppo_random_behavior")
@Registry.register_model("exp_bcg_08_bcg_ppo_time_shift_behavior")
@Registry.register_model("exp_bcg_09_bcg_ppo_space_shuffle_behavior")
class BCGPPOAgent(PPOAgent):
    """PPO agent with a behavior-confidence-gated actor/critic backbone."""

    def __init__(self, world, rank):
        super().__init__(world, rank)

        model_param = _get_param(Registry.mapping["model_mapping"], primary="setting", fallback="model_setting")
        self.bcg_behavior_dim = self._resolve_behavior_dim(model_param)
        self.bcg_use_graph = bool(model_param.get("use_behavior_graph", False))
        self.bcg_use_confidence = bool(model_param.get("use_behavior_confidence", True))
        self.bcg_fusion = str(model_param.get("behavior_fusion", "gated_residual"))
        self.bcg_diagnostics_enabled = bool(model_param.get("log_behavior_gate", True))
        self.bcg_diagnostic_interval = int(model_param.get("diagnostic_log_interval_steps", 60))
        self.bcg_graph_file = str(model_param.get("behavior_graph_file", ""))
        self.bcg_diagnostic_dir = str(
            model_param.get(
                "diagnostic_dir",
                "outputs/behavior_signal_bcg_ppo_50ep/changsha/diagnostics",
            )
        )
        self.last_bcg_diagnostics: Dict[str, float] = {}

        requested_gpu = bool(model_param.get("use_gpu", model_param.get("device", "") == "cuda"))
        self.device = torch.device("cuda" if requested_gpu and torch.cuda.is_available() else "cpu")

        hidden = int(model_param.get("hidden_dim", model_param.get("hidden1", 128)))
        behavior_hidden = int(model_param.get("behavior_hidden_dim", 32))
        fused_dim = int(model_param.get("fused_dim", hidden))

        self.actor = BCGPPOActor(
            input_dim=self.ob_length,
            act_dim=self.action_space.n,
            behavior_dim=self.bcg_behavior_dim,
            traffic_hidden_dim=hidden,
            behavior_hidden_dim=behavior_hidden,
            fused_dim=fused_dim,
            fusion=self.bcg_fusion,
            use_graph=self.bcg_use_graph,
            use_confidence=self.bcg_use_confidence,
        ).to(self.device)
        self.critic = BCGPPOCritic(
            input_dim=self.ob_length,
            behavior_dim=self.bcg_behavior_dim,
            traffic_hidden_dim=hidden,
            behavior_hidden_dim=behavior_hidden,
            fused_dim=fused_dim,
            fusion=self.bcg_fusion,
            use_graph=self.bcg_use_graph,
            use_confidence=self.bcg_use_confidence,
        ).to(self.device)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.learning_rate, eps=1e-7)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.learning_rate, eps=1e-7)
        self.graph_adapter = BCGMultiIntersectionForwardAdapter(self, self.bcg_graph_file)

        print(
            "[BCGPPODevice] device={}, cuda_available={}, behavior_dim={}, "
            "fusion={}, graph={}, confidence={}, only_signal_control={}, disable_route_guidance={}".format(
                self.device,
                torch.cuda.is_available(),
                self.bcg_behavior_dim,
                self.bcg_fusion,
                self.bcg_use_graph,
                self.bcg_use_confidence,
                getattr(self.world, "only_signal_control", None),
                getattr(self.world, "disable_route_guidance", None),
            )
        )

    def link_agents(self, agents):
        self.graph_adapter.link_agents(agents)

    def _resolve_behavior_dim(self, model_param: Dict) -> int:
        configured = int(model_param.get("behavior_dim", 4))
        behavior_enabled = False
        checker = getattr(self.world, "is_behavior_state_enabled", None)
        if callable(checker):
            behavior_enabled = bool(checker())
        if not behavior_enabled:
            warnings.warn(
                "BCG-PPO is selected but behavior_state.enabled=false; "
                "the model will run without behavior-aware inputs.",
                RuntimeWarning,
            )
            return 0
        if self.ob_length < configured:
            raise ValueError(
                f"BCG-PPO observation dimension {self.ob_length} is smaller than behavior_dim={configured}."
            )
        return configured

    def _graph_enabled_for_forward(self) -> bool:
        return bool(self.bcg_use_graph and self.graph_adapter is not None)

    def _graph_logits(self, ob, phase, train=False):
        features = self.graph_adapter.tensor_feature_matrix(current_agent=self, ob=ob, phase=phase)
        logits = self.actor(features, train=train, adjacency=self.graph_adapter.adjacency)
        return logits, self.graph_adapter.node_index(self)

    def get_action(self, ob, phase, test=False):
        if not self._graph_enabled_for_forward():
            action = super().get_action(ob, phase, test=test)
            self._write_diagnostics(ob, phase, action, None)
            return action

        logits, node_idx = self._graph_logits(ob, phase, train=False)
        node_logits = logits[node_idx:node_idx + 1]
        if test:
            a = torch.argmax(node_logits, dim=1)
        else:
            dist = Categorical(logits=node_logits)
            a = dist.sample()

        a_np = a.detach().cpu().numpy()
        probs = F.softmax(node_logits, dim=1).detach().cpu().numpy()
        self.last_action = self.action
        self.action = a_np
        self._write_diagnostics(ob, phase, a_np, probs)
        return a_np

    def get_action_prob(self, ob, phase):
        if not self._graph_enabled_for_forward():
            return super().get_action_prob(ob, phase)
        logits, node_idx = self._graph_logits(ob, phase, train=False)
        prob = F.softmax(logits[node_idx:node_idx + 1], dim=1)
        return prob.detach().cpu()

    def remember(self, last_obs, last_phase, actions, actions_prob, rewards, obs, cur_phase, done, key):
        if not self._graph_enabled_for_forward():
            return super().remember(last_obs, last_phase, actions, actions_prob, rewards, obs, cur_phase, done, key)

        s = self.graph_adapter.feature_matrix(current_agent=self, ob=last_obs, phase=last_phase)
        sp = self.graph_adapter.feature_matrix(current_agent=self, ob=obs, phase=cur_phase)

        a = int(np.reshape(actions, (-1,))[0]) if isinstance(actions, np.ndarray) else int(actions)
        r = float(np.reshape(rewards, (-1,))[0]) if isinstance(rewards, np.ndarray) else float(rewards)
        r *= self.reward_scale
        d = bool(done)
        p = actions_prob.detach().cpu().numpy() if torch.is_tensor(actions_prob) else np.asarray(actions_prob)
        p = np.reshape(p, (1, -1))
        old_logp = float(np.log(max(float(p[0, a]), 1e-8)))

        self.buffer.add(s=s, a=a, old_logp=old_logp, r=r, d=d, sp=sp)
        if not hasattr(self.buffer, "node_idx"):
            self.buffer.node_idx = []
        self.buffer.node_idx.append(self.graph_adapter.node_index(self))

    def train(self):
        if not self._graph_enabled_for_forward():
            loss = super().train()
            if self.bcg_diagnostics_enabled:
                self.last_bcg_diagnostics = self.get_behavior_gate_diagnostics()
            return loss

        if not self.buffer.ready():
            return 0.0
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)

        s = torch.as_tensor(np.asarray(self.buffer.s), dtype=torch.float32, device=self.device)
        sp = torch.as_tensor(np.asarray(self.buffer.sp), dtype=torch.float32, device=self.device)
        a = torch.as_tensor(np.asarray(self.buffer.a), dtype=torch.int64, device=self.device)
        old_logp = torch.as_tensor(np.asarray(self.buffer.old_logp), dtype=torch.float32, device=self.device)
        r = torch.as_tensor(np.asarray(self.buffer.r), dtype=torch.float32, device=self.device)
        d = torch.as_tensor(np.asarray(self.buffer.d), dtype=torch.float32, device=self.device)
        node_idx = torch.as_tensor(np.asarray(getattr(self.buffer, "node_idx", [self.rank] * len(self.buffer.a))),
                                   dtype=torch.int64, device=self.device)

        with torch.no_grad():
            v_all = self.critic(s, train=False, adjacency=self.graph_adapter.adjacency).squeeze(-1)
            vp_all = self.critic(sp, train=False, adjacency=self.graph_adapter.adjacency).squeeze(-1)
            row = torch.arange(v_all.shape[0], device=self.device)
            v = v_all[row, node_idx]
            vp = vp_all[row, node_idx]

        adv, ret = self._compute_gae(r, d, v, vp)
        adv = adv.detach()
        ret = ret.detach()
        t_steps = s.shape[0]
        mb = max(1, min(self.batch_size, t_steps))
        total_loss = 0.0

        for _ in range(self.ppo_epochs):
            idx = torch.randperm(t_steps, device=self.device)
            for st in range(0, t_steps, mb):
                j = idx[st:st + mb]
                s_b = s[j]
                a_b = a[j]
                adv_b = adv[j]
                ret_b = ret[j]
                old_logp_b = old_logp[j]
                node_b = node_idx[j]
                row_b = torch.arange(s_b.shape[0], device=self.device)

                logits_all = self.actor(s_b, train=True, adjacency=self.graph_adapter.adjacency)
                logits = logits_all[row_b, node_b]
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(a_b)
                entropy = dist.entropy().mean()
                ratio = torch.exp(new_logp - old_logp_b)
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * adv_b
                policy_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

                values_all = self.critic(s_b, train=True, adjacency=self.graph_adapter.adjacency).squeeze(-1)
                v_pred = values_all[row_b, node_b]
                value_loss = F.mse_loss(v_pred, ret_b.detach())
                loss = policy_loss + self.value_coef * value_loss

                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.grad_clip and self.grad_clip > 0:
                    clip_grad_norm_(self.actor.parameters(), self.grad_clip)
                    clip_grad_norm_(self.critic.parameters(), self.grad_clip)
                self.actor_opt.step()
                self.critic_opt.step()
                total_loss += float(loss.detach().cpu().item())

        self.buffer.clear()
        self.buffer.node_idx = []
        if self.bcg_diagnostics_enabled:
            self.last_bcg_diagnostics = self.get_behavior_gate_diagnostics()
        return total_loss / max(1, self.ppo_epochs)


    def get_behavior_gate_diagnostics(self) -> Dict[str, float]:
        diagnostics = {}
        for prefix, module in (("actor", self.actor), ("critic", self.critic)):
            module_diag = getattr(module, "last_diagnostics", {}) or {}
            for key, value in module_diag.items():
                diagnostics[f"{prefix}_{key}"] = float(value)
        return diagnostics

    def _diagnostic_dir(self) -> Path:
        return Path(self.bcg_diagnostic_dir)

    def _append_csv(self, filename: str, fieldnames, row: Dict) -> None:
        path = self._diagnostic_dir() / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    def _current_time(self) -> float:
        getter = getattr(self.world, "get_current_time", None)
        if callable(getter):
            try:
                return float(getter())
            except Exception:
                return 0.0
        return 0.0

    def _write_diagnostics(self, ob, phase, action, probs) -> None:
        if not self.bcg_diagnostics_enabled:
            return
        sim_t = self._current_time()
        if self.bcg_diagnostic_interval > 0 and int(sim_t) % self.bcg_diagnostic_interval != 0:
            return
        inter_id = self.world.intersection_ids[self.rank]
        behavior = {}
        provider = getattr(self.world, "behavior_provider", None)
        if provider is not None:
            try:
                config_getter = getattr(self.world, "get_behavior_observation_config", None)
                config = config_getter() if callable(config_getter) else {
                    "behavior_perturbation": getattr(self.world, "behavior_perturbation_config", {})
                }
                behavior = get_behavior_or_default_with_config(provider, inter_id, sim_t, config)
            except Exception:
                behavior = {}
        diag = self.get_behavior_gate_diagnostics()
        action_value = int(np.reshape(action, (-1,))[0]) if action is not None else ""
        probs_arr = np.asarray(probs).reshape(-1) if probs is not None else None
        action_entropy = ""
        action_prob_max = ""
        if probs_arr is not None and probs_arr.size > 0:
            action_prob_max = float(np.max(probs_arr))
            action_entropy = float(-np.sum(probs_arr * np.log(probs_arr + 1e-12)))

        common = {
            "episode": "",
            "step": int(sim_t),
            "seed": getattr(self.world, "seed", ""),
            "algorithm": "bcg_ppo",
            "intersection_id": inter_id,
        }
        self._append_csv(
            "gate_diagnostics.csv",
            ["episode", "step", "seed", "algorithm", "intersection_id", "gate_mean", "gate_std",
             "confidence", "is_default", "trip_count", "behavior_entropy", "p_calm", "p_neutral", "p_aggressive"],
            {
                **common,
                "gate_mean": diag.get("actor_gate_mean", ""),
                "gate_std": diag.get("actor_gate_std", ""),
                "confidence": diag.get("actor_confidence_mean", ""),
                "is_default": behavior.get("is_default", ""),
                "trip_count": behavior.get("trip_count", behavior.get("total_trip_count", "")),
                "behavior_entropy": behavior.get("behavior_entropy", ""),
                "p_calm": behavior.get("calm_share", ""),
                "p_neutral": behavior.get("neutral_share", ""),
                "p_aggressive": behavior.get("aggressive_share", ""),
            },
        )
        self._append_csv(
            "action_diagnostics.csv",
            ["episode", "step", "seed", "algorithm", "intersection_id", "selected_phase", "phase_switch",
             "phase_duration", "action_probability_max", "action_entropy"],
            {
                **common,
                "selected_phase": action_value,
                "phase_switch": int(action_value != int(np.reshape(self.last_action, (-1,))[0])) if action_value != "" else "",
                "phase_duration": getattr(self.inter, "current_phase_time", ""),
                "action_probability_max": action_prob_max,
                "action_entropy": action_entropy,
            },
        )
        self._append_csv(
            "intersection_metric_diagnostics.csv",
            ["episode", "step", "seed", "algorithm", "intersection_id", "queue", "delay",
             "pressure_if_available", "throughput_if_available"],
            {**common, "queue": "", "delay": "", "pressure_if_available": "", "throughput_if_available": ""},
        )
        mode = getattr(self.world, "behavior_perturbation_config", {}).get("mode", "none")
        self._append_csv(
            "perturbation_diagnostics.csv",
            ["episode", "step", "seed", "algorithm", "perturbation_mode", "intersection_id", "original_time_bin",
             "used_time_bin", "original_grid", "used_grid", "original_intersection", "used_intersection", "is_perturbed"],
            {
                **common,
                "perturbation_mode": mode,
                "original_time_bin": behavior.get("original_time_bin", behavior.get("time_bin", "")),
                "used_time_bin": behavior.get("used_time_bin", behavior.get("time_bin", "")),
                "original_grid": behavior.get("original_grid", behavior.get("mapped_grid_id", "")),
                "used_grid": behavior.get("used_grid", behavior.get("mapped_grid_id", "")),
                "original_intersection": behavior.get("original_intersection", inter_id),
                "used_intersection": behavior.get("used_intersection", inter_id),
                "is_perturbed": behavior.get("is_perturbed", False),
            },
        )
        attn = getattr(self.actor.backbone.graph_attention, "last_attention", None)
        if attn is not None:
            if attn.ndim == 3:
                attn = attn[-1]
            ids = getattr(self.world, "intersection_ids", [])
            for target_idx in range(min(attn.shape[-1], len(ids))):
                self._append_csv(
                    "graph_attention_diagnostics.csv",
                    ["episode", "step", "seed", "algorithm", "source_intersection", "target_intersection",
                     "attention_weight", "is_neighbor", "behavior_distance", "confidence_product"],
                    {
                        "episode": "",
                        "step": int(sim_t),
                        "seed": getattr(self.world, "seed", ""),
                        "algorithm": "bcg_ppo",
                        "source_intersection": inter_id,
                        "target_intersection": ids[target_idx],
                        "attention_weight": float(attn[self.rank, target_idx]),
                        "is_neighbor": int(float(self.graph_adapter.adjacency[self.rank, target_idx].detach().cpu()) > 0),
                        "behavior_distance": "",
                        "confidence_product": "",
                    },
                )

    def save_model(self, e):
        root = Registry.mapping["logger_mapping"]["path"].path
        path = os.path.join(root, "model")
        os.makedirs(path, exist_ok=True)
        model_name = os.path.join(path, f"{e}_{self.rank}.pt")
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "epsilon": self.epsilon,
                "phase": self.phase,
                "one_hot": self.one_hot,
                "behavior_dim": self.bcg_behavior_dim,
            },
            model_name,
        )

    def load_model(self, e):
        root = Registry.mapping["logger_mapping"]["path"].path
        model_name = os.path.join(root, "model", f"{e}_{self.rank}.pt")
        ckpt = torch.load(model_name, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if "epsilon" in ckpt:
            self.epsilon = float(ckpt["epsilon"])
