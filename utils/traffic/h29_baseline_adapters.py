"""Native baseline adapters; no policy, reward or simulator mutation."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np


def configure_registry(model: dict[str, Any], trainer: dict[str, Any]) -> None:
    from common.registry import Registry
    Registry.mapping["model_mapping"]["setting"] = SimpleNamespace(param=dict(model))
    Registry.mapping["trainer_mapping"]["setting"] = SimpleNamespace(param=dict(trainer))


class NativePPOAdapter:
    def __init__(self, world: Any, model: dict[str, Any], trainer: dict[str, Any]) -> None:
        from agent.ppo import PPOAgent
        configure_registry(model, trainer)
        self.agents = [PPOAgent(world, i) for i in range(len(world.intersections))]
        self.trainer = dict(trainer)
        self.decisions = 0
        self.update_rounds = 0
        self.losses: list[float] = []
        self.previous: tuple[Any, ...] | None = None
        if any(agent.reward_scale != 1 or agent.stay_bonus != 0 for agent in self.agents):
            raise ValueError("native unshaped Scheme A required")

    def reset(self, training: bool) -> None:
        for agent in self.agents:
            agent.reset()
        self.training = training

    def act(self) -> tuple[list[int], dict[str, Any]]:
        obs = [a.get_ob() for a in self.agents]
        phases = [a.get_phase() for a in self.agents]
        warmup = self.training and self.decisions <= self.trainer["learning_start"]
        actions = [int(np.asarray(a.sample() if warmup else
                   a.get_action(o, p, test=not self.training)).reshape(-1)[0])
                   for a, o, p in zip(self.agents, obs, phases)]
        probs = [a.get_action_prob(o, p) for a, o, p in zip(self.agents, obs, phases)]
        self.previous = (obs, phases, actions, probs)
        return actions, {"warmup_random": warmup, "observation": [o.tolist() for o in obs],
                         "phase": [p.tolist() for p in phases],
                         "probabilities": [p.tolist() for p in probs]}

    def observe(self, rewards: Sequence[float]) -> None:
        if not self.training:
            return
        if self.previous is None:
            raise RuntimeError("act must precede observe")
        obs, phases, actions, probs = self.previous
        for i, agent in enumerate(self.agents):
            agent.remember(obs[i], phases[i], actions[i], probs[i], rewards[i],
                           agent.get_ob(), agent.get_phase(), False, str(self.decisions))
        self.decisions += 1
        if (self.decisions > self.trainer["learning_start"] and
                self.decisions % self.trainer["update_model_rate"] == self.trainer["update_model_rate"] - 1):
            for agent in self.agents:
                ready = agent.buffer.ready()
                loss = float(agent.train())
                if ready:
                    self.update_rounds += 1
                    self.losses.append(loss)
        rate = self.trainer["update_target_rate"]
        if self.decisions > self.trainer["learning_start"] and self.decisions % rate == rate - 1:
            for agent in self.agents:
                agent.update_target_network()

    def weight_hash(self) -> str:
        value = hashlib.sha256()
        for index, agent in enumerate(self.agents):
            for kind in ("actor", "critic"):
                for name, tensor in sorted(getattr(agent, kind).state_dict().items()):
                    value.update(f"{index}:{kind}:{name}".encode())
                    value.update(tensor.detach().cpu().numpy().tobytes())
        return value.hexdigest()


class NativeMaxPressureAdapter:
    def __init__(self, world: Any, model: dict[str, Any], trainer: dict[str, Any]) -> None:
        from agent.maxpressure import MaxPressureAgent
        configure_registry(model, trainer)
        self.world = world
        self.agents = [MaxPressureAgent(world, i) for i in range(len(world.intersections))]

    def reset(self, training: bool) -> None:
        if training:
            raise ValueError("stateless comparator has no training episode")
        for agent in self.agents:
            agent.reset()

    def act(self) -> tuple[list[int], dict[str, Any]]:
        actions = [int(a.get_action(a.get_ob(), a.get_phase(), test=True)) for a in self.agents]
        return actions, {"t_min": self.agents[0].t_min,
                         "native_lane_count": self.world.get_info("lane_count"),
                         "phase_age": [a.inter_obj.current_phase_time for a in self.agents],
                         "phase": [a.inter_obj.current_phase for a in self.agents]}


class NeutralNetworkAdapter:
    def __init__(self, world: Any, settings: dict[str, Any]) -> None:
        from utils.traffic.network_predictive_control_recovery1 import (
            LiveNetworkModel, NetworkPlanner, PlannerSettings)
        self.world = world
        self.settings = PlannerSettings(**settings)
        self.live: Any = None
        self.planner: Any = None
        self._live_type = LiveNetworkModel
        self._planner_type = NetworkPlanner

    def reset(self, training: bool) -> None:
        if training:
            raise ValueError("stateless comparator has no training episode")
        self.live = self._live_type(self.world, self.settings)
        self.planner = self._planner_type(self.live.topology, self.settings)

    def act(self) -> tuple[list[int], dict[str, Any]]:
        state = self.live.snapshot(behavior=False)
        if (not np.all(state.headway == self.settings.headway_seconds["neutral"]) or
                not np.all(state.startup == self.settings.startup_seconds["neutral"])):
            raise ValueError("neutral comparator unexpectedly uses style profiles")
        actions, diagnostics = self.planner.plan(state)
        return actions.astype(int).tolist(), {**diagnostics, "sensing": dict(state.diagnostics),
                                              "headway": state.headway.tolist(),
                                              "startup": state.startup.tolist()}
