"""H33 source-only service support and current label-urgency PPO primitives."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical


@dataclass(frozen=True)
class GovernorSettings:
    minimum_green_seconds: float
    service_deadline_seconds: float
    receiver_block_threshold: float

    def __post_init__(self) -> None:
        if not (isfinite(self.minimum_green_seconds) and self.minimum_green_seconds > 0
                and isfinite(self.service_deadline_seconds)
                and self.service_deadline_seconds > self.minimum_green_seconds
                and isfinite(self.receiver_block_threshold)
                and 0 < self.receiver_block_threshold <= 1):
            raise ValueError("invalid frozen governor settings")


def _actions(values: tuple[int, ...]) -> None:
    if (not isinstance(values, tuple) or not values or len(set(values)) != len(values)
            or any(type(a) is not int or a not in range(4) for a in values)):
        raise ValueError("unique nonempty native four-action tuple required")


@dataclass(frozen=True)
class MovementStatus:
    movement: str
    service_actions: tuple[int, ...]
    protected_actions: tuple[int, ...]
    stopped_count: int
    no_discharge_seconds: float
    oldest_stopped_seconds: float
    receiver_occupancy: float

    def __post_init__(self) -> None:
        _actions(self.service_actions)
        if not isinstance(self.protected_actions, tuple):
            raise ValueError("protected actions must be an explicit tuple")
        if (not self.movement or type(self.stopped_count) is not int
                or self.stopped_count < 0):
            raise ValueError("explicit movement and nonnegative integer queue required")
        if self.protected_actions:
            _actions(self.protected_actions)
        if not set(self.protected_actions) <= set(self.service_actions):
            raise ValueError("protected phases must be native service phases")
        if any(not isfinite(x) or x < 0 for x in (
                self.no_discharge_seconds, self.oldest_stopped_seconds,
                self.receiver_occupancy)):
            raise ValueError("current physical clocks/occupancy must be finite nonnegative")


class GovernorInfeasible(RuntimeError):
    """No policy support satisfies the registered current rules; never fail open."""


@dataclass(frozen=True)
class MaskDecision:
    allowed: tuple[bool, bool, bool, bool]
    reason: str
    urgent_movement: str | None = None


class ServiceClock:
    """Elapsed no-service with persistent demand, not historical waiting time."""

    def __init__(self, movement_ids: Sequence[str]) -> None:
        if not movement_ids or any(not x for x in movement_ids):
            raise ValueError("explicit movement identities required")
        if len(set(movement_ids)) != len(movement_ids):
            raise ValueError("duplicate movement identity")
        self.ids = tuple(movement_ids)
        self._since: dict[str, float | None] = {m: None for m in self.ids}
        self._last_time: float | None = None

    def observe(self, now: float, stopped: Mapping[str, int],
                verified_discharges: Mapping[str, int]) -> dict[str, float]:
        if not isfinite(now) or now < 0 or (
                self._last_time is not None and now <= self._last_time):
            raise ValueError("strictly increasing current simulation time required")
        if set(stopped) != set(self.ids) or set(verified_discharges) != set(self.ids):
            raise ValueError("complete current queue and verified-event mapping required")
        if any(type(v) is not int or v < 0
               for values in (stopped, verified_discharges) for v in values.values()):
            raise ValueError("nonnegative integer current counts required")
        result: dict[str, float] = {}
        for m in self.ids:
            if stopped[m] == 0:
                self._since[m] = None
            elif self._since[m] is None or verified_discharges[m] > 0:
                self._since[m] = float(now)
            result[m] = 0.0 if self._since[m] is None else float(now - self._since[m])
        self._last_time = float(now)
        return result


def governor_mask(movements: Sequence[MovementStatus], current_action: int,
                  green_age: float, settings: GovernorSettings, *,
                  yellow_target: int | None = None) -> MaskDecision:
    if type(current_action) is not int or current_action not in range(4):
        raise ValueError("native current action required")
    if not isfinite(green_age) or green_age < 0 or not movements:
        raise ValueError("current green clock and movement mapping required")
    if len({m.movement for m in movements}) != len(movements):
        raise ValueError("duplicate current movement")
    allowed = [True] * 4
    for m in movements:
        if m.stopped_count and m.receiver_occupancy >= settings.receiver_block_threshold:
            for a in m.service_actions:
                allowed[a] = False
    if yellow_target is not None:
        if type(yellow_target) is not int or yellow_target not in range(4):
            raise ValueError("native in-progress target required")
        if not allowed[yellow_target]:
            raise GovernorInfeasible("YELLOW_TARGET_RECEIVER_CONFLICT")
        return MaskDecision(tuple(a == yellow_target for a in range(4)), "IN_PROGRESS_YELLOW")
    if not any(allowed):
        raise GovernorInfeasible("ALL_RECEIVERS_EXCLUDED")
    if green_age < settings.minimum_green_seconds:
        if not allowed[current_action]:
            raise GovernorInfeasible("DWELL_RECEIVER_CONFLICT")
        return MaskDecision(tuple(a == current_action for a in range(4)), "MINIMUM_ACTUAL_GREEN")
    urgent = sorted((m for m in movements if m.stopped_count
                     and m.no_discharge_seconds >= settings.service_deadline_seconds),
                    key=lambda m: (-m.no_discharge_seconds, m.movement))
    if urgent:
        m = urgent[0]
        if not m.protected_actions:
            raise GovernorInfeasible("OVERDUE_MOVEMENT_HAS_NO_PROTECTED_ACTION:" + m.movement)
        selected = tuple(a in m.protected_actions and allowed[a] for a in range(4))
        if not any(selected):
            raise GovernorInfeasible("OVERDUE_MOVEMENT_NOT_RECEIVABLE:" + m.movement)
        return MaskDecision(selected, "OVERDUE_ACTUAL_SERVICE", m.movement)
    return MaskDecision(tuple(allowed), "RECEIVING_ADMISSIBILITY")


def common_service_features(movements: Sequence[MovementStatus],
                            settings: GovernorSettings) -> np.ndarray:
    if not movements or len({m.movement for m in movements}) != len(movements):
        raise ValueError("complete unique current movement mapping required")
    rows: list[list[float]] = []
    for a in range(4):
        group = [m for m in movements if a in m.service_actions and m.stopped_count]
        rows.append([
            min(max((m.no_discharge_seconds for m in group), default=0)
                / settings.service_deadline_seconds, 1),
            min(max((m.oldest_stopped_seconds for m in group), default=0)
                / settings.service_deadline_seconds, 1),
            min(max((m.receiver_occupancy for m in group), default=0), 1),
        ])
    return np.asarray(rows, dtype=np.float32)


@dataclass(frozen=True)
class QueueVehicle:
    vehicle: str
    service_actions: tuple[int, ...]
    stopped_seconds_observed: float
    style: int | None

    def __post_init__(self) -> None:
        _actions(self.service_actions)
        if not self.vehicle or not isfinite(self.stopped_seconds_observed) or self.stopped_seconds_observed < 0:
            raise ValueError("current stopped vehicle and causal observed duration required")
        if self.style is not None and (type(self.style) is not int or self.style not in (0, 1, 2)):
            raise ValueError("style must be an observed controlled label or missing")


def label_urgency(vehicles: Sequence[QueueVehicle], deadline: float) -> np.ndarray:
    if not isfinite(deadline) or deadline <= 0:
        raise ValueError("positive fixed feature scale required")
    if len({v.vehicle for v in vehicles}) != len(vehicles):
        raise ValueError("duplicate current vehicle attribution")
    sums, count = np.zeros((4, 3)), np.zeros(4)
    for v in vehicles:
        for a in v.service_actions:
            count[a] += 1
            if v.style is not None:
                contrast = np.full(3, -1 / 3)
                contrast[v.style] += 1
                sums[a] += min(v.stopped_seconds_observed / deadline, 1) * contrast
    return (sums / np.maximum(count[:, None], 1)).astype(np.float32)


def permute_current_vehicles(vehicles: Sequence[QueueVehicle],
                             generator: np.random.Generator) -> tuple[QueueVehicle, ...]:
    if len({v.vehicle for v in vehicles}) != len(vehicles):
        raise ValueError("duplicate current vehicle attribution")
    labels = [v.style for v in vehicles if v.style is not None]
    shuffled = iter(generator.permutation(labels).tolist())
    return tuple(QueueVehicle(v.vehicle, v.service_actions, v.stopped_seconds_observed,
                             None if v.style is None else int(next(shuffled))) for v in vehicles)


def masked_distribution(logits: Tensor, allowed: Tensor) -> Categorical:
    if (logits.shape != allowed.shape or logits.shape[-1:] != (4,)
            or allowed.dtype != torch.bool or not torch.isfinite(logits).all()
            or not allowed.any(dim=-1).all()):
        raise ValueError("finite native logits and nonempty frozen boolean support required")
    return Categorical(logits=logits.masked_fill(~allowed, float("-inf")))


@dataclass(frozen=True)
class PolicyReceipt:
    common: tuple[float, ...]
    behavior: tuple[float, ...]
    mask: tuple[bool, bool, bool, bool]
    action: int
    old_masked_logp: float

    @classmethod
    def capture(cls, common: Sequence[float], behavior: Sequence[float],
                mask: Sequence[bool], action: int, logp: float) -> PolicyReceipt:
        if (len(mask) != 4 or any(type(x) is not bool for x in mask)
                or type(action) is not int or action not in range(4)
                or not mask[action] or not isfinite(logp)
                or any(not isfinite(x) for x in (*common, *behavior))):
            raise ValueError("immutable causal executed-policy receipt required")
        return cls(tuple(common), tuple(behavior), tuple(mask), action, float(logp))


def clipped_policy_loss(logits: Tensor, frozen_mask: Tensor, actions: Tensor,
                        old_masked_logp: Tensor, advantages: Tensor, clip: float) -> Tensor:
    if not isfinite(clip) or not 0 < clip < 1:
        raise ValueError("fixed native clipping range required")
    expected = logits.shape[:-1]
    if (actions.shape != expected or old_masked_logp.shape != expected
            or advantages.shape != expected or actions.dtype != torch.long
            or not torch.isfinite(old_masked_logp).all()
            or not torch.isfinite(advantages).all()):
        raise ValueError("aligned frozen on-policy rows required")
    if not ((actions >= 0) & (actions < 4)).all():
        raise ValueError("native action outside four phases")
    distribution = masked_distribution(logits, frozen_mask)
    if not frozen_mask.gather(-1, actions.unsqueeze(-1)).all():
        raise ValueError("executed action absent from frozen support")
    logp = distribution.log_prob(actions)
    ratio = torch.exp(logp - old_masked_logp)
    return -torch.minimum(ratio * advantages,
                          ratio.clamp(1 - clip, 1 + clip) * advantages).mean()


class ServiceDeficitModel(nn.Module):
    """Native-size single-return PPO,12 zero-init behavior input coefficients/hidden unit."""

    def __init__(self, physical_dim: int, hidden: int, *, behavior_enabled: bool) -> None:
        super().__init__()
        if type(physical_dim) is not int or physical_dim <= 0 or type(hidden) is not int or hidden <= 0:
            raise ValueError("explicit physical and hidden dimensions required")
        if type(behavior_enabled) is not bool:
            raise ValueError("explicit behavior ablation flag required")
        self.physical_dim = physical_dim
        self.behavior_enabled = behavior_enabled
        self.fc1 = nn.Linear(physical_dim + 12, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 4)
        self.behavior_in = nn.Linear(12, hidden, bias=False)
        self.critic = nn.Sequential(nn.Linear(physical_dim + 12, hidden), nn.ReLU(),
                                    nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.behavior_in.weight)

    def forward(self, common: Tensor, behavior: Tensor) -> tuple[Tensor, Tensor]:
        if (common.ndim != 2 or common.shape[-1] != self.physical_dim + 12
                or behavior.shape != (len(common), 12)
                or not torch.isfinite(common).all() or not torch.isfinite(behavior).all()):
            raise ValueError("aligned current common/behavior features required")
        z = behavior if self.behavior_enabled else torch.zeros_like(behavior)
        hidden = torch.relu(self.fc1(common) + self.behavior_in(z))
        return self.out(torch.relu(self.fc2(hidden))), self.critic(common).squeeze(-1)
