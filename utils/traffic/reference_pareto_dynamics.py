"""H30 paired-response algebra and joint reference gate, not a SUMO controller."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class ResponseSettings:
    traffic_dim: int = 12
    behavior_dim: int = 6
    ridge_lambda: float = 1.0
    minimum_fit_samples: int = 64
    minimum_calibration_samples: int = 64
    calibration_quantile: float = 0.9

    def __post_init__(self) -> None:
        for value in (self.traffic_dim, self.behavior_dim,
                      self.minimum_fit_samples, self.minimum_calibration_samples):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("positive integer dimensions and sample counts required")
        if not isfinite(self.ridge_lambda) or self.ridge_lambda <= 0:
            raise ValueError("finite positive ridge required")
        if not isfinite(self.calibration_quantile) or not 0 < self.calibration_quantile <= 1:
            raise ValueError("calibration quantile must be in (0, 1]")


def _array(value: Sequence[float] | np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    result = np.array(value, dtype=float, copy=True)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"finite array with shape {shape} required")
    return result


def _matrix(value: np.ndarray, columns: int) -> np.ndarray:
    result = np.array(value, dtype=float, copy=True)
    if result.ndim != 2 or result.shape[1] != columns or not np.all(np.isfinite(result)):
        raise ValueError(f"finite two-dimensional data with {columns} columns required")
    return result


@dataclass(frozen=True)
class ResponseModel:
    settings: ResponseSettings
    common_weights: np.ndarray
    behavior_weights: np.ndarray
    behavior_fitted: bool = False

    def __post_init__(self) -> None:
        common = _array(self.common_weights, (self.settings.traffic_dim + 1, 3))
        behavior = _array(self.behavior_weights, (self.settings.behavior_dim, 3))
        if not self.behavior_fitted and np.any(behavior != 0):
            raise ValueError("unfitted optional block must be exactly zero")
        common.flags.writeable = False
        behavior.flags.writeable = False
        object.__setattr__(self, "common_weights", common)
        object.__setattr__(self, "behavior_weights", behavior)

    @property
    def parameter_slots(self) -> int:
        return int(self.common_weights.size + self.behavior_weights.size)

    def predict(self, traffic: Sequence[float], behavior: Sequence[float] | None = None,
                *, labels_available: bool = False) -> np.ndarray:
        if type(labels_available) is not bool:
            raise ValueError("explicit boolean inference availability required")
        x = _array(traffic, (self.settings.traffic_dim,))
        prediction = np.r_[1.0, x] @ self.common_weights
        if self.behavior_fitted and labels_available and behavior is not None:
            prediction = prediction + _array(behavior, (self.settings.behavior_dim,)) @ self.behavior_weights
        if not np.all(np.isfinite(prediction)):
            raise ValueError("nonfinite predicted paired response")
        return prediction


def _ridge(x: np.ndarray, y: np.ndarray, penalty: float) -> np.ndarray:
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


def fit_nested_models(traffic: np.ndarray, behavior: np.ndarray | None,
                      paired_targets: np.ndarray, settings: ResponseSettings,
                      *, labels_available: np.ndarray | None = None
                      ) -> tuple[ResponseModel, ResponseModel]:
    """Fit common response once, then optional residual; never alter common weights."""
    x = _matrix(traffic, settings.traffic_dim)
    y = _matrix(paired_targets, 3)
    n = len(x)
    if len(y) != n or n < settings.minimum_fit_samples:
        raise ValueError("insufficient or misaligned paired training rows")
    design = np.column_stack((np.ones(n), x))
    common = _ridge(design, y, settings.ridge_lambda)
    optional = np.zeros((settings.behavior_dim, 3))
    neutral = ResponseModel(settings, common, optional)
    if behavior is None:
        return neutral, ResponseModel(settings, common, optional)
    z = np.array(behavior, dtype=float, copy=True)
    if z.shape != (n, settings.behavior_dim):
        raise ValueError("behavior rows or columns misaligned")
    known = np.ones(n, dtype=bool) if labels_available is None else np.array(labels_available, copy=True)
    if known.shape != (n,) or known.dtype != np.dtype(bool):
        raise ValueError("explicit boolean label availability required")
    if not np.all(np.isfinite(z[known])):
        raise ValueError("known behavior features must be finite")
    if int(known.sum()) < settings.minimum_fit_samples:
        return neutral, ResponseModel(settings, common, optional)
    # Missing rows still train the shared physical model, never the optional block.
    optional = _ridge(z[known], (y - design @ common)[known], settings.ridge_lambda)
    return neutral, ResponseModel(settings, common, optional, behavior_fitted=True)


def calibrate_error_radius(model: ResponseModel, traffic: np.ndarray,
                           paired_targets: np.ndarray, behavior: np.ndarray | None = None,
                           *, labels_available: np.ndarray | None = None) -> np.ndarray:
    """Freeze a separate calibration envelope; this is not a safety certificate."""
    x = _matrix(traffic, model.settings.traffic_dim)
    y = _matrix(paired_targets, 3)
    n = len(x)
    if len(y) != n or n < model.settings.minimum_calibration_samples:
        raise ValueError("insufficient or misaligned calibration rows")
    if behavior is not None and np.asarray(behavior).shape != (n, model.settings.behavior_dim):
        raise ValueError("calibration behavior shape mismatch")
    known = np.zeros(n, dtype=bool) if labels_available is None else np.array(labels_available, copy=True)
    if known.shape != (n,) or known.dtype != np.dtype(bool):
        raise ValueError("explicit boolean calibration availability required")
    prediction = np.stack([model.predict(row, None if behavior is None else behavior[i],
                                        labels_available=bool(known[i])) for i, row in enumerate(x)])
    errors = np.abs(y - prediction)
    index = ceil(model.settings.calibration_quantile * n) - 1
    return np.sort(errors, axis=0)[index].copy()


@dataclass(frozen=True)
class JointCandidate:
    candidate_id: str
    actions: tuple[int, ...]
    predicted_delta: tuple[float, float, float]
    error_radius: tuple[float, float, float]
    support_verified: bool = False
    receiving_feasible: bool = False


@dataclass(frozen=True)
class JointChoice:
    actions: tuple[int, ...]
    candidate_id: str | None
    accepted: bool
    reason: str
    upper_delta: tuple[float, float, float] | None
    evaluated: int


def _actions(values: Sequence[int], action_counts: Sequence[int]) -> tuple[int, ...]:
    if len(values) != len(action_counts):
        raise ValueError("one native action is required at every intersection")
    result = []
    for value, count in zip(values, action_counts):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                or not 0 <= value < count):
            raise ValueError("action must be an existing integer phase index")
        result.append(int(value))
    return tuple(result)


def select_joint_actions(reference: Sequence[int], candidates: Iterable[JointCandidate],
                        action_counts: Sequence[int], *, epsilon: float = 1e-9) -> JointChoice:
    """Select only predicted joint Pareto improvements; reference otherwise wins."""
    if not action_counts or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0
                                for n in action_counts):
        raise ValueError("nonempty native action cardinalities required")
    if not isfinite(epsilon) or epsilon < 0:
        raise ValueError("finite nonnegative comparison tolerance required")
    baseline = _actions(reference, action_counts)
    eligible: list[tuple[tuple[object, ...], JointCandidate, tuple[float, float, float]]] = []
    identities: set[str] = set()
    evaluated = 0
    for candidate in candidates:
        if not isinstance(candidate.candidate_id, str) or not candidate.candidate_id:
            raise ValueError("nonempty candidate identity required")
        if candidate.candidate_id in identities:
            raise ValueError("duplicate candidate identity")
        identities.add(candidate.candidate_id)
        actions = _actions(candidate.actions, action_counts)
        delta = _array(candidate.predicted_delta, (3,))
        radius = _array(candidate.error_radius, (3,))
        if np.any(radius < 0):
            raise ValueError("error radius cannot be negative")
        if type(candidate.support_verified) is not bool or type(candidate.receiving_feasible) is not bool:
            raise ValueError("support and receiving audit flags must be explicit booleans")
        evaluated += 1
        if (actions == baseline or not candidate.support_verified or not candidate.receiving_feasible):
            continue
        upper = delta + radius
        if not np.all(np.isfinite(upper)):
            raise ValueError("nonfinite conservative response bound")
        if upper[0] < -epsilon and upper[1] < -epsilon and upper[2] <= 0:
            values = tuple(float(v) for v in upper)
            key = (values[2], values[1], values[0], actions, candidate.candidate_id)
            eligible.append((key, candidate, values))
    if not eligible:
        return JointChoice(baseline, None, False, "REFERENCE_NO_VERIFIED_JOINT_IMPROVEMENT", None, evaluated)
    _, selected, upper = min(eligible, key=lambda item: item[0])
    return JointChoice(tuple(selected.actions), selected.candidate_id, True,
                       "PREDICTED_JOINT_PARETO_NOT_PHYSICAL_SAFETY_CERTIFICATE", upper, evaluated)
