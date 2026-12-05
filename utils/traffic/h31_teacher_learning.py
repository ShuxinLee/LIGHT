"""Teacher-only native targets/BC primitives; no E-step support certification."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from utils.traffic.h31_current_features import encode_node
from utils.traffic.h31_signed_returns import SignedPhaseVariationalModel


def reference_returns(signals: np.ndarray, *, gamma: float = .99) -> np.ndarray:
    values = np.asarray(signals, np.float64)
    if (values.ndim != 3 or values.shape[1:] != (16, 3) or not len(values)
            or not np.isfinite(values).all() or np.any(values[..., 1] < 0)
            or not np.isfinite(gamma) or not 0 <= gamma < 1):
        raise ValueError('finite [T,16,3] native signals with nonnegative queue required')
    result = np.zeros_like(values)
    following = np.zeros((16, 3))
    for t in range(len(values) - 1, -1, -1):
        following = values[t] + gamma * following
        result[t] = following
    return result


def frozen_return_scales(targets: np.ndarray) -> np.ndarray:
    value = np.asarray(targets, float)
    if value.ndim != 2 or value.shape[1] != 3 or not len(value) or not np.isfinite(value).all():
        raise ValueError('finite native return rows required')
    return np.maximum(1., np.abs(value).mean(0))


def permuted_current_style(raw_nodes: Sequence[dict[str, Any]], *, seed: int, snapshot: int,
                           scale: float = 7.5) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle current vehicle labels, not class names or future observations."""
    known: dict[str, int] = {}
    for node in raw_nodes:
        for item in node['vehicles']:
            if item['style'] in (0, 1, 2):
                if item['vehicle'] in known and known[item['vehicle']] != item['style']:
                    raise ValueError('current vehicle label inconsistent across nodes')
                known[item['vehicle']] = item['style']
    ids = sorted(known)
    values = np.array([known[v] for v in ids], dtype=np.int64)
    shuffled = np.random.default_rng(np.random.SeedSequence([seed, snapshot])).permutation(values)
    mapping = dict(zip(ids, shuffled.tolist()))
    blocks, masks = [], []
    for raw in raw_nodes:
        copy = deepcopy(raw)
        for item in copy['vehicles']:
            if item['vehicle'] in mapping: item['style'] = mapping[item['vehicle']]
        _, block, valid = encode_node(copy, scale)
        blocks.append(block); masks.append(valid)
    return np.asarray(blocks), np.asarray(masks)


class ScaledTeacherModel(SignedPhaseVariationalModel):
    def __init__(self, *, behavior_enabled: bool, scales: Sequence[float]) -> None:
        super().__init__(behavior_enabled=behavior_enabled)
        value = torch.as_tensor(scales, dtype=torch.float32)
        if value.shape != (3,) or not torch.isfinite(value).all() or torch.any(value <= 0):
            raise ValueError('fixed positive three return scales required')
        self.register_buffer('return_scales', value.clone())

    def forward(self, common: Tensor, style: Tensor | None = None,
                label_available: Tensor | None = None) -> tuple[Tensor, Tensor]:
        logits, returns = super().forward(common, style, label_available)
        return logits, returns * self.return_scales

    def critic_parameters(self) -> list[torch.nn.Parameter]:
        return list(self.critic_common.parameters()) + list(self.critic_style.parameters())


def supervised_update(model: ScaledTeacherModel, actor: torch.optim.Optimizer,
                      critic: torch.optim.Optimizer, common: Tensor, style: Tensor,
                      available: Tensor, actions: Tensor, native_targets: Tensor) -> dict[str, float]:
    n = len(common)
    if (not n or actions.shape != (n,) or actions.dtype != torch.long
            or native_targets.shape != (n, 3) or not torch.isfinite(native_targets).all()
            or torch.any(actions < 0) or torch.any(actions >= 4) or torch.any(native_targets[:, 1] < 0)):
        raise ValueError('valid native reference action and signed taken-action returns required')
    actor_ids = {id(p) for g in actor.param_groups for p in g['params']}
    critic_ids = {id(p) for g in critic.param_groups for p in g['params']}
    if actor_ids != {id(p) for p in model.actor_parameters()} or critic_ids != {id(p) for p in model.critic_parameters()}:
        raise ValueError('separate exact actor/critic optimizer ownership required')
    before = deepcopy(model.state_dict()), deepcopy(actor.state_dict()), deepcopy(critic.state_dict())
    try:
        logits, _ = model(common, style, available)
        actor_loss = F.cross_entropy(logits, actions)
        actor.zero_grad(set_to_none=True); actor_loss.backward(); actor.step()
        _, values = model(common, style, available)
        selected = values[torch.arange(n, device=actions.device), actions]
        critic_loss = ((selected - native_targets) / model.return_scales).square().mean()
        critic.zero_grad(set_to_none=True); critic_loss.backward(); critic.step()
        if not torch.isfinite(actor_loss) or not torch.isfinite(critic_loss) or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError('nonfinite supervised update')
    except BaseException:
        model.load_state_dict(before[0]); actor.load_state_dict(before[1]); critic.load_state_dict(before[2])
        actor.zero_grad(set_to_none=True); critic.zero_grad(set_to_none=True)
        raise
    return {'actor_loss': float(actor_loss.detach()), 'critic_loss': float(critic_loss.detach())}
