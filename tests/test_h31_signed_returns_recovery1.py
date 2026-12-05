"""The SAME30 v1 assertions with only the versioned guarded helper replaced."""

from __future__ import annotations

import torch

import tests.test_h31_signed_returns as original
from utils.traffic.h31_signed_returns_recovery1 import guarded_signed_actor_step_recovery1


class SignedReturnsRecoveryTests(original.SignedReturnsTests):
    def actor_call(self, optimizer: torch.optim.Optimizer, bound: torch.Tensor, validated: bool = True) -> dict:
        target = torch.tensor([[.7, .1, .1, .1]] * 3, dtype=torch.float64)
        return guarded_signed_actor_step_recovery1(self.model, optimizer, self.common, None, None, target, self.w, bound,
                                                  estimates_validated=validated, kl_budget=.02)
