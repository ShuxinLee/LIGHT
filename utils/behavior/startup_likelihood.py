"""Lognormal interval/right-censored loss for prospective startup labels."""
from __future__ import annotations
import torch


def interval_nll(parameters: torch.Tensor, lower: torch.Tensor,
                 upper: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """For censored records lower is conservative known exposure; upper unused."""
    if parameters.ndim != 2 or parameters.shape[1] != 2:
        raise ValueError("expected mean/log-scale output pairs")
    if not (len(parameters) == len(lower) == len(upper) == len(event)):
        raise ValueError("unaligned records")
    if bool((lower < 0).any()) or bool((event & (upper <= lower)).any()):
        raise ValueError("invalid duration bounds")
    mu = parameters[:, 0].double()
    sigma = torch.nn.functional.softplus(parameters[:, 1].double()) + .05
    lower, upper = lower.double(), upper.double()
    zlo = (torch.log(lower.clamp_min(1e-12)) - mu) / sigma
    zhi = (torch.log(upper.clamp_min(1e-12)) - mu) / sigma
    log_lo = torch.where(lower > 0, torch.special.log_ndtr(zlo), torch.full_like(zlo, -torch.inf))
    log_hi = torch.special.log_ndtr(zhi)
    difference = (log_lo - log_hi).clamp_max(-1e-12)
    log_mass = log_hi + torch.log(-torch.expm1(difference))
    log_survival = torch.where(lower > 0, torch.special.log_ndtr(-zlo), torch.zeros_like(zlo))
    return -torch.where(event, log_mass, log_survival).mean()
