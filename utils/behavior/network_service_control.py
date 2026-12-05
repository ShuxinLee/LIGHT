"""H21 engineering primitives; not yet an online SUMO controller."""
from collections.abc import Callable
import torch
from torch import nn
from torch.nn import functional as F


class MovementServiceModel(nn.Module):
    def __init__(self, features: int, hidden: int = 16) -> None:
        super().__init__()
        self.encoder = nn.GRU(features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        if history.ndim != 4 or not torch.isfinite(history).all():
            raise ValueError('Expected finite [batch,movement,time,feature] history')
        b, m, t, f = history.shape
        _, h = self.encoder(history.reshape(b*m,t,f))
        return F.softplus(self.head(h[-1])).reshape(b,m)


def constrained_flow(count: torch.Tensor, capacity: torch.Tensor, request: torch.Tensor,
                     source: torch.Tensor, destination: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Destination -1 denotes network exit. No external arrivals in this primitive."""
    if count.ndim != 2 or capacity.shape != count.shape or request.ndim != 2:
        raise ValueError('Invalid shape')
    b, lanes = count.shape
    if request.shape[0] != b or source.shape != (request.shape[1],) or destination.shape != source.shape:
        raise ValueError('Invalid movement shape')
    if source.dtype != torch.long or destination.dtype != torch.long:
        raise ValueError('Indices must be int64')
    if any(not torch.isfinite(x).all() for x in (count, capacity, request)):
        raise ValueError('Nonfinite input')
    if (count < 0).any() or (capacity < count).any() or (request < 0).any():
        raise ValueError('Invalid vehicle/storage/request values')
    if (source < 0).any() or (source >= lanes).any() or (destination < -1).any() or (destination >= lanes).any():
        raise ValueError('Invalid topology')
    src = source.expand(b,-1)
    dst = destination.clamp_min(0).expand(b,-1)
    inside = (destination >= 0).to(count.dtype).expand(b,-1)
    demand = torch.zeros_like(count).scatter_add(1,src,request)
    source_scale = torch.minimum(torch.ones_like(count),count/demand.clamp_min(1e-8))
    flow = request * source_scale.gather(1,src)
    incoming = torch.zeros_like(count).scatter_add(1,dst,flow*inside)
    receive_scale = torch.minimum(torch.ones_like(count),(capacity-count)/incoming.clamp_min(1e-8))
    flow = flow * (inside*receive_scale.gather(1,dst)+(1-inside))
    updated = count-torch.zeros_like(count).scatter_add(1,src,flow)+torch.zeros_like(count).scatter_add(1,dst,flow*inside)
    exported = (flow*(1-inside)).sum(dim=1)
    return updated, flow, exported


def joint_sequence_search(initial: torch.Tensor, phases: int, score: Callable[[torch.Tensor], float],
                          sweeps: int = 2) -> tuple[torch.Tensor, float]:
    """Deterministic coordinate search; score lower is better, no optimality claim."""
    import math
    if initial.ndim != 2 or initial.dtype != torch.long or phases < 1 or sweeps < 1:
        raise ValueError('Invalid plan')
    if (initial < 0).any() or (initial >= phases).any():
        raise ValueError('Invalid phase')
    plan = initial.clone()
    best = float(score(plan.clone()))
    if not math.isfinite(best):
        raise ValueError('Invalid initial score')
    for _ in range(sweeps):
        for t in range(plan.shape[0]):
            for i in range(plan.shape[1]):
                for a in range(phases):
                    candidate = plan.clone()
                    candidate[t,i] = a
                    value = float(score(candidate.clone()))
                    if math.isfinite(value) and value < best:
                        plan, best = candidate, value
    return plan, best
