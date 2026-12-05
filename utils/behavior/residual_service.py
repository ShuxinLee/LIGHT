"""Current traffic bypass with initially zero temporal correction."""
import torch
from torch import nn
from torch.nn import functional as F


class ResidualServiceModel(nn.Module):
    def __init__(self, features: int = 8, hidden: int = 16) -> None:
        super().__init__()
        self.current = nn.Sequential(nn.Linear(features, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.history = nn.GRU(features, hidden, batch_first=True)
        self.correction = nn.Linear(hidden, 1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] == 0 or not torch.isfinite(x).all():
            raise ValueError('Expected finite batch/time/features')
        _, h = self.history(x)
        return F.softplus(self.current(x[:, -1])+self.correction(h[-1])).squeeze(-1)
