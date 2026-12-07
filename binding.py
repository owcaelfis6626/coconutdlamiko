import torch
from torch import nn


class StateBinding(nn.Module):
    """Gated delta write to a recurrent vector using a learned bipolar key."""

    def __init__(self, width, mode="hadamard"):
        super().__init__()
        if mode not in ("hadamard", "additive"):
            raise ValueError(f"Unknown binding mode {mode}")
        self.mode = mode
        self.key = nn.Linear(width, width)
        self.update = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, previous, proposal):
        soft_key = self.key(proposal).tanh()
        signs = torch.where(soft_key >= 0, 1.0, -1.0).to(soft_key.dtype)
        key = signs + (soft_key - soft_key.detach())
        if self.mode == "hadamard":
            delta = key * self.update(proposal + previous * key)
        else:
            delta = self.update(proposal + previous - key) + key
        return proposal + self.gate.tanh() * (previous + delta - proposal)
