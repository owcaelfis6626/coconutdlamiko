import torch
from torch import nn

from attention_binding import KEYED_MODES, MODES, install_token_binding, self_attentions


STEP_MODES = ("step_hadamard", "step_additive")


def identity_stream(backbone):
    """One shared identity stream for every keyed binding layer."""
    stream = []
    for layer in self_attentions(backbone):
        binding = getattr(layer, "token_binding", None)
        if binding is not None and getattr(binding, "mode", None) in KEYED_MODES:
            binding.identities = stream
    return stream


def configure_binding(backbone, mode):
    """Only historical step controls return an extra module outside attention."""
    if mode in MODES:
        install_token_binding(backbone, mode)
    elif mode in STEP_MODES:
        return StateBinding(backbone.config.hidden_size, mode.removeprefix("step_"))
    elif mode and mode != "plain":
        raise ValueError(f"Unknown binding mode {mode}")
    return None


def gate_values(backbone, step):
    if step is not None:
        return step.gate.detach().tanh().item()
    return [layer.token_binding.gate.detach().tanh().flatten().tolist()
            for layer in self_attentions(backbone) if hasattr(layer, "token_binding")]


class StateBinding(nn.Module):
    """Legacy one-key control applied to a completed thought, after self-attention."""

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
