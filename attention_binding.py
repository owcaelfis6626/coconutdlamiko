"""Per-source binding inside causal self-attention."""

from copy import copy
from math import sqrt
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode


KEYED_MODES = ("hadamard_keyed", "additive_keyed")
BIGRAM_MODES = ("bigram_hadamard", "bigram_additive")
FIRST_BIGRAM_MODES = ("first_bigram_hadamard", "first_bigram_additive")
DEFAULT_MODES = ("hadamard", "additive", "post_hadamard", "write_only", *KEYED_MODES)
# Coconut checkpoints store the index, so append new modes.
MODES = (*DEFAULT_MODES, *BIGRAM_MODES, *FIRST_BIGRAM_MODES)
_BACKEND = "coconut_token_binding"


class TokenBinding(nn.Module):
    """The read and write addresses have shape [batch, head, source, channel]."""

    def __init__(self, heads, width, mode="hadamard", d_model=None, identities=None):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown attention binding mode {mode}")
        self.mode = mode.removeprefix("first_")
        self.roles = nn.Parameter(torch.empty(heads, width, 2 * width))
        nn.init.uniform_(self.roles, -1 / sqrt(width), 1 / sqrt(width))
        self.gate = nn.Parameter(torch.zeros(heads, 1, 1))
        if mode in KEYED_MODES:
            if d_model is None or identities is None:
                raise ValueError("Keyed binding needs the model width and the identity stream")
            # Repeated subwords share their input embedding. Each layer and
            # head learns its own pair of projections from those embeddings.
            self.roles_k = nn.Parameter(torch.empty(heads, d_model, 2 * width))
            nn.init.uniform_(self.roles_k, -1 / sqrt(d_model), 1 / sqrt(d_model))
            self.identities = identities

    def keyed_addresses(self, value):
        """Return keyed addresses, or None when the stream does not align."""
        stream = self.identities
        if not stream:
            return None
        ident = stream[0] if len(stream) == 1 else torch.cat(stream, dim=1)
        if ident.shape[0] != value.shape[0] or ident.shape[1] != value.shape[-2]:
            return None
        soft = (ident.unsqueeze(1) @ self.roles_k).tanh()
        hard = torch.where(soft >= 0, 1., -1.).to(soft.dtype)
        return (hard + (soft - soft.detach())).chunk(2, dim=-1)

    def addresses(self, values):
        soft = (values @ self.roles).tanh()
        hard = torch.where(soft >= 0, 1., -1.).to(soft.dtype)
        return (hard + (soft - soft.detach())).chunk(2, dim=-1)

    def _bigram(self, value, weights, attn_mask, is_causal):
        targets, sources = weights.shape[-2:]
        if targets > sources:
            raise ValueError("Bigram binding requires a source row for each query")
        # SDPA's causal triangle starts at the top left. Cached decoder calls
        # append the current rows on the right and supply their own mask.
        offset = 0 if is_causal else sources - targets
        # Unit-variance projections at initialization for the shared uniform roles.
        rows = F.normalize(value, dim=-1, eps=1e-3) * sqrt(3 * value.shape[-1])
        address, payload = (rows @ self.roles).chunk(2, dim=-1)
        read = address[..., offset:offset + targets, :]
        prev, current = address[..., :-1, :], payload[..., 1:, :]
        pair = prev * current if self.mode == "bigram_hadamard" else prev + current
        if attn_mask is None:
            written = payload + F.pad(pair, (0, 0, 1, 0))
            return read * (weights @ written)

        # Neither the predecessor nor the query's own value may bypass a mask.
        # Dropout affects the destination weight, not predecessor visibility.
        visible = attn_mask if attn_mask.dtype == torch.bool else attn_mask > torch.finfo(attn_mask.dtype).min
        visible = visible.expand_as(weights)
        own = visible.diagonal(offset, dim1=-2, dim2=-1)
        read = read.masked_fill(~own.unsqueeze(-1), 0)
        pair_weights = weights[..., 1:] * visible[..., :-1]
        return read * (weights @ payload + pair_weights @ pair)

    def mix(self, query, value, weights, *, attn_mask=None, is_causal=False):
        gate = self.gate.tanh().to(value.dtype)
        if self.mode in BIGRAM_MODES:
            return weights @ value + gate * self._bigram(value, weights, attn_mask, is_causal)
        if self.mode == "post_hadamard":
            pooled = weights @ value
            src, dst = self.addresses(pooled)
            read = (query * src).mean(-1, keepdim=True)
            return pooled + gate * (dst * (pooled + read) - pooled)

        keyed = self.keyed_addresses(value) if self.mode in KEYED_MODES else None
        src, dst = self.addresses(value) if keyed is None else keyed
        if self.mode in ("additive", "additive_keyed"):
            read = query.mean(-1, keepdim=True) - src.mean(-1).unsqueeze(-2)
            return weights @ (value + gate * dst) + gate * (weights * read).sum(-1, keepdim=True)

        # r_ij = mean(q_i * src_j). Factor the sum of dst_j * (v_j + r_ij)
        # to avoid allocating a [batch, head, query, source, channel] tensor.
        bound = value + gate * (dst * value - value)
        if self.mode == "write_only":
            return weights @ bound
        read = (query @ src.transpose(-1, -2)) / query.shape[-1]
        return weights @ bound + (weights * read) @ (gate * dst)

    def forward(self, query, key, value, attn_mask=None, dropout_p=0., is_causal=False, *, scale=None,
                enable_gqa=False):
        if query.shape[1] != key.shape[1]:
            if not enable_gqa or query.shape[1] % key.shape[1]:
                raise ValueError("Incompatible query and key head counts")
            repeats = query.shape[1] // key.shape[1]
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)
        if query.shape[1] != len(self.roles) or query.shape[-1] != self.roles.shape[1]:
            raise ValueError("Unexpected attention head layout")

        scores = (query @ key.transpose(-1, -2)) * (query.shape[-1] ** -.5 if scale is None else scale)
        if is_causal:
            allowed = torch.ones(scores.shape[-2:], dtype=torch.bool, device=query.device).tril()
            scores = scores.masked_fill(~allowed, -torch.inf)
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attn_mask, -torch.inf)
            else:
                scores = scores + attn_mask
        # A completely masked row has no source. Avoid NaN gradients through softmax.
        empty = (scores <= torch.finfo(scores.dtype).min).all(-1, keepdim=True)
        dtype = torch.float32 if scores.dtype in (torch.float16, torch.bfloat16) else scores.dtype
        weights = scores.masked_fill(empty, 0).softmax(-1, dtype=dtype).to(value.dtype)
        weights = F.dropout(weights.masked_fill(empty, 0), p=dropout_p, training=dropout_p > 0)
        if self.mode in BIGRAM_MODES:
            result = self.mix(query, value, weights, attn_mask=attn_mask, is_causal=is_causal)
        else:
            result = self.mix(query, value, weights)
        return result.masked_fill(empty, 0), weights


def _attention(module, query, key, value, attention_mask, dropout=0., scaling=None, **kwargs):
    # The parent decoder still constructs its native causal mask. SDPA can
    # omit it for an unpadded prefill or a single query with a cached prefix.
    target, source = query.shape[-2], key.shape[-2]
    causal = attention_mask is None and target == source and target > 1
    if attention_mask is None and target != source and target > 1:
        attention_mask = torch.ones((target, source), dtype=torch.bool, device=query.device).tril(source - target)
    output, weights = module.token_binding(query, key, value, attention_mask, dropout, is_causal=causal, scale=scaling,
                                           enable_gqa=query.shape[1] != key.shape[1])
    return output.transpose(1, 2).contiguous(), weights


class _LegacySDPA(TorchFunctionMode):
    """Scope the replacement to one attention call on Transformers 4.46."""

    def __init__(self, binding):
        super().__init__()
        self.binding = binding
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.scaled_dot_product_attention:
            self.calls += 1
            return self.binding(*args, **(kwargs or {}))[0]
        return func(*args, **(kwargs or {}))


def _legacy_forward(module, *args, **kwargs):
    with _LegacySDPA(module.token_binding) as dispatch:
        result = type(module).forward(module, *args, **kwargs)
    if dispatch.calls != 1:
        raise RuntimeError("Token binding requires one SDPA call per attention block on this Transformers version")
    return result


def self_attentions(model):
    base = model.base_model
    kind = model.config.model_type
    if kind == "gpt2":
        return [layer.attn for layer in base.h]
    if kind == "gpt_neox":
        return [layer.attention for layer in base.layers]
    if kind in ("llama", "qwen2"):
        return [layer.self_attn for layer in base.layers]
    raise ValueError(f"Token binding does not support {kind}")


def install_token_binding(model, mode="hadamard"):
    """Install on the selected self-attention layers with layer-local configs."""
    import transformers

    if mode not in MODES:
        raise ValueError(f"Unknown attention binding mode {mode}")
    layers = self_attentions(model)
    if any(hasattr(layer, "token_binding") for layer in layers):
        raise ValueError("Token binding is already installed")
    if mode in FIRST_BIGRAM_MODES:
        layers = layers[:1]
    config = model.config
    backend = config._attn_implementation
    if backend not in ("eager", "sdpa"):
        raise ValueError("Load a causal model with SDPA or eager attention for token binding")
    interface = getattr(transformers, "AttentionInterface", None)
    if interface is not None:
        interface.register(_BACKEND, _attention)
    elif backend != "sdpa":
        raise ValueError("This Transformers version requires attn_implementation='sdpa' for token binding")
    heads = config.num_attention_heads
    width = getattr(config, "head_dim", None) or config.hidden_size // heads
    for layer in layers:
        param = next(layer.parameters())
        extra = dict(d_model=config.hidden_size, identities=[]) if mode in KEYED_MODES else {}
        layer.token_binding = TokenBinding(heads, width, mode, **extra).to(device=param.device, dtype=param.dtype)
        if interface is not None:
            # Keep the outer mask builder and its padding/cache policy unchanged.
            layer.config = copy(layer.config)
            layer.config._attn_implementation = _BACKEND
        else:
            layer.forward = MethodType(_legacy_forward, layer)
