# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import torch
import torch.nn as nn
from contextlib import ExitStack
from math import isfinite
from torch.nn import CrossEntropyLoss
from collections import namedtuple
from binding import MODES, configure_binding, identity_stream
from attention_binding import KEYED_MODES, self_attentions
from torch.nn import functional as F
from transformers.models.gpt2 import GPT2LMHeadModel

Outputs = namedtuple("Outputs", ["loss", "inputs_embeds", "logits"])
MAX_N_LATENT = 8


def _plain_mix(query, value, weights, **kwargs):
    return weights @ value


class Coconut(nn.Module):

    def __init__(
        self,
        base_causallm,
        latent_token_id,
        start_latent_id,
        end_latent_id,
        eos_token_id,
        binding=None,
        state_only=False,
        hadamard_usage_weight=0.0,
        hadamard_usage_margin=0.1,
    ):

        super(Coconut, self).__init__()
        self.gen_forward_cnt = 0
        self.base_causallm = base_causallm
        self.latent_token_id = latent_token_id
        self.eos_token_id = eos_token_id
        self.start_latent_id = start_latent_id
        self.end_latent_id = end_latent_id
        self.state_only = state_only
        if any(not isfinite(x) or x < 0 for x in (hadamard_usage_weight, hadamard_usage_margin)):
            raise ValueError("Hadamard usage weight and margin must be finite and nonnegative")
        if hadamard_usage_weight and (
            binding not in ("hadamard", "hadamard_keyed", "bigram_hadamard", "first_bigram_hadamard")
            or not state_only
        ):
            raise ValueError("Hadamard usage penalty requires token Hadamard and state-only decoding")
        self.hadamard_usage_weight = hadamard_usage_weight
        self.hadamard_usage_margin = hadamard_usage_margin

        # tested with GPT2 and Llama3
        if isinstance(self.base_causallm, GPT2LMHeadModel):
            self.embedding = self.base_causallm.transformer.get_input_embeddings()
        else:
            self.embedding = self.base_causallm.get_input_embeddings()

        self.binding = configure_binding(self.base_causallm, binding)
        self.identities = identity_stream(base_causallm) if binding in KEYED_MODES else None
        if binding in MODES:
            self.register_buffer("token_binding_mode", torch.tensor(MODES.index(binding)))

    def _decode(self, decoder, source, start=0, **kwargs):
        # Address cached positions by their original inputs as well as the new rows.
        if self.identities is None:
            return decoder(inputs_embeds=source[:, start:], **kwargs)
        self.identities.append(source)
        try:
            return decoder(inputs_embeds=source[:, start:], **kwargs)
        finally:
            self.identities.clear()

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # The runner also loads with strict=False. A legacy checkpoint must
        # never silently turn into a model with fresh, zero-gated bindings.
        if "binding.key.weight" in state_dict and self.binding is None:
            raise ValueError("This checkpoint uses step_hadamard or step_additive")
        if "token_binding_mode" in state_dict and (
            not hasattr(self, "token_binding_mode")
            or state_dict["token_binding_mode"].item() != self.token_binding_mode.item()
        ):
            raise ValueError("Checkpoint uses a different token binding mode")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, input_ids, attention_mask, labels, position_ids, **kwargs):
        args = (input_ids, attention_mask, labels, position_ids)
        if not (self.training and self.hadamard_usage_weight and labels is not None
                and torch.is_grad_enabled()):
            return self._forward(*args)

        devices = [input_ids.device.index] if input_ids.is_cuda else []
        # Replay the same dropout masks so the gap measures the intervention.
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            baseline = self._forward(input_ids, attention_mask, None, position_ids, ablate_prefix=True)
            targets = labels[:, -baseline.logits.size(1):][:, 1:]
            off = self._answer_loss(baseline.logits, targets)
            del baseline
        result = self._forward(*args)
        on = self._answer_loss(result.logits, targets)
        valid = targets.ne(-100).any(dim=1)
        penalty = (F.relu(self.hadamard_usage_margin + on - off) * valid).sum()
        penalty = penalty / valid.sum().clamp_min(1)
        return result._replace(loss=result.loss + self.hadamard_usage_weight * penalty)

    @staticmethod
    def _answer_loss(logits, targets):
        losses = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), targets, reduction="none")
        return losses.sum(dim=1) / targets.ne(-100).sum(dim=1).clamp_min(1)

    def _forward(self, input_ids, attention_mask, labels, position_ids, ablate_prefix=False):
        """In state-only mode logits start at the last continuous input."""
        positions = {}
        for row, col in input_ids.eq(self.latent_token_id).nonzero().tolist():
            positions.setdefault(col, []).append(row)
        if 0 in positions:
            raise ValueError("A thought needs a preceding token")
        if self.state_only and (
            not positions or any(len(rows) != len(input_ids) for rows in positions.values())
            or max(positions) - min(positions) + 1 != len(positions)
        ):
            raise ValueError("State-only decoding needs an aligned block of continuous thoughts")

        logits = []
        inputs_embeds = self.embedding(input_ids)
        start = 0
        kv_cache = None
        # The strict readout never needs vocabulary logits on the graph.
        decoder = self.base_causallm.base_model if self.state_only else self.base_causallm
        for end in sorted(positions):
            with ExitStack() as stack:
                if ablate_prefix:
                    for layer in self_attentions(self.base_causallm):
                        binding = getattr(layer, "token_binding", None)
                        if binding is None:
                            continue
                        # Keep the same attention weights, masking and dropout.
                        binding.mix = _plain_mix
                        stack.callback(delattr, binding, "mix")
                outputs = self._decode(
                    decoder, inputs_embeds[:, :end], start,
                    attention_mask=attention_mask[:, :end],
                    position_ids=position_ids[:, start:end],
                    past_key_values=kv_cache,
                    use_cache=True,
                    output_hidden_states=not self.state_only,
                )
            if self.state_only:
                hidden = outputs.last_hidden_state
            else:
                logits.append(outputs.logits)
                hidden = outputs.hidden_states[-1]
            kv_cache = outputs.past_key_values
            rows = torch.tensor(positions[end], device=input_ids.device)
            proposal = hidden[rows, -1]
            if self.binding is not None:
                previous = inputs_embeds[rows, end - 1]
                prior = input_ids[rows, end - 1] == self.latent_token_id
                proposal = self.binding(previous * prior[:, None], proposal)
            cols = torch.full_like(rows, end)
            inputs_embeds = inputs_embeds.index_put((rows, cols), proposal.to(inputs_embeds.dtype))
            start = end

        if self.state_only:
            # Drop the graph and earlier thought KV. Reset positions so even
            # the number of prompt tokens is unavailable at the readout.
            kv_cache = None
            attention_mask = attention_mask[:, start:]
            position_ids = (attention_mask.long().cumsum(1) - 1).clamp_min(0)
            if labels is not None:
                labels = labels[:, start:]
        else:
            position_ids = position_ids[:, start:]
        outputs = self._decode(
            self.base_causallm,
            inputs_embeds[:, start:] if self.state_only else inputs_embeds,
            0 if self.state_only else start,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=kv_cache,
            # Transformers 4.46 converts legacy tuples only with caching enabled.
            use_cache=isinstance(kv_cache, tuple),
        )
        if not ablate_prefix:
            self.gen_forward_cnt += len(positions) + 1
        logits = torch.cat([*logits, outputs.logits], dim=1) if logits else outputs.logits
        loss = None
        if labels is not None:
            loss = CrossEntropyLoss()(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return Outputs(loss=loss, inputs_embeds=inputs_embeds, logits=logits)

    def generate(
        self,
        input_ids,
        attention_mask,
        max_new_tokens=16,
        output_embedding=False,
        synced_gpus=False,
        **kwargs
    ):
        self.gen_forward_cnt = 0
        assert input_ids.shape[0] == 1, "only support batch_size == 1 now"
        tokens = input_ids[0].detach().tolist()
        positions = (attention_mask.long().cumsum(1) - 1).clamp_min(0)
        outputs = self.forward(input_ids, attention_mask, None, positions)
        embeddings = outputs.inputs_embeds
        start = input_ids.size(1) - outputs.logits.size(1)
        mask = attention_mask[:, start:]

        def decode():
            self.gen_forward_cnt += 1
            return self._decode(
                self.base_causallm, embeddings[:, start:],
                attention_mask=mask,
                position_ids=(mask.long().cumsum(1) - 1).clamp_min(0),
                use_cache=False,
            )

        for step in range(max_new_tokens):
            if step:
                outputs = decode()
            token = outputs.logits[:, -1].argmax(-1, keepdim=True)
            index = token.item()
            if index == self.eos_token_id:
                break
            tokens.append(index)
            embeddings = torch.cat((embeddings, self.embedding(token)), dim=1)
            mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)

        if synced_gpus:
            # FSDP forward counts must match across devices.
            while self.gen_forward_cnt < max_new_tokens + MAX_N_LATENT:
                decode()

        result = torch.tensor(tokens).view(1, -1)
        return (result, embeddings) if output_embedding else result
