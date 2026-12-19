import copy
import unittest
from unittest.mock import Mock

import torch
from torch.nn import functional as F
from transformers import (GPT2Config, GPT2LMHeadModel, GPTNeoXConfig, GPTNeoXForCausalLM,
                          LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM)

from attention_binding import TokenBinding, install_token_binding, self_attentions
from coconut import Coconut
from experiments.attention import recall, state_only


def tiny_models():
    shared = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, max_position_embeddings=32, attn_implementation="sdpa")
    yield GPTNeoXForCausalLM(GPTNeoXConfig(**shared))
    yield GPT2LMHeadModel(GPT2Config(vocab_size=64, n_embd=32, n_head=4, n_layer=2, n_positions=32,
                                    attn_implementation="sdpa"))
    yield Qwen2ForCausalLM(Qwen2Config(num_key_value_heads=2, **shared))
    yield LlamaForCausalLM(LlamaConfig(num_key_value_heads=2, **shared))


def open_gates(model):
    with torch.no_grad():
        for layer in self_attentions(model):
            layer.token_binding.gate.fill_(.7)


class TokenKernel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13027)

    def test_bigram_binds_fares_to_preceding_names_before_pooling(self):
        core = TokenBinding(1, 4, "bigram_hadamard").double()
        with torch.no_grad():
            core.roles.zero_()
            core.roles[0, :2, :2] = torch.eye(2)
            core.roles[0, 2:, 4:6] = torch.tensor([[1., 1.], [3., 3.]])
            core.roles.div_(12 ** .5)
            core.gate.fill_(40)
        # A, 1, B, 3, read-both. The same multiset has two different assignments.
        values = torch.eye(4, dtype=torch.double)
        sequence = torch.cat((values[[0, 2, 1, 3]], values[:2].sum(0, keepdim=True)))
        v = torch.stack((sequence, sequence[[0, 3, 2, 1, 4]]))[:, None]
        q = torch.zeros_like(v[:, :, -1:])
        output, _ = core(q, torch.zeros_like(v), v)
        writes = ((output - v.mean(2, keepdim=True)) * 5 * 2 ** .5)[:, 0, 0, :2]
        torch.testing.assert_close(writes, torch.tensor([[5., 7.], [7., 5.]], dtype=v.dtype))
        core.mode = "bigram_additive"
        control, _ = core(q, torch.zeros_like(v), v)
        torch.testing.assert_close(control[0], control[1])

    def test_bigram_matches_explicit_masked_writes_and_gradients(self):
        for mode in ("bigram_hadamard", "bigram_additive"):
            core = TokenBinding(4, 8, mode).double()
            with torch.no_grad():
                core.gate.fill_(.35)
            q = torch.randn(2, 4, 3, 8, dtype=torch.double, requires_grad=True)
            k, v = [torch.randn(2, 2, 5, 8, dtype=torch.double, requires_grad=True) for _ in range(2)]
            valid = torch.ones(2, 1, 3, 5, dtype=torch.bool).tril(2)
            valid[0, :, 0] = False
            valid[0, :, 1, 3] = False
            valid[1, :, :, 1] = False
            actual, weights = core(q, k, v, valid, enable_gqa=True)
            full = v.repeat_interleave(2, 1)
            address, payload = ((F.normalize(full, dim=-1) * 24 ** .5) @ core.roles).chunk(2, -1)
            previous = address[:, :, None, :-1]
            current = payload[:, :, None, 1:]
            pair = previous * current if mode == "bigram_hadamard" else previous + current
            pair = pair * valid[..., :-1, None]
            read = address[:, :, 2:] * valid.diagonal(2, -2, -1).unsqueeze(-1)
            raw = payload.unsqueeze(2) + F.pad(pair, (0, 0, 1, 0))
            written = full.unsqueeze(2) + core.gate.tanh().unsqueeze(2) * read.unsqueeze(3) * raw
            expected = (written * weights[..., None]).sum(3)
            torch.testing.assert_close(actual, expected)
            inputs = (q, k, v, core.gate, core.roles)
            grads = torch.autograd.grad(actual.square().sum(), inputs, retain_graph=True)
            ref = torch.autograd.grad(expected.square().sum(), inputs)
            for got, want in zip(grads, ref, strict=True):
                torch.testing.assert_close(got, want, atol=1e-11, rtol=1e-11)
            self.assertEqual(grads[2][1, :, 1].count_nonzero(), 0)
            bias = torch.zeros_like(valid, dtype=v.dtype).masked_fill(~valid, -torch.inf)
            torch.testing.assert_close(core(q, k, v, bias, enable_gqa=True)[0], actual)
            causal = core(q, k, v, is_causal=True, enable_gqa=True)[0]
            torch.testing.assert_close(causal, core(q, k[:, :, :3], v[:, :, :3],
                                                    is_causal=True, enable_gqa=True)[0])

    def test_two_simultaneous_routes_before_sum_and_cost_swap(self):
        d = 8
        walsh = torch.tensor([[(-1.) ** (i & j).bit_count() for j in range(d)] for i in range(d)])
        src, dst, tag = walsh[[1, 2]], walsh[[4, 5]], walsh[[2, 3]]
        before = TokenBinding(1, d)
        after = TokenBinding(1, d, "post_hadamard")
        with torch.no_grad():
            before.roles[0].copy_(tag.T @ torch.cat([src, dst], 1) / d)
            before.gate.fill_(40)
            after.load_state_dict(before.state_dict())
        h = (2 * src[0] + 6 * src[1]).view(1, 1, 1, d)
        k = torch.zeros(1, 1, 2, d)
        old = (tag + torch.tensor([[3.], [1.]])).view(1, 1, 2, d)
        new = (tag + torch.tensor([[1.], [3.]])).view(1, 1, 2, d)
        torch.testing.assert_close(old.sum(2), new.sum(2))
        for value, expected in ((old, [5., 7.]), (new, [3., 9.])):
            result, _ = before(h, k, value)
            decoded = 2 * (result[0, 0, 0] * dst).mean(-1)
            torch.testing.assert_close(decoded, torch.tensor(expected), rtol=0, atol=0)
        torch.testing.assert_close(after(h, k, old)[0], after(h, k, new)[0], rtol=0, atol=0)

    def test_matches_materialized_per_token_definition_and_its_gradient(self):
        for mode in ("hadamard", "additive"):
            module = TokenBinding(3, 8, mode).double()
            with torch.no_grad():
                module.gate.fill_(.4)
            q = torch.randn(2, 3, 4, 8, dtype=torch.float64, requires_grad=True)
            v = torch.randn(2, 3, 6, 8, dtype=torch.float64, requires_grad=True)
            k = torch.randn_like(v, requires_grad=True)
            valid = torch.ones(4, 6, dtype=torch.bool).tril(2)
            result, prob = module(q, k, v, valid)
            a, b = [x.unsqueeze(2) for x in module.addresses(v)]
            x, y = q.unsqueeze(3), v.unsqueeze(2)
            if mode == "hadamard":
                raw = b * (y + (x * a).mean(-1, keepdim=True))
            else:
                raw = y + b + (x - a).mean(-1, keepdim=True)
            written = y + module.gate.tanh().unsqueeze(2) * (raw - y)
            expected = (written * prob[..., None]).sum(3)
            torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)
            inputs = (q, k, v, module.roles, module.gate)
            actual_grads = torch.autograd.grad(result.square().sum(), inputs, retain_graph=True)
            oracle_grads = torch.autograd.grad(expected.square().sum(), inputs)
            for actual, oracle in zip(actual_grads, oracle_grads, strict=True):
                torch.testing.assert_close(actual, oracle, atol=1e-11, rtol=1e-11)

    def test_masking_and_zero_gate_match_native_grouped_attention(self):
        core = TokenBinding(4, 8)
        q = torch.randn(2, 4, 5, 8)
        k, v = torch.randn(2, 2, 2, 5, 8)
        mask = torch.ones(2, 1, 5, 5, dtype=torch.bool).tril()
        mask[0, :, :, :2] = False
        expected = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1),
                                                   v.repeat_interleave(2, 1), mask)
        actual, weights = core(q, k, v, mask, enable_gqa=True)
        torch.testing.assert_close(expected, actual, atol=2e-6, rtol=1e-5)
        self.assertEqual(torch.count_nonzero(weights[0, :, :, :2]), 0)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(core.gate.grad).all())
        self.assertGreater(float(core.gate.grad.abs().max()), 0)
        self.assertEqual(torch.count_nonzero(core.roles.grad), 0)
        with torch.no_grad():
            core.gate.fill_(.5)
            first = core(q, k, v, mask, enable_gqa=True)[0]
            v[0, :, :2] *= 100
            torch.testing.assert_close(first, core(q, k, v, mask, enable_gqa=True)[0])
            self.assertTrue(torch.isfinite(first).all())
            self.assertEqual(torch.count_nonzero(first[0, :, :2]), 0)
            for mode in ("additive", "post_hadamard", "write_only"):
                core.mode = mode
                result, _ = core(q, k, v, mask, enable_gqa=True)
                self.assertEqual(torch.count_nonzero(result[0, :, :2]), 0)


class NativeAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1871)
        self.ids = torch.tensor([[3, 6, 8, 28, 29, 29, 30, 11, 12], [0, 4, 9, 28, 29, 29, 30, 13, 14]])
        self.mask = self.ids.ne(0).long()
        self.pos = (self.mask.cumsum(1) - 1).clamp_min(0)

    def test_first_bigram_uses_only_the_first_attention_and_checks_placement_on_load(self):
        lm = next(tiny_models())
        first, second = self_attentions(lm)
        backend = second.config._attn_implementation
        net = Coconut(lm, 29, 28, 30, -1, binding="first_bigram_hadamard",
                      state_only=True, hadamard_usage_weight=1.)
        self.assertEqual(first.token_binding.mode, "bigram_hadamard")
        self.assertFalse(hasattr(second, "token_binding"))
        self.assertEqual(second.config._attn_implementation, backend)
        with torch.no_grad():
            first.token_binding.gate.fill_(.7)
        out = net(self.ids, self.mask, self.ids, self.pos)
        out.loss.backward()
        self.assertGreater(first.token_binding.roles.grad.abs().max().item(), 0.)
        self.assertGreater(second.dense.weight.grad.abs().max().item(), 0.)
        for mode in ("bigram_hadamard", "first_bigram_additive"):
            other = Coconut(next(tiny_models()), 29, 28, 30, -1, binding=mode)
            with self.assertRaisesRegex(ValueError, "different token"):
                other.load_state_dict(net.state_dict(), strict=False)

    @torch.no_grad()
    def test_bigram_zero_gate_and_cached_thoughts_match_full_attention(self):
        for lm in tiny_models():
            with self.subTest(model=lm.config.model_type):
                lm.eval()
                inputs = dict(attention_mask=self.mask, position_ids=self.pos)
                stock = lm(input_ids=self.ids, **inputs).logits
                net = Coconut(lm, 29, 28, 30, -1, binding="bigram_hadamard").eval()
                visible = self.mask.bool()
                torch.testing.assert_close(lm(input_ids=self.ids, **inputs).logits[visible],
                                           stock[visible], atol=1e-5, rtol=1e-5)
                open_gates(lm)
                out = net(self.ids, self.mask, None, self.pos)
                full = lm(inputs_embeds=out.inputs_embeds, use_cache=False, **inputs).logits
                torch.testing.assert_close(out.logits[visible], full[visible], atol=2e-5, rtol=1e-4)
                changed = self.ids.clone()
                changed[:, 7:] = self.ids.flip(0)[:, 7:]
                other = net(changed, self.mask, None, self.pos)
                torch.testing.assert_close(out.inputs_embeds[:, 4:6], other.inputs_embeds[:, 4:6])
                net.state_only = True
                prediction = net(self.ids[1:], self.mask[1:], None, self.pos[1:])
                generated = net.generate(self.ids[1:], self.mask[1:], max_new_tokens=2)
                self.assertEqual(generated[0, 9], prediction.logits[0, -1].argmax().item())

    def test_usage_penalty_compares_the_same_dropout_and_only_ablates_thoughts(self):
        config = GPTNeoXConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                               num_hidden_layers=2, num_attention_heads=4,
                               attention_dropout=.2, hidden_dropout=.2,
                               attn_implementation="sdpa")
        lm = GPTNeoXForCausalLM(config)
        net = Coconut(lm, 29, 28, 30, 0, binding="hadamard", state_only=True,
                      hadamard_usage_weight=2., hadamard_usage_margin=.1)
        labels = self.ids.clone()
        labels[:, :-2] = -100
        labels[1, -2] = -100
        args = (self.ids, self.mask, labels, self.pos)
        layer = self_attentions(lm)[0].token_binding
        rng = torch.get_rng_state()
        out = net(*args)
        after = torch.get_rng_state()
        torch.set_rng_state(rng)
        ref = net._forward(*args)
        torch.testing.assert_close(out.logits, ref.logits)
        torch.testing.assert_close(out.loss, ref.loss + .2)
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        gradient, = torch.autograd.grad(out.loss - ref.loss, layer.gate)
        self.assertGreater(gradient.abs().sum().item(), 0.)

        open_gates(lm)
        calls = []
        hook = layer.register_forward_pre_hook(
            lambda module, inputs: calls.append("mix" in vars(module))
        )
        try:
            out = net(*args)
            self.assertEqual(calls, [True, True, False, False, False, False])
            out.loss.backward()
            self.assertGreater(layer.roles.grad.abs().sum().item(), 0.)
            calls.clear()
            net.eval()(*args)
            self.assertEqual(calls, [False, False, False])
        finally:
            hook.remove()

    def test_real_attention_is_called_before_reduction_and_prefix_is_causal(self):
        for lm in tiny_models():
            with self.subTest(model=lm.config.model_type):
                lm.eval()
                inputs = dict(input_ids=self.ids, attention_mask=self.mask, position_ids=self.pos)
                native = lm(**inputs).logits.detach()
                original_backend = lm.config._attn_implementation
                model = Coconut(lm, 29, 28, 30, 0, binding="hadamard").eval()
                self.assertIsNone(model.binding)
                self.assertEqual(lm.config._attn_implementation, original_backend)
                layers = self_attentions(lm)
                self.assertEqual(len(layers), 2)
                with self.assertRaises(ValueError):
                    install_token_binding(lm)
                actual = lm(**inputs).logits
                torch.testing.assert_close(actual[self.mask.bool()], native[self.mask.bool()], atol=1e-5, rtol=1e-5)
                open_gates(lm)
                calls = []
                hook = layers[0].token_binding.register_forward_pre_hook(
                    lambda mod, args, kw: calls.append((kw.get("query", args[0] if args else None).shape[2],
                                                       kw.get("value", args[2] if args else None).shape[2])),
                    with_kwargs=True)
                result = model(**inputs, labels=self.ids)
                hook.remove()
                self.assertEqual(calls, [(4, 4), (1, 5), (4, 9)])
                result.loss.backward()
                for layer in layers:
                    grad = layer.token_binding.roles.grad
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.abs().max().item(), 0)
                with torch.no_grad():
                    # Changing only the delayed question cannot change either thought.
                    altered = self.ids.clone()
                    altered[:, 7:] = self.ids.flip(0)[:, 7:]
                    contrast = model(altered, self.mask, altered, self.pos)
                    torch.testing.assert_close(result.inputs_embeds[:, 4:6], contrast.inputs_embeds[:, 4:6])
                    full = lm(inputs_embeds=result.inputs_embeds, attention_mask=self.mask,
                              position_ids=self.pos, use_cache=False).logits
                    torch.testing.assert_close(result.logits[self.mask.bool()], full[self.mask.bool()],
                                               atol=2e-5, rtol=1e-4)
                    self.assertFalse(torch.allclose(lm(**inputs).logits, native))
                    self.assertFalse(model.training)
                    model.train()
                    self.assertTrue(layers[0].token_binding.training)

    def test_state_only_uses_a_fresh_query_context_throughout_generation(self):
        for lm in tiny_models():
            with self.subTest(model=lm.config.model_type):
                net = Coconut(lm, 29, 28, 30, -1, binding="hadamard", state_only=True).eval()
                open_gates(lm)
                out = net(self.ids, self.mask, self.ids, self.pos)
                self.assertEqual(out.logits.shape[1], 4)
                tail = out.inputs_embeds[:, 5:]
                reference = lm(inputs_embeds=tail, use_cache=False).logits
                torch.testing.assert_close(out.logits, reference, atol=1e-5, rtol=1e-4)
                expected = F.cross_entropy(reference[:, :-1].flatten(0, 1), self.ids[:, 6:].flatten())
                torch.testing.assert_close(out.loss, expected)
                out.loss.backward()
                self.assertGreater(float(self_attentions(lm)[0].token_binding.roles.grad.abs().max()), 0)
                # The answer loss still reaches the graph through the two recurrent passes.
                self.assertGreater(float(net.embedding.weight.grad[3].abs().sum()), 0)
                observed = []
                def inspect(module, args, kwargs):
                    observed.append((kwargs["inputs_embeds"].shape[1], kwargs.get("past_key_values"),
                                     kwargs["position_ids"][0, 0].item()))
                hook = lm.register_forward_pre_hook(inspect, with_kwargs=True)
                with torch.no_grad():
                    sampled = net.generate(self.ids[1:], self.mask[1:], max_new_tokens=3)
                hook.remove()
                self.assertEqual(observed, [(4, None, 0), (5, None, 0), (6, None, 0)])
                self.assertEqual(sampled[0, 9], reference[1, -1].argmax().item())
                self.assertEqual(net.gen_forward_cnt, 5)
                with self.assertRaisesRegex(ValueError, "aligned"):
                    net(self.ids[:, :4], self.mask[:, :4], None, self.pos[:, :4])
                partial = self.ids.clone()
                partial[0, 5] = 8
                with self.assertRaisesRegex(ValueError, "aligned"):
                    net(partial, self.mask, None, self.pos)

    def test_old_step_binding_requires_explicit_mode_and_models_are_independent(self):
        base = next(tiny_models()).eval()
        original = copy.deepcopy(base)
        legacy = Coconut(original, 29, 28, 30, 0, binding="step_hadamard")
        self.assertIsNotNone(legacy.binding)
        self.assertFalse(hasattr(self_attentions(original)[0], "token_binding"))
        bound = Coconut(base, 29, 28, 30, 0, binding="hadamard")
        with self.assertRaisesRegex(ValueError, "step_hadamard"):
            bound.load_state_dict(legacy.state_dict(), strict=False)
        with self.assertRaisesRegex(ValueError, "different token"):
            legacy.load_state_dict(bound.state_dict(), strict=False)
        clone = copy.deepcopy(bound)
        clone.load_state_dict(bound.state_dict())
        self.assertFalse(hasattr(self_attentions(original)[0], "token_binding"))
        open_gates(clone.base_causallm)
        self.assertNotEqual(float(self_attentions(clone.base_causallm)[0].token_binding.gate.detach().sum()), 0.)
        self.assertEqual(float(self_attentions(base)[0].token_binding.gate.detach().sum()), 0.)
        with self.assertRaises(ValueError):
            Coconut(original, 29, 28, 30, 0, binding="bogus")

    def test_keyed_coconut_aligns_inputs_with_cache_and_fresh_generation(self):
        for mode, fresh in (("hadamard_keyed", True), ("additive_keyed", False)):
            lm = next(tiny_models())
            net = Coconut(lm, 29, 28, 30, -1, binding=mode, state_only=fresh).eval()
            open_gates(lm)
            layer = self_attentions(lm)[0].token_binding
            sources = []

            def observe(binding, inputs, kwargs):
                source, = binding.identities
                value = kwargs["value"] if "value" in kwargs else inputs[2]
                self.assertEqual(source.shape[1], value.shape[2])
                sources.append(source.detach())

            hook = layer.register_forward_pre_hook(observe, with_kwargs=True)
            try:
                out = net(self.ids, self.mask, self.ids, self.pos)
                out.loss.backward()
                for block in self_attentions(lm):
                    self.assertGreater(block.token_binding.roles_k.grad.abs().max().item(), 0)
                    self.assertFalse(block.token_binding.identities)
                for seen, expected in zip(sources, (out.inputs_embeds[:, :4], out.inputs_embeds[:, :5],
                                                    out.inputs_embeds[:, 5 if fresh else 0:]), strict=True):
                    torch.testing.assert_close(seen, expected)
                sources.clear()
                with torch.no_grad():
                    net.generate(self.ids[1:], self.mask[1:], max_new_tokens=2)
                self.assertEqual([x.shape[1] for x in sources], [4, 5, 4, 5] if fresh else [4, 5, 9, 10])
                self.assertFalse(layer.identities)
            finally:
                hook.remove()

    def test_state_only_trial_generates_after_two_thoughts_without_answer_tokens(self):
        tokenizer = Mock(eos_token_id=0)
        tokenizer.encode.side_effect = [[5, 6], [7, 8], [9, 10]]
        tokenizer.decode.side_effect = lambda ids, **kwargs: str(ids)
        rows = state_only.rows("data/weighted_paths/b4/val.json", 1, 99, tokenizer, [28, 29, 30])
        prefix = torch.tensor([[5, 6, 28, 29, 29, 30, 7, 8]])
        x, mask, labels, _ = state_only.pack(rows, "cpu", tokenizer, 0)
        self.assertEqual(x.tolist(), [prefix[0].tolist() + [9, 10, 0]])
        self.assertTrue(mask.all())
        self.assertEqual(labels.tolist(), [[-100] * 8 + [9, 10, 0]])
        net = Mock()
        net.generate.return_value = x[:, :-1]
        score = state_only.evaluate(net, rows, "cpu", tokenizer)
        self.assertEqual(score[rows[0]["case"]], [1, 1])
        torch.testing.assert_close(net.generate.call_args.args[0], prefix)

    def test_recall_pairs_swap_the_queried_fare_and_exclude_training_tables(self):
        _, _, _, seen = recall.training(2, 8, "cpu")
        ids, labels = recall.swaps(4, seen, "cpu", count=16)
        names = ids[:, :8:2] - 4
        fares = ids[:, 1:8:2] - 4 - recall.NAMES
        self.assertEqual(len(set(map(tuple, recall.signatures(names, fares))) - seen), len(ids))
        torch.testing.assert_close(ids[::2, 8:], ids[1::2, 8:])
        torch.testing.assert_close(names[::2], names[1::2])
        torch.testing.assert_close(fares[::2].sort(1).values, fares[1::2].sort(1).values)
        self.assertTrue((labels[:, 0] != labels[:, 1]).all())
        query = ids[:, -1:] - 4
        torch.testing.assert_close(fares[names == query] + 4 + recall.NAMES, labels.flatten())

    def test_keyed_addresses_follow_token_identity(self):
        d, heads = 16, 2
        module = TokenBinding(heads, d, "hadamard_keyed", d_model=4 * d, identities=[])
        with torch.no_grad():
            module.gate.fill_(.6)
        base = torch.randn(4, 4 * d)
        ident = torch.stack((base[[0, 1, 0, 1, 2]], base[[3, 2, 3, 2, 1]]))
        stream = [ident]
        module.identities = stream
        value = torch.randn(2, heads, 5, d)
        query = torch.randn(2, heads, 2, d)
        weights = torch.ones(2, heads, 2, 5, d).softmax(-1)
        src, dst = module.keyed_addresses(value)
        # Same token id, different positions and different value vectors:
        # the address must be identical.
        self.assertTrue(torch.equal(src[0, :, 0], src[0, :, 2]))
        self.assertTrue(torch.equal(src[0, :, 1], src[0, :, 3]))
        self.assertFalse(torch.equal(src[0, :, 0], src[0, :, 1]))
        # Without a stream the addresses fall back to value addressing.
        module.identities = []
        module.mode = "hadamard"
        plain, _ = module.addresses(value)
        module.mode = "hadamard_keyed"
        fallback, _ = module.addresses(value)
        torch.testing.assert_close(fallback, plain)
        # A misaligned stream is ignored rather than crashing the forward.
        module.identities = [ident[:, :3]]
        out, _ = module(query, torch.randn(2, heads, 5, d), value)
        self.assertTrue(torch.isfinite(out).all())
        # The additive keyed control routes through the additive update.
        module.mode = "additive_keyed"
        module.identities = stream
        result, _ = module(query, torch.randn(2, heads, 5, d), value)
        self.assertTrue(torch.isfinite(result).all())
        # Gradients reach the keyed projection and the identity embedding.
        ident.requires_grad_(True)
        value.requires_grad_(True)
        out, _ = module(query, torch.randn(2, heads, 5, d), value)
        out.square().sum().backward()
        self.assertIsNotNone(module.roles_k.grad)
        self.assertGreater(float(module.roles_k.grad.abs().sum()), 0)
        self.assertGreater(float(ident.grad.abs().sum()), 0)
        # Backward through the straight-through sign uses soft values.
        self.assertGreater(float(ident.grad.norm()), 0)


if __name__ == "__main__":
    unittest.main()
