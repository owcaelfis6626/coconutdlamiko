"""Delayed fare recall through one Coconut thought and the ordinary LM head."""

import argparse
import json
import string

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM

from attention_binding import FIRST_BIGRAM_MODES, TokenBinding, self_attentions
from coconut import Coconut


START, THOUGHT, END = 1, 2, 3
NAMES, FARES = 26, 8
WIDTH, BATCH, LOAD = 256, 128, 4
MODES = ("bigram_hadamard", "bigram_additive", "hadamard", "plain")


def tables(count, load, rng):
    names = torch.rand(count, NAMES, generator=rng).argsort(1)[:, :load]
    fares = torch.rand(count, FARES, generator=rng).argsort(1)[:, :load]
    return names, fares


def prompts(names, fares, query):
    # Disjoint token alphabets for names and fares. Only the name follows END.
    prefix = torch.stack((names + 4, fares + 4 + NAMES), -1).flatten(1)
    markers = names.new_tensor([START, THOUGHT, END]).expand(len(names), -1)
    return torch.cat((prefix, markers, query[:, None] + 4), 1)


def signatures(names, fares):
    return (names * FARES + fares).sort(1).values.tolist()


def training(steps, batch, device):
    names, fares = tables(steps * batch // LOAD, LOAD, torch.Generator().manual_seed(741903))
    seen = set(map(tuple, signatures(names, fares)))
    # Train every query on a table. A random joint code per pair provides
    # the same auxiliary state target for every architecture.
    codes = torch.randn(NAMES, FARES, WIDTH, generator=torch.Generator().manual_seed(243))
    target = codes[names, fares].sum(1)
    ids = prompts(names.repeat_interleave(LOAD, 0), fares.repeat_interleave(LOAD, 0), names.flatten())
    return ids.to(device), (fares.flatten() + 4 + NAMES).to(device), target.to(device), seen


def swaps(load, seen, device, count=2048):
    rng = torch.Generator().manual_seed(614211 + load)
    names, fares = tables(2 * count, load, rng)
    first, second = torch.rand(len(names), load, generator=rng).argsort(1)[:, :2].T
    rows = torch.arange(len(names))
    other = fares.clone()
    other[rows, first], other[rows, second] = fares[rows, second], fares[rows, first]
    # Exclude training tables even under a permutation of the input records.
    used = seen.copy()
    keep = []
    for i, (a, b) in enumerate(zip(signatures(names, fares), signatures(names, other), strict=True)):
        if tuple(a) in used or tuple(b) in used:
            continue
        used.update((tuple(a), tuple(b)))
        keep.append(i)
        if len(keep) == count:
            break
    if len(keep) != count:
        raise ValueError("Insufficient disjoint swap pairs")
    query = names[rows, first]
    ids = torch.stack([prompts(names, costs, query) for costs in (fares, other)], 1)
    labels = torch.stack([costs[rows, first] for costs in (fares, other)], 1) + 4 + NAMES
    return ids[keep].flatten(0, 1).to(device), labels[keep].to(device)


def forward(model, ids, off=False):
    mask = torch.ones_like(ids)
    positions = torch.arange(ids.size(1), device=ids.device).expand_as(ids)
    if off:
        return model._forward(ids, mask, None, positions, ablate_prefix=True)
    return model(ids, mask, None, positions)


@torch.no_grad()
def evaluate(model, panel, off=False):
    model.eval()
    ids, labels = panel
    # The answer is exactly one token. Take the unrestricted vocabulary argmax.
    result = [forward(model, x, off).logits[:, -1].argmax(-1) for x in ids.split(BATCH)]
    correct = torch.cat(result).view_as(labels).eq(labels)
    return dict(correct=correct.sum().item(), both=correct.all(1).sum().item(), pairs=len(labels))


def vocabulary(path, device):
    if not path:
        return torch.arange(40, device=device)
    tk = AutoTokenizer.from_pretrained(path, local_files_only=True)
    markers = ["<|start-latent|>", "<|latent|>", "<|end-latent|>"]
    tk.add_tokens(markers)
    tokens = [tk.eos_token_id, *tk.convert_tokens_to_ids(markers)]
    for symbol in string.ascii_uppercase + "01234567":
        token, = tk.encode(" " + symbol, add_special_tokens=False)
        tokens.append(token)
    if len(set(tokens)) != len(tokens):
        raise ValueError("Expected distinct single-token names, fares and markers")
    return torch.tensor(tokens, device=device)


def build(mode, path, tokens):
    if path:
        lm = GPTNeoXForCausalLM.from_pretrained(path, local_files_only=True, attn_implementation="sdpa").float()
        if lm.config.hidden_size != WIDTH or lm.config.vocab_size <= tokens.max().item():
            raise ValueError("Expected a Pythia-31M snapshot with spare vocabulary rows")
        # Match the special-token initialization in run.py.
        original = AutoTokenizer.from_pretrained(path, local_files_only=True).convert_tokens_to_ids("<<")
        with torch.no_grad():
            for emb in (lm.get_input_embeddings(), lm.get_output_embeddings()):
                emb.weight[tokens[1:4].cpu()] = emb.weight[original].clone()
    else:
        config = GPTNeoXConfig(vocab_size=40, hidden_size=WIDTH, intermediate_size=512,
                               num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=64,
                               bos_token_id=0, eos_token_id=0, attn_implementation="sdpa")
        lm = GPTNeoXForCausalLM(config)
    eos, start, thought, end = tokens[:4].tolist()
    return Coconut(lm, thought, start, end, eos, binding=mode, state_only=True).to(tokens.device)


def fit(mode, seed, data, args, tokens):
    ids, labels, targets, _ = data
    torch.manual_seed(seed)
    model = build(mode, args.pythia, tokens).train()
    base, extra = [], []
    for name, parameter in model.named_parameters():
        (extra if ".token_binding." in name else base).append(parameter)
    rates = (.0002, .002) if args.pythia else (.001, .005)
    opt = torch.optim.AdamW([dict(params=base, lr=rates[0]), dict(params=extra, lr=rates[1])], fused=ids.is_cuda)
    batch = args.batch
    inputs = tokens[ids].split(batch)
    answers = tokens[labels].split(batch)
    # Give the deeper model the same alignment target at the output of its
    # first attention, before the dense projection. Only capture the graph pass.
    first = []

    def observe(module, args):
        if args[0].size(1) == 2 * LOAD + 1:
            first.append(args[0][:, -1].float())

    hook = None
    if args.pythia and args.alignment:
        hook = self_attentions(model.base_causallm)[0].dense.register_forward_pre_hook(observe)
    try:
        for x, y, state in zip(inputs, answers, targets.split(batch // LOAD), strict=True):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
                output = forward(model, x)
                loss = F.cross_entropy(output.logits[:, -1].float(), y)
                if args.alignment:
                    target = state.repeat_interleave(LOAD, 0)
                    thought = output.inputs_embeds[:, -3].float()
                    loss = loss + args.alignment * (1 - F.cosine_similarity(thought, target).mean())
                    if hook is not None:
                        loss = loss + 2 * args.alignment * (1 - F.cosine_similarity(first.pop(), target).mean())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
    finally:
        if hook is not None:
            hook.remove()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    return model


@torch.inference_mode()
def benchmark(device, path, modes):
    """Measure either isolated attention or the full state-only Pythia pass."""
    from functools import partial
    from torch.utils.benchmark import Timer

    def measure(mode, queries, operation):
        timing = Timer("operation()", globals={"operation": operation}).blocked_autorange(min_run_time=1)
        peak = None
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            operation()
            peak = torch.cuda.max_memory_allocated() - before
        print(json.dumps(dict(mode=mode, queries=queries, median_us=timing.median * 1e6, peak_bytes=peak)))

    torch.manual_seed(4510)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if path:
        tokens = vocabulary(path, device)
        ids = tokens[swaps(8, set(), device, count=4)[0]]
        for mode in modes:
            model = build(mode, path, tokens).to(dtype).eval()
            for layer in self_attentions(model.base_causallm):
                if hasattr(layer, "token_binding"):
                    layer.token_binding.gate.fill_(.4)
            measure(mode, ids.size(1), partial(forward, model, ids))
        return
    for length in (128, 1):
        key, value = torch.randn(2, 8, 8, 128, 32, dtype=dtype, device=device)
        query = torch.randn(8, 8, length, 32, dtype=dtype, device=device)
        for mode in ("plain", "hadamard", "bigram_hadamard"):
            if mode == "plain":
                attention = F.scaled_dot_product_attention
            else:
                attention = TokenBinding(8, 32, mode).to(device=device, dtype=dtype).eval()
                attention.gate.fill_(.4)
            measure(mode, length, partial(attention, query, key, value, is_causal=length > 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="Time attention or, with --pythia, full recall")
    parser.add_argument("--pythia", help="Local Pythia-31M directory for full fine-tuning")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--alignment", type=float, default=5.)
    parser.add_argument("--seeds", nargs="+", type=int, default=[4510, 4511, 4512])
    parser.add_argument("--modes", nargs="+", choices=(*MODES, *FIRST_BIGRAM_MODES), default=MODES)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1 or args.batch % LOAD:
        parser.error("Use positive steps and a batch size divisible by four")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    print(json.dumps(dict(torch=torch.__version__, transformers=transformers.__version__,
                          device=torch.cuda.get_device_name() if device == "cuda" else device, **vars(args))))
    if args.benchmark:
        benchmark(device, args.pythia, args.modes)
        return
    tokens = vocabulary(args.pythia, device)
    data = training(args.steps, args.batch, device)
    tests = {}
    for load in (4, 8):
        ids, labels = swaps(load, data[-1], device)
        tests[load] = tokens[ids], tokens[labels]
    for seed in args.seeds:
        for mode in args.modes:
            model = fit(mode, seed, data, args, tokens)
            scores = {str(b): evaluate(model, panel) for b, panel in tests.items()}
            if mode != "plain":
                scores["4_prefix_off"] = evaluate(model, tests[4], off=True)
            print(json.dumps(dict(seed=seed, mode=mode, scores=scores)), flush=True)


if __name__ == "__main__":
    main()
