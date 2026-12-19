"""Answer-only learning with paired swaps and progressively larger tables."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers

from . import recall


def worlds(count, load, hops, rng):
    # The first and second alphabets occupy disjoint halves of A-Z.
    fares = torch.rand(count, recall.FARES, generator=rng).argsort(1)[:, :load]
    names = torch.rand(count, 13, generator=rng).argsort(1)[:, :load]
    middle = torch.rand(count, 13, generator=rng).argsort(1)[:, :load] + 13
    order = torch.rand(count, load, generator=rng).argsort(1)
    query_index = order[:, :1]
    partner = order[:, 1:2]
    query = names.gather(1, query_index).flatten()
    dest = middle if hops == 2 else fares
    swapped = dest.clone()
    if load > 1:
        swapped.scatter_(1, query_index, dest.gather(1, partner))
        swapped.scatter_(1, partner, dest.gather(1, query_index))
    else:
        partner = query_index
    rows, labels, signatures = [], [], []
    if hops == 2:
        second_order = torch.rand(count, load, generator=rng).argsort(1)
        suffix = recall.prompts(middle.gather(1, second_order), fares.gather(1, second_order), query)
    for assigned, answer in ((dest, query_index), (swapped, partner)):
        if hops == 2:
            prefix = torch.stack((names + 4, assigned + 4), -1).flatten(1)
            ids = torch.cat((prefix, suffix), 1)
        else:
            ids = recall.prompts(names, assigned, query)
        # Exclude overlapping tables even when presented in another order.
        first_edges = (names * 32 + assigned).sort(1).values
        if hops == 2:
            first_edges = torch.cat((first_edges, (middle * 8 + fares).sort(1).values), 1)
        signatures.append(list(map(tuple, first_edges.tolist())))
        rows.append(ids)
        labels.append(fares.gather(1, answer).flatten() + 4 + recall.NAMES)
    return torch.stack(rows, 1), torch.stack(labels, 1), signatures


def panel(hops):
    rng = torch.Generator().manual_seed(61390 + hops)
    ids, labels, reserved = [], [], set()
    while len(ids) < 1024:
        x, y, (a, b) = worlds(256, 4, hops, rng)
        for i, pair in enumerate(zip(a, b)):
            if reserved.isdisjoint(pair):
                ids.append(x[i])
                labels.append(y[i])
                reserved.update(pair)
                if len(ids) == 1024:
                    break
    return torch.cat(ids), torch.stack(labels), reserved


@torch.inference_mode()
def compose(model, tokens, test):
    """Use two held-out one-hop tables. Only the model selects the intermediate."""
    model.eval()
    ids, labels, _ = test
    first = ids.reshape(-1, 2, ids.size(-1))
    # Name the intermediate A-H when querying the second table. Select a
    # distinct held-out table containing both possible intermediates.
    candidates = first[:, 0, :8:2] - 4
    middle = labels - 4 - recall.NAMES
    rng = torch.Generator().manual_seed(93871)
    second_rows, expected = [], []
    for i, (left, right) in enumerate(middle.tolist()):
        eligible = (candidates == left).any(1) & (candidates == right).any(1)
        eligible[i] = False
        options = eligible.nonzero().flatten()
        idx = options[torch.randint(len(options), (), generator=rng)]
        second = first[idx, 0].clone()
        fares = dict(zip(second[:8:2].tolist(), second[1:8:2].tolist(), strict=True))
        second_rows.append(second)
        expected.append([fares[left + 4], fares[right + 4]])
    second = torch.stack(second_rows).repeat_interleave(2, 0)
    # Map an invalid first answer to EOS and count the chain as incorrect.
    answer_tokens = tokens[4 + recall.NAMES:4 + recall.NAMES + recall.FARES]
    matches = torch.cat([recall.forward(model, x).logits[:, -1].argmax(-1)
                         for x in tokens[ids].split(128)])[:, None] == answer_tokens
    valid = matches.any(1)
    query = matches.long().argmax(1) + 4
    valid &= (second[:, :8:2].to(tokens.device) == query[:, None]).any(1)
    prompts = tokens[second]
    prompts[:, -1] = torch.where(valid, tokens[query], tokens[0])
    prediction = torch.cat([recall.forward(model, x).logits[:, -1].argmax(-1) for x in prompts.split(128)])
    correct = (valid & prediction.eq(tokens[torch.tensor(expected)].flatten())).view(-1, 2)
    return dict(correct=correct.sum().item(), both=correct.all(1).sum().item(), pairs=len(correct))


def slot_loss(state, query, fare):
    normalized = F.layer_norm(state.float(), (state.size(-1),))
    slots = normalized.reshape(len(fare), -1, recall.FARES)
    rows = torch.arange(len(fare), device=state.device)
    return F.cross_entropy(slots[rows, query], fare)


def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokens = recall.vocabulary(args.pythia, device)
    tests = {h: panel(h) for h in (1, 2)}
    print(json.dumps(dict(torch=torch.__version__, transformers=transformers.__version__,
                          device=torch.cuda.get_device_name() if device == 'cuda' else device, **vars(args))), flush=True)
    for mode in args.modes:
        torch.manual_seed(args.seed)
        rng = torch.Generator().manual_seed(82375)
        model = recall.build(mode, args.pythia, tokens)
        groups = [[], []]
        for name, p in model.named_parameters():
            groups[int('.token_binding.' in name)].append(p)
        opt = torch.optim.AdamW([dict(params=groups[0], lr=.0002), dict(params=groups[1], lr=.002)],
                                fused=device == 'cuda')
        for hops in ((1,) if args.one_hop_only else (1, 2)):
            for load in ((4, 4, 4) if args.flat else (1, 2, 4)):
                model.train()
                first_output = []

                def observe(module, inputs):
                    if not first_output:
                        first_output.append(inputs[0][:, -1])

                hook = None
                if args.slots and hops == 1:
                    attention = recall.self_attentions(model.base_causallm)[0]
                    hook = attention.dense.register_forward_pre_hook(observe)
                for _ in range(args.steps):
                    x, y, (a, b) = worlds(40, load, hops, rng)
                    keep = [i for i, pair in enumerate(zip(a, b)) if tests[hops][2].isdisjoint(pair)][:32]
                    if len(keep) != 32:
                        raise ValueError('Insufficient distinct training tables')
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                        prompts = x[keep].flatten(0, 1)
                        output = recall.forward(model, tokens[prompts])
                        logits = output.logits[:, -1]
                        answers = tokens[y[keep].flatten()]
                        loss = F.cross_entropy(logits.float(), answers)
                        if args.slots:
                            # Train only the eight coordinates addressed by the delayed query.
                            # The ordinary LM head still provides every evaluation prediction.
                            query = (prompts[:, -1] - 4).to(device)
                            fare = (y[keep].flatten() - 4 - recall.NAMES).to(device)
                            states = [output.inputs_embeds[:, -3]]
                            if hook is not None:
                                states.append(first_output.pop())
                            for state in states:
                                loss = loss + 5 * slot_loss(state, query, fare)
                        if args.pair_loss and load > 1:
                            # Cancel logits common to both worlds and classify the signed difference.
                            difference = logits[::2].float() - logits[1::2].float()
                            loss = loss + .5 * (F.cross_entropy(difference, answers[::2])
                                                + F.cross_entropy(-difference, answers[1::2]))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    opt.step()
                if hook is not None:
                    hook.remove()
            x, y, _ = tests[hops]
            test = tokens[x], tokens[y]
            on = recall.evaluate(model, test)
            off = recall.evaluate(model, test, True) if mode != 'plain' else on
            record = dict(mode=mode, seed=args.seed, hops=hops, scores=on, prefix_off=off)
            if hops == 1:
                record["composed"] = compose(model, tokens, tests[1])
                if args.save_one_hop and mode == "first_bigram_hadamard":
                    with Path(args.save_one_hop).open("xb") as checkpoint:
                        torch.save(model.state_dict(), checkpoint)
            print(json.dumps(record), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pythia', required=True)
    parser.add_argument('--steps', type=int, default=400, help='Updates at each load for each task')
    parser.add_argument('--save-one-hop', help='Save the first-layer Hadamard state dict after one-hop training')
    parser.add_argument('--one-hop-only', action='store_true', help='Stop after testing zero-shot composition')
    parser.add_argument('--slots', action='store_true', help='Apply answer loss to query-indexed state coordinates')
    parser.add_argument('--pair-loss', action='store_true', help='Predict both labels from the logit difference')
    parser.add_argument('--flat', action='store_true', help='Use four entries throughout at the same budget')
    parser.add_argument('--seed', type=int, default=4513)
    parser.add_argument('--modes', nargs='+', default=['first_bigram_hadamard', 'first_bigram_additive', 'plain'])
    run(parser.parse_args())
