"""Evaluate which of two named registers the learned controller writes."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..weighted_paths.pilot import REVISIONS
from .benchmark import HORIZONS, WIDTH, codes
from .certified import reconstruct_amp, run
from .language import (
    KEYS, ROUNDS, PointerReader, actions_split, autocast, command_loss,
    language_streams, numeral_spans, packed_pair_accuracy, read_fields,
)


ALIASES = (
    "Athens Brno Tallinn Vilnius Kobe Nagoya Manila Jakarta Hanoi Bangkok Basel Geneva "
    "Bristol Glasgow Berlin Hamburg Nairobi Kigali Rabat Amman Tampa Phoenix "
    "Siena Olbia Taranto Parma Bergen Tromso Sapporo Osaka Recife Manaus"
).split()
DELTAS = (1, 2, 5, 9)
TRAIN_FORMS = (
    "Scale the old value of {target} by {a} and add {b}. Leave {foil} unchanged.",
    "Leave {foil} as it is. Set {target} to {b} plus its old value times {a}.",
    "Keep {foil} fixed. For {target}, take {a} times its current value and add {b}.",
    "To {target}, apply an offset of {b} after a multiplier of {a}. Keep {foil} fixed.",
)
TEST_FORMS = (
    "Take {a} times the current value and add {b}. Apply that rule to {target}; leave {foil} alone.",
    "The rule is to add {b} to {a} times the old value. Preserve {foil}. Use the rule on {target}.",
    "Unlike {foil}, which stays fixed, {target} gets its old value times {a} plus {b}.",
    "Compute {b} plus {a} times the contents of {target}. The value at {foil} stays untouched.",
)


def heldout_pair(first, second):
    slot_count = len(KEYS)
    difference = abs(int(first) - int(second))
    return min(difference, slot_count - difference) in DELTAS


def training_pairs(triples):
    rng = np.random.default_rng(20261216)
    foils = []
    for key in triples[:, 0]:
        eligible = [other for other in range(len(KEYS))
                    if other != key and not heldout_pair(key, other)]
        foils.append(rng.choice(eligible))
    return np.asarray(foils)


def evaluation_pairs(triples):
    """Both the original and swapped full action are out of training."""
    rng = np.random.default_rng(20261217)
    available = {tuple(action) for action in triples}
    actions, foils = [], []
    for key, a, b in triples:
        # Keep one orientation of each pair before constructing both text worlds.
        eligible = [other for other in range(key + 1, len(KEYS))
                    if heldout_pair(key, other) and (other, a, b) in available]
        if eligible and (a != 0 or b != 0):
            actions.append((key, a, b))
            foils.append(rng.choice(eligible))
    return np.asarray(actions), np.asarray(foils)


def render(triples, foils, names, forms):
    return [form.format(target=names[key], foil=names[foil], a=a+1, b=b)
            for form in forms for (key, a, b), foil in zip(triples, foils)]


def candidate_mentions(text, lookup, pattern, masked):
    matches = list(pattern.finditer(text))
    if len(matches) != 2 or matches[0][0] == matches[1][0]:
        raise ValueError(f"Expected two distinct register mentions in {text!r}")
    ids = [lookup[m[0]] for m in matches]
    if not masked:
        return text, [m.start() for m in matches], ids
    parts, starts = [], []
    offset = previous = 0
    for match in matches:
        prefix = text[previous:match.start()]
        parts += [prefix, "register"]
        offset += len(prefix)
        starts.append(offset)
        offset += len("register")
        previous = match.end()
    parts.append(text[previous:])
    return "".join(parts), starts, ids


def encode(tokenizer, texts, names, device, masked):
    lookup = {name: idx for idx, name in enumerate(names)}
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b")
    texts, starts, keys = zip(*(candidate_mentions(text, lookup, pattern, masked) for text in texts))
    batch = tokenizer(texts, padding=True, return_offsets_mapping=True, return_tensors="pt")
    offsets = batch.offset_mapping.numpy()
    numerals, values = numeral_spans(texts, offsets)
    key_positions = [
        [next(i for i, (start, end) in enumerate(row) if start <= pos < end) for pos in char_positions]
        for char_positions, row in zip(starts, offsets)
    ]
    inputs = (batch.input_ids, batch.attention_mask, torch.as_tensor(numerals),
              torch.as_tensor(key_positions))
    return tuple(tensor.to(device) for tensor in inputs), torch.as_tensor(values, device=device), torch.as_tensor(keys, device=device)


class AddressReader(PointerReader):
    def __init__(self, encoder):
        super().__init__(encoder)
        width = encoder.config.hidden_size
        self.key = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, tokens, mask, numeral_positions, key_positions):
        states = self.encoder(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
        rows = torch.arange(len(tokens), device=tokens.device)
        end = mask.sum(1) - 1
        context = states[rows, end, :][:, None]

        def at(positions, head):
            mention = states[rows[:, None], positions]
            after = states[rows[:, None], torch.minimum(positions + 2, end[:, None])]
            return head(torch.cat((mention, after, context.expand_as(mention)), dim=-1)).squeeze(-1).float()

        return [at(key_positions, self.key), at(numeral_positions, self.role)]


def interpret(logits, values, keys):
    actions = read_fields(logits, values)
    actions[:, 0] = keys[torch.arange(len(actions), device=actions.device), actions[:, 0]]
    return actions


def train(model, tokenizer, triples, epochs, device, masked):
    labels = torch.as_tensor(np.tile(triples, (len(TRAIN_FORMS), 1)), device=device)
    texts = render(triples, training_pairs(triples), KEYS, TRAIN_FORMS)
    inputs, values, keys = encode(tokenizer, texts, KEYS, device, masked)
    local = labels.clone()
    local[:, 0] = keys[:, 0].ne(labels[:, 0])
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 0.00025},
        {"params": list(model.key.parameters()) + list(model.role.parameters()), "lr": 0.001},
    ], fused=device == "cuda")
    for epoch in range(epochs):
        model.train()
        hit = 0
        for batch in torch.randperm(len(labels), device=device).split(128):
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                logits = model(*(field[batch] for field in inputs))
                loss = command_loss(logits, local[batch], values[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            hit += interpret(logits, values[batch], keys[batch]).eq(labels[batch]).all(1).sum().item()
        print("address", epoch + 1, hit, len(labels), flush=True)
    return len(texts), int(inputs[1].sum().item())


@torch.no_grad()
def predict(model, tokenizer, triples, foils, names, device, masked):
    model.eval()
    texts = render(triples, foils, names, TEST_FORMS)
    inputs, values, keys = encode(tokenizer, texts, names, device, masked)
    pred, mention_order = [], []
    for offset in range(0, len(texts), 128):
        batch = slice(offset, offset+128)
        with autocast(device):
            logits = model(*(field[batch] for field in inputs))
        pred.append(interpret(logits, values[batch], keys[batch]).cpu().numpy())
        mention_order.append(keys[batch].cpu().numpy())
    return tuple(np.concatenate(seq).reshape(len(TEST_FORMS), len(triples), -1)
                 for seq in (pred, mention_order))


def paired_metrics(triples, swapped, predictions, opposite, mention_order):
    first = predictions == triples
    second = opposite == swapped
    return dict(
        total=int(first.shape[0]*first.shape[1]),
        both_correct=int((first.all(-1) & second.all(-1)).sum()),
        both_addresses=int((first[..., 0] & second[..., 0]).sum()),
        either_address_wrong=int((~(first[..., 0] & second[..., 0])).sum()),
        by_form=(first.all(-1) & second.all(-1)).sum(1).tolist(),
        first_mention=int((mention_order[..., 0] == triples[:, 0]).sum()),
        last_mention=int((mention_order[..., 1] == triples[:, 0]).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masked", action="store_true")
    parser.add_argument("--local", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.epochs, args.count) <= 0:
        parser.error("Epochs and count must be positive")
    source = str(args.local or "EleutherAI/pythia-31m")
    revision = REVISIONS["pythia-31m"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    lm = AutoModelForCausalLM.from_pretrained(source, revision=revision)
    model = AddressReader(lm.base_model.float()).to(device)
    del lm
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    tokenizer.pad_token = tokenizer.eos_token
    training, test = actions_split()
    triples, foils = evaluation_pairs(test)
    swapped = triples.copy()
    swapped[:, 0] = foils
    prompts, tokens = train(model, tokenizer, training, args.epochs, device, args.masked)
    report = dict(masked=args.masked, training_seed=args.seed, model="pythia-31m",
                  revision=revision, prompts=prompts, tokens_per_epoch=tokens,
                  fields={}, runs=[])
    predictions = {}
    for pool, names in (("known_names", KEYS), ("new_aliases", ALIASES)):
        original, mentions = predict(model, tokenizer, triples, foils, names, device, args.masked)
        alternate, _ = predict(model, tokenizer, swapped, triples[:, 0], names, device, args.masked)
        report["fields"][pool] = paired_metrics(triples, swapped, original, alternate, mentions)
        predictions[pool] = np.concatenate((original, alternate), axis=1)
        print(pool, report["fields"][pool], flush=True)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    all_actions = np.concatenate((triples, swapped))
    for seed in (221, 222, 223):
        book = codes(np.random.default_rng(seed + 500), "pair", len(KEYS), WIDTH)
        oracle = None
        for pool, predicted in predictions.items():
            stream, decoded = language_streams(seed, args.count, all_actions, predicted)
            if oracle is None:
                oracle = run(book, stream, ROUNDS, False, reconstruct_amp)
            if all(np.array_equal(a,b) for a,b in zip(stream[4:], decoded)):
                hybrid = oracle
            else:
                hybrid = run(book, stream[:4] + decoded, ROUNDS, False, reconstruct_amp,
                             expected_actions=stream[4:])
            packed = packed_pair_accuracy(stream, decoded)
            report["runs"].append(dict(seed=seed, pool=pool, oracle=oracle, packed=packed, hybrid=hybrid))
            print(seed, pool, oracle[HORIZONS[-1]]["paired_query"], packed[HORIZONS[-1]],
                  hybrid[HORIZONS[-1]]["paired_query"], flush=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
