"""Measure language parsing separately from audited recurrent execution."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..weighted_paths.pilot import REVISIONS
from .benchmark import ALPHABET, HORIZONS, WIDTH, codes, episodes
from .certified import reconstruct_amp, run


KEYS = (
    "Oslo Riga Rome Lima Accra Kyoto Doha Delhi Perth Tunis Bern Seoul "
    "Cairo Quito Dakar Lagos Dubai Miami Busan Tokyo Pisa Sofia Milan "
    "Porto Suva Paris Lyon Nice Austin Cork Perthshire Zurich"
).split()
TRAIN_TEMPLATES = (
    "For {key}, multiply the current value by {a}, then add {b}.",
    "Update {key} with {a} times its old value plus {b}.",
    "At {key}, scale the stored number by {a} and increase it by {b}.",
    "Replace the value in {key} using a multiplier of {a} and an offset of {b}.",
)
REVERSED_TRAIN_TEMPLATES = (
    "For {key}, add {b} after multiplying its old value by {a}.",
    "Take {b} as the offset and {a} as the multiplier for {key}.",
    "Start with {b}, then add {a} times the number in {key}.",
    "Set {key} to {b} plus {a} times the current number.",
)
TEST_TEMPLATES = (
    "Add {b} to the product of {a} and the value held by {key}.",
    "The new value for {key} is {b} plus its previous value times {a}.",
)
CHALLENGE_TEMPLATES = (
    "After adding {b} to the number obtained by multiplying the old value by {a}, "
    "store the result in {key}.",
    "Multiply {a} by the number stored in {key}. Increase that product by {b} and store it back.",
    "Recompute {key} as {b} more than {a} times its current value.",
    "The entry in {key} should become its old value multiplied by {a}, with {b} added afterwards.",
    "Take the current value in {key} and add {b} to {a} copies of it.",
    "For {key}, sum {b} and {a} copies of its current value.",
)
ADDITION_WORDS = ("sum", "total", "combination")
MULTIPLICATION_WORDS = ("product", "result of multiplying")
KNOWN_PAIR = ("sum", "product")
NEW_PAIR = ("addition", "multiplication")


def product_term(multiplication, value_first=False):
    first, second = ("the current value", "{a}") if value_first else ("{a}", "the current value")
    if multiplication == "result of multiplying":
        return f"the result of multiplying {first} by {second}"
    if multiplication == "times":
        return f"{first} times {second}"
    return f"the {multiplication} of {first} and {second}"


def expression_form(addition, multiplication, offset_first, value_first=False):
    product = product_term(multiplication, value_first)
    parts = f"{{b}} and {product}" if offset_first else f"{product}, and {{b}}"
    return f"The next value for {{key}} is the {addition} of {parts}."


def imperative_form(multiplication, offset_first, style, value_first=False):
    product = product_term(multiplication, value_first)
    first, second = ("{b}", product) if offset_first else (product, "{b}")
    if style == 0:
        return f"For {{key}}, add {first} and {second} to get the next value."
    if style == 1:
        return f"Combine {first} with {second} for the next value of {{key}}."
    return f"Set the value in {{key}} by adding {first} to {second}."



def factorial_forms():
    forms = {
        f"{vocabulary}_{order}": (expression_form(*words, offset_first),)
        for vocabulary, words in (("known_words", KNOWN_PAIR), ("new_words", NEW_PAIR))
        for order, offset_first in (("multiplier_first", False), ("offset_first", True))
    }
    forms["known_words_offset_first_inner_reversed"] = (
        expression_form(*KNOWN_PAIR, True, value_first=True),
    )
    forms["new_words_offset_first_inner_reversed"] = (
        expression_form(*NEW_PAIR, True, value_first=True),
    )
    return forms


def swapped_action_indices(triples):
    """Both actions in a pair are held out and have distinct nonzero numerals."""
    lookup = {tuple(row): idx for idx, row in enumerate(triples)}
    matches = [
        (idx, lookup[(key, b - 1, a + 1)])
        for idx, (key, a, b) in enumerate(triples)
        if a + 1 < b and (key, b - 1, a + 1) in lookup
    ]
    return np.asarray(matches, dtype=np.intp).reshape(-1, 2)


ROUNDS = 24


def actions_split():
    triples = np.array(list(np.ndindex(len(KEYS), ALPHABET - 1, ALPHABET)))
    order = np.random.default_rng(20261210).permutation(len(triples))
    cut = len(triples) * 4 // 5
    return triples[order[:cut]], triples[order[cut:]]


def commands(triples, templates):
    return [template.format(key=KEYS[k], a=a+1, b=b)
            for template in templates for k, a, b in triples]


def training_commands(triples, order_balanced, syntax_diverse=False, clause_diverse=False,
                      operand_diverse=False, operand_words_only=False):
    if syntax_diverse:
        rng = np.random.default_rng(20261211)
        pairs = [(add, mul) for add in ADDITION_WORDS for mul in MULTIPLICATION_WORDS
                 if (add, mul) != KNOWN_PAIR]
        texts = []
        for triple in triples:
            add, mul = pairs[rng.integers(len(pairs))]
            base = (
                TRAIN_TEMPLATES[rng.integers(len(TRAIN_TEMPLATES))],
                REVERSED_TRAIN_TEMPLATES[rng.integers(len(REVERSED_TRAIN_TEMPLATES))],
            )
            value_first = bool(rng.integers(2)) if operand_diverse else False
            if operand_words_only:
                value_first = False
            if operand_diverse and rng.integers(3) == 0:
                mul = "times"
            if clause_diverse and rng.integers(2):
                style = rng.integers(3)
                formed = tuple(imperative_form(mul, offset_first, style, value_first)
                               for offset_first in (False, True))
            else:
                formed = tuple(expression_form(add, mul, offset_first, value_first)
                               for offset_first in (False, True))
            forms = base + formed
            texts.extend(commands(triple[None, ...], forms))
        return texts, np.repeat(triples, len(forms), axis=0)
    if not order_balanced:
        return commands(triples, TRAIN_TEMPLATES), np.tile(triples, (len(TRAIN_TEMPLATES), 1))
    texts, labels = [], []
    for group in range(2):
        subset = triples[group::2]
        start = 2 * group
        forms = TRAIN_TEMPLATES[start:start+2] + REVERSED_TRAIN_TEMPLATES[start:start+2]
        texts.extend(commands(subset, forms))
        labels.append(np.tile(subset, (len(forms), 1)))
    return texts, np.concatenate(labels)


class CommandReader(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.heads = nn.ModuleList(
            nn.Linear(encoder.config.hidden_size, classes)
            for classes in (len(KEYS), ALPHABET - 1, ALPHABET)
        )

    def forward(self, tokens, mask):
        states = self.encoder(input_ids=tokens, attention_mask=mask, use_cache=False)
        last = states.last_hidden_state[
            torch.arange(len(tokens), device=tokens.device), mask.sum(-1) - 1
        ]
        return [head(last).float() for head in self.heads]


class PointerReader(nn.Module):
    """Read the semantic role of each numeral and copy its lexical value."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        self.key = nn.Linear(width, len(KEYS))
        self.role = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, tokens, mask, positions):
        states = self.encoder(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
        rows = torch.arange(len(tokens), device=tokens.device)
        end = mask.sum(1) - 1
        last = states[rows, end]
        at_number = states[rows[:, None], positions]
        after_number = states[rows[:, None], torch.minimum(positions + 2, end[:, None])]
        context = last[:, None].expand_as(at_number)
        role = self.role(torch.cat((at_number, after_number, context), dim=-1))
        return [self.key(last).float(), role.squeeze(-1).float()]


def encode(tokenizer, texts, device, pointer=False):
    output = tokenizer(texts, padding=True, return_tensors="pt", return_offsets_mapping=pointer)
    inputs = (output.input_ids.to(device), output.attention_mask.to(device))
    if not pointer:
        return inputs, None
    positions, values = numeral_spans(texts, output.offset_mapping.numpy())
    return inputs + (torch.as_tensor(positions, device=device),), torch.as_tensor(values, device=device)


def numeral_spans(texts, offsets):
    positions, values = [], []
    for text, tokens in zip(texts, offsets):
        digits = list(re.finditer(r"\d+", text))
        if len(digits) != 2:
            raise ValueError(f"Expected two numerals in {text!r}")
        positions.append([next(i for i, (start, end) in enumerate(tokens) if start <= m.start() < end)
                          for m in digits])
        values.append([int(m[0]) for m in digits])
    return np.array(positions), np.array(values)


def read_fields(logits, numerals):
    fields = [out.argmax(1) for out in logits]
    if numerals is not None:
        key, _ = fields
        order = logits[1].masked_fill(numerals == 0, -torch.inf).argmax(1)
        rows = torch.arange(len(order), device=order.device)
        copied = [numerals[rows, order] - 1, numerals[rows, 1 - order]]
        return torch.stack([key, *copied], dim=1)
    return torch.stack(fields, dim=1)


def command_loss(logits, target, numerals):
    if numerals is None:
        return sum(F.cross_entropy(out, target[:, i]) for i, out in enumerate(logits))
    valid = numerals[:, 0].ne(numerals[:, 1])
    order = numerals[:, 0].ne(target[:, 1] + 1).long()
    eligible = logits[1].masked_fill(numerals == 0, -torch.inf)
    loss = F.cross_entropy(eligible, order, reduction="none")
    return F.cross_entropy(logits[0], target[:, 0]) + (loss * valid).sum() / valid.sum().clamp_min(1)


def autocast(device):
    return torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")


def fit(model, tokenizer, triples, epochs, batch_size, device, order_balanced,
        syntax_diverse=False, clause_diverse=False, operand_diverse=False,
        operand_words_only=False, *, examples=None):
    if examples is None:
        examples = training_commands(
            triples, order_balanced, syntax_diverse, clause_diverse, operand_diverse, operand_words_only,
        )
    texts, targets = examples
    labels = torch.tensor(targets, device=device)
    inputs, numerals = encode(tokenizer, texts, device, isinstance(model, PointerReader))
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 0.00025},
        {"params": [p for name, p in model.named_parameters() if not name.startswith("encoder.")],
         "lr": 0.001},
    ], fused=device == "cuda")
    for epoch in range(epochs):
        model.train()
        hit = 0
        for batch in torch.randperm(len(labels), device=device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                logits = model(*(field[batch] for field in inputs))
                numbers = numerals[batch] if numerals is not None else None
                loss = command_loss(logits, labels[batch], numbers)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            matches = read_fields(logits, numbers).eq(labels[batch]).all(1)
            hit += matches.sum().item()
        print("reader epoch", epoch + 1, hit, "of", len(labels), flush=True)
    return int(inputs[1].sum().item())


@torch.no_grad()
def predict(model, tokenizer, triples, templates, batch_size, device):
    model.eval()
    inputs, numerals = encode(
        tokenizer, commands(triples, templates), device, isinstance(model, PointerReader),
    )
    labels = np.tile(triples, (len(templates), 1))
    predictions = []
    for offset in range(0, len(inputs[0]), batch_size):
        batch = slice(offset, offset + batch_size)
        with autocast(device):
            logits = model(*(field[batch] for field in inputs))
        predictions.append(read_fields(logits, numerals[batch] if numerals is not None else None)
                           .cpu().numpy())
    prediction = np.concatenate(predictions).reshape(len(templates), len(triples), 3)
    matches = prediction.reshape(-1, 3) == labels
    metrics = dict(total=len(labels), exact=int(matches.all(1).sum()),
                   fields=matches.sum(axis=0).tolist(),
                   by_form=(prediction == triples).all(-1).sum(axis=1).tolist(),
                   fields_by_form=(prediction == triples).sum(axis=1).tolist(),
                   out_of_domain=int(((prediction[..., 1] < 0)
                                      | (prediction[..., 2] >= ALPHABET)).sum()))
    return prediction, metrics


def language_streams(seed, n, triples, predictions):
    prefix = episodes(seed, n, len(KEYS))[:4]
    rng = np.random.default_rng(seed + 50000)
    cmd = rng.integers(len(triples), size=(max(HORIZONS), n))
    phrasing = rng.integers(len(predictions), size=cmd.shape)
    gold = triples[cmd].copy()
    decoded = predictions[phrasing, cmd].copy()
    gold[..., 1] += 1
    decoded[..., 1] += 1
    return prefix + tuple(np.moveaxis(gold, -1, 0)), tuple(np.moveaxis(decoded, -1, 0))


def packed_pair_accuracy(stream, predicted):
    initial, swapped, query, _, keys, multipliers, biases = stream
    truth, actual = np.stack((initial, swapped)), np.stack((initial, swapped))
    n = len(initial)
    rows = np.arange(n)
    trace = {}

    def update(state, key, a, b):
        state[:, rows, key] = (state[:, rows, key] * a + b) % ALPHABET

    for step in range(HORIZONS[-1] + 1):
        if step in HORIZONS:
            hit = (truth[:, rows, query] == actual[:, rows, query]).all(0)
            trace[step] = [int(hit.sum()), n]
        if step == HORIZONS[-1]:
            break
        update(truth, keys[step], multipliers[step], biases[step])
        update(actual, *(field[step] for field in predicted))
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--pointer", action="store_true",
                        help="Predict numeral roles and copy their values")
    parser.add_argument("--order-balanced", action="store_true",
                        help="Share the training budget across both argument orders")
    parser.add_argument("--factorial", action="store_true",
                        help="Measure the independent vocabulary and argument-order interventions")
    parser.add_argument("--challenge", action="store_true",
                        help="Also evaluate six independent whole-sentence paraphrases")
    parser.add_argument("--diagnostics-only", action="store_true",
                        help="Measure the command reader without running paired histories")
    parser.add_argument("--syntax-diverse", action="store_true",
                        help="Use varied product-and-sum expressions at the same prompt budget")
    parser.add_argument("--clause-diverse", action="store_true",
                        help="Also vary sentence construction in the diverse-expression training")
    parser.add_argument("--operand-diverse", action="store_true",
                        help="Also vary the operand order inside the multiplication")
    parser.add_argument("--operand-words-only", action="store_true",
                        help="Use the same lexical schedule but keep the multiplier first")
    parser.add_argument("--training-seed", type=int, default=20261210)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.operand_words_only and not args.operand_diverse:
        parser.error("--operand-words-only requires --operand-diverse")
    if args.operand_diverse and not args.clause_diverse:
        parser.error("--operand-diverse requires --clause-diverse")
    if args.clause_diverse and not args.syntax_diverse:
        parser.error("--clause-diverse requires --syntax-diverse")
    if min(args.epochs, args.batch, args.count) <= 0:
        parser.error("Epochs, batch size, and episode count must be positive")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = str(args.local or "EleutherAI/pythia-31m")
    revision = REVISIONS["pythia-31m"]
    torch.manual_seed(args.training_seed)
    loader = AutoModelForCausalLM.from_pretrained(source, revision=revision)
    reader = PointerReader if args.pointer else CommandReader
    model = reader(loader.base_model.float()).to(device)
    del loader
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    tokenizer.pad_token = tokenizer.eos_token
    train, test = actions_split()
    token_count = fit(model, tokenizer, train, args.epochs, args.batch, device,
                      args.order_balanced, args.syntax_diverse, args.clause_diverse,
                      args.operand_diverse, args.operand_words_only)
    predictions = {}
    report = dict(model="EleutherAI/pythia-31m", revision=revision, epochs=args.epochs,
                  training_prompts=len(train)*len(TRAIN_TEMPLATES), training_tokens_per_epoch=token_count,
                  order_balanced=args.order_balanced, pointer=args.pointer,
                  syntax_diverse=args.syntax_diverse, clause_diverse=args.clause_diverse,
                  training_seed=args.training_seed, operand_diverse=args.operand_diverse,
                  operand_words_only=args.operand_words_only,
                  parser={}, runs=[])
    pools = [("seen_forms", TRAIN_TEMPLATES), ("new_forms", TEST_TEMPLATES)]
    if args.challenge:
        pools.append(("challenge_forms", CHALLENGE_TEMPLATES))
    for split, templates in pools:
        predictions[split], report["parser"][split] = predict(
            model, tokenizer, test, templates, args.batch, device,
        )
        print(split, report["parser"][split], flush=True)

    if args.factorial:
        report["factorial"] = {}
        pairs = swapped_action_indices(test)
        for split, templates in factorial_forms().items():
            pred, metrics = predict(model, tokenizer, test, templates, args.batch, device)
            hit = (pred == test).all(axis=-1)
            metrics["both_swapped_commands"] = [
                int(hit[:, pairs].all(axis=-1).sum()), len(pairs) * len(templates),
            ]
            report["factorial"][split] = metrics
            print(split, metrics, flush=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.diagnostics_only:
        return

    for seed in (218, 219, 220):
        book = codes(np.random.default_rng(seed + 500), "pair", len(KEYS), WIDTH)
        oracle = None
        for split, pred in predictions.items():
            stream, decoded = language_streams(seed, args.count, test, pred)
            # Changing the template pool leaves the sampled gold actions unchanged.
            if oracle is None:
                oracle = run(book, stream, ROUNDS, False, reconstruct_amp)
            packed = packed_pair_accuracy(stream, decoded)
            if all(np.array_equal(a, b) for a, b in zip(stream[4:], decoded)):
                hybrid = oracle
            else:
                hybrid = run(book, stream[:4] + decoded, ROUNDS, False, reconstruct_amp,
                             expected_actions=stream[4:])
            report["runs"].append(dict(seed=seed, split=split, oracle=oracle,
                                       packed=packed, hybrid=hybrid))
            print(seed, split, oracle[128]["paired_query"], packed[128],
                  hybrid[128]["paired_query"], flush=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
