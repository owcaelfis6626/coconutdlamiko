"""Fine-tune a small Pythia model under two-step state supervision."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from binding import StateBinding
from preprocessing.weighted_paths import CITIES
from .pilot import REVISIONS, ROOT, pad


PAIR = re.compile(r"\(([A-Za-z]+), (\d+)\)")
CITY_ID = {city: i for i, city in enumerate(CITIES)}
ABSENT = 15


def pairs(text):
    return [(CITY_ID[city], int(cost)) for city, cost in PAIR.findall(text)]


def load(split, per_b, seed):
    rng = random.Random(seed)
    data = []
    for branches in (1, 2, 4):
        path = ROOT / f"data/weighted_paths/b{branches}/{split}.json"
        rows = json.loads(path.read_text())
        data.extend((branches, row) for row in rng.sample(rows, min(per_b, len(rows))))
    rng.shuffle(data)
    return data


def prepare(rows, tokenizer, swapped=False):
    graphs, targets, options, sides, groups = [], [], [], [], []
    for branches, row in rows:
        query = row["query"]
        candidates = pairs(query)
        side = candidates.index(pairs(row["answer"][len(query):])[0])
        graph = row["question"]
        destinations = {}
        if swapped:
            left, right = [CITIES[city] for city, _ in candidates]
            destinations = {left: right, right: left}
            pattern = rf"(-> )({left}|{right})(?= \(\+)"
            graph = re.sub(pattern, lambda m: m[1] + destinations[m[2]], graph)
            side = 1 - side
        graphs.append(graph)
        traces = []
        for hop, step in enumerate(row["steps"]):
            trace = [ABSENT] * len(CITIES)
            for city, cost in pairs(step):
                if hop == 1 and swapped:
                    city = CITY_ID[destinations.get(CITIES[city], CITIES[city])]
                trace[city] = cost
            traces.append(trace)
        targets.append(traces)
        options.append(candidates)
        sides.append(side)
        groups.append((branches, row["case_type"]))
    tokens = tokenizer(graphs, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    return list(zip(tokens, targets, options, sides, groups))


class SupervisedPythia(nn.Module):
    def __init__(self, backbone, mode):
        super().__init__()
        self.backbone = backbone
        width = backbone.config.hidden_size
        self.binding = StateBinding(width, mode)
        self.readout = nn.Linear(width, len(CITIES) * (ABSENT + 1))

    def think(self, ids, mask, length):
        rows = torch.arange(len(ids), device=ids.device)
        prompt = self.backbone(input_ids=ids, attention_mask=mask, use_cache=True)
        proposal = prompt.last_hidden_state[rows, length - 1]
        first = self.binding(torch.zeros_like(proposal), proposal)
        thought = self.backbone(
            inputs_embeds=first[:, None],
            attention_mask=F.pad(mask, (0, 1), value=True),
            position_ids=length[:, None],
            past_key_values=prompt.past_key_values,
            use_cache=True,
        ).last_hidden_state[:, 0]
        return torch.stack((first, self.binding(first, thought)), dim=1)

    def decode(self, states):
        return self.readout(states).unflatten(-1, (len(CITIES), ABSENT + 1)).float()


def choice(logits, options):
    rows = torch.arange(len(logits), device=logits.device)[:, None]
    return logits.log_softmax(-1)[rows, options[..., 0], options[..., 1]]


def batch_input(batch, device):
    return pad([row[0] for row in batch], device)


def amp(device):
    device = torch.device(device).type
    return torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")


@torch.no_grad()
def encode(model, data, batch_size, device):
    states = []
    for start in range(0, len(data), batch_size):
        with amp(device):
            states.append(model.think(*batch_input(data[start:start + batch_size], device)))
    return torch.cat(states)


@torch.no_grad()
def evaluate(model, data, states):
    device = states.device
    targets = torch.tensor([row[1] for row in data], device=device)
    options = torch.tensor([row[2] for row in data], device=device)
    sides = torch.tensor([row[3] for row in data], device=device)
    with amp(device):
        logits = model.decode(states)
    hits = choice(logits[:, 1], options).argmax(-1).eq(sides)
    shuffled = choice(logits[:, 1].roll(1, dims=0), options).argmax(-1).eq(sides)
    predictions = logits.argmax(-1)
    exact = predictions.eq(targets).all(-1).sum(dim=0).tolist()
    present = targets.ne(ABSENT)
    pairs_correct = (predictions.eq(targets) & present).sum(dim=(0, 2)).tolist()
    pairs_total = present.sum(dim=(0, 2)).tolist()
    counts = Counter()
    totals = Counter()
    for (_, _, _, _, (branches, case)), hit in zip(data, hits.tolist()):
        for group in ("all", f"b{branches}", f"b{branches}/{case}"):
            counts[group] += hit
            totals[group] += 1
    report = {key: [counts[key], value] for key, value in sorted(totals.items())}
    report["shuffled"] = [shuffled.sum().item(), len(data)]
    report["exact_frontiers"] = [[n, len(data)] for n in exact]
    report["reachable_pairs"] = list(map(list, zip(pairs_correct, pairs_total)))
    return report, hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="pythia-31m", choices=REVISIONS)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--train-per-b", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.train_per_b, args.epochs, args.batch) < 1:
        parser.error("Training count, epochs, and batch size must be positive")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = str(args.local or f"EleutherAI/{args.model}")
    revision = REVISIONS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    train = prepare(load("train", args.train_per_b, args.seed), tokenizer)
    val_rows = load("val", 1000, args.seed + 1)
    val = prepare(val_rows, tokenizer)
    trap_indices = [i for i, (_, row) in enumerate(val_rows) if row["case_type"] == "trap_fin"]
    trapped = prepare([val_rows[i] for i in trap_indices], tokenizer, swapped=True)
    report = dict(model=args.model, revision=revision, seed=args.seed, batch=args.batch,
                  train=len(train), validation=len(val), epochs=args.epochs, device=device)
    torch.set_float32_matmul_precision("high")
    for mode in ("additive", "hadamard"):
        torch.manual_seed(args.seed)
        order_rng = random.Random(args.seed)
        lm = AutoModelForCausalLM.from_pretrained(source, revision=revision)
        model = SupervisedPythia(lm.base_model.float(), mode).to(device)
        del lm
        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": 0.0003},
            {"params": list(model.binding.parameters()) + list(model.readout.parameters()), "lr": 0.001},
        ], fused=device == "cuda")
        weights = torch.ones(ABSENT + 1, device=device)
        weights[ABSENT] = 0.1
        report[mode] = []
        for epoch in range(args.epochs):
            model.train()
            order = list(range(len(train)))
            order_rng.shuffle(order)
            for start in range(0, len(train), args.batch):
                batch = [train[idx] for idx in order[start:start + args.batch]]
                targets = torch.tensor([row[1] for row in batch], device=device)
                options = torch.tensor([row[2] for row in batch], device=device)
                sides = torch.tensor([row[3] for row in batch], device=device)
                optimizer.zero_grad(set_to_none=True)
                with amp(device):
                    logits = model.decode(model.think(*batch_input(batch, device)))
                    loss = F.cross_entropy(logits.flatten(0, 2), targets.flatten(), weight=weights)
                    loss = loss + 0.25 * F.cross_entropy(choice(logits[:, 1], options), sides)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            model.eval()
            metrics, hits = evaluate(model, val, encode(model, val, args.batch, device))
            _, flipped = evaluate(model, trapped, encode(model, trapped, args.batch, device))
            metrics["counterfactual_pair"] = [(hits[trap_indices] & flipped).sum().item(), len(trapped)]
            metrics["gate"] = model.binding.gate.tanh().item()
            report[mode].append(metrics)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(mode, epoch + 1, metrics["all"], metrics["shuffled"],
                  metrics["counterfactual_pair"], metrics["exact_frontiers"], flush=True)
        del model, optimizer


if __name__ == "__main__":
    main()
