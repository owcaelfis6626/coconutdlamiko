"""Run from the repository root with python -m experiments.weighted_paths.pilot."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
import transformers
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from binding import StateBinding


REVISIONS = {
    "pythia-14m": "cf967c0a9a04383db6f7b1108d86b2962634b4ac",
    "pythia-31m": "e556ace21b489575e94e9d50b6dad2fcc7419679",
}
ROOT = Path(__file__).resolve().parents[2]


def examples(tokenizer, split, limit, seed):
    rows = []
    rng = random.Random(seed)
    for branches in (1, 2, 4):
        path = ROOT / f"data/weighted_paths/b{branches}/{split}.json"
        data = json.loads(path.read_text())
        groups = {}
        for row in data:
            options = row["query"].removeprefix("Compare ").removesuffix(" ->").split(" vs ")
            answer = row["answer"].removeprefix(row["query"] + " ")
            side = options.index(answer)
            groups.setdefault((row["case_type"], side), []).append(row)
        for (case, side), group in sorted(groups.items()):
            for row in rng.sample(group, limit // len(groups)):
                rows.append((tokenizer.encode(row["question"] + "\n"),
                             tokenizer.encode(row["query"]), side, f"b{branches}/{case}"))
    rng.shuffle(rows)
    return rows


def pad(sequences, device):
    width = max(map(len, sequences))
    ids = torch.tensor([s + [0] * (width - len(s)) for s in sequences], device=device)
    lengths = torch.tensor(list(map(len, sequences)), device=device)
    return ids, torch.arange(width, device=device) < lengths[:, None], lengths


def scores(model, binding, batch, choice_head, permute=False):
    device = choice_head.device
    graph, query, side, _ = zip(*batch)
    graph_ids, mask, length = pad(graph, device)
    rows = torch.arange(len(batch), device=device)
    graph_out = model(input_ids=graph_ids, attention_mask=mask, use_cache=True)
    proposal = graph_out.last_hidden_state[rows, length - 1]
    first = binding(torch.zeros_like(proposal), proposal)
    mask = F.pad(mask, (0, 1), value=True)
    second = model(inputs_embeds=first[:, None], attention_mask=mask,
                   past_key_values=graph_out.past_key_values, position_ids=length[:, None],
                   use_cache=True).last_hidden_state[:, 0]
    state = binding(first, second)
    # Start a fresh decoder context. The query can only read the final vector.
    if permute:
        state = state.roll(1, dims=0)
    query_ids, mask, length = pad(query, device)
    inputs = torch.cat((state[:, None], model.get_input_embeddings()(query_ids)), dim=1)
    final = model(inputs_embeds=inputs, attention_mask=F.pad(mask, (1, 0), value=True),
                  use_cache=False).last_hidden_state[rows, length]
    return F.linear(final, choice_head).float(), torch.tensor(side, device=device)


@torch.no_grad()
def evaluate(model, binding, data, head, size, permute=False):
    hits, totals = Counter(), Counter()
    left = 0
    for i in range(0, len(data), size):
        batch = data[i:i + size]
        logits, targets = scores(model, binding, batch, head, permute)
        predictions = logits.argmax(-1)
        left += predictions.eq(0).sum().item()
        for row, correct in zip(batch, predictions.eq(targets).tolist()):
            for key in ("all", row[3], row[3].split("/")[0]):
                hits[key] += correct
                totals[key] += 1
    counts = {k: [hits[k], n] for k, n in sorted(totals.items())}
    counts["predicted_left"] = [left, len(data)]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=REVISIONS)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--train-per-b", type=int, default=320)
    parser.add_argument("--val-per-b", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for count, maximum in ((args.train_per_b, 20000), (args.val_per_b, 1000)):
        if not 0 < count <= maximum or count % 8:
            parser.error("split counts must fit the split and be divisible by 8")
    source = str(args.local or f"EleutherAI/{args.name}")
    revision = REVISIONS[args.name]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    train = examples(tokenizer, "train", args.train_per_b, args.seed)
    val = examples(tokenizer, "val", args.val_per_b, args.seed + 1)
    report = dict(model=args.name, revision=revision, seed=args.seed, batch=args.batch,
                  train=len(train), validation=len(val), device=device,
                  torch=torch.__version__, transformers=transformers.__version__, learning_rate=0.0005)
    for mode in ("additive", "hadamard"):
        torch.manual_seed(args.seed)
        lm = AutoModelForCausalLM.from_pretrained(source, revision=revision).float().to(device)
        lm.requires_grad_(False).eval()
        model = lm.base_model
        model.layers[-1].requires_grad_(True)
        choices = [tokenizer.encode(option, add_special_tokens=False) for option in (" A", " B")]
        assert all(len(ids) == 1 for ids in choices)
        head = lm.get_output_embeddings().weight[[ids[0] for ids in choices]].detach()
        binding = StateBinding(model.config.hidden_size, mode).to(device)
        params = list(model.layers[-1].parameters()) + list(binding.parameters())
        optimizer = torch.optim.AdamW(params, lr=report["learning_rate"])
        report["trainable_parameters"] = sum(p.numel() for p in params)
        if "before" not in report:
            report["before"] = evaluate(model, binding, val, head, args.batch)
            print("before", report["before"]["all"], flush=True)
        for i in range(0, len(train), args.batch):
            logits, targets = scores(model, binding, train[i:i + args.batch], head)
            loss = F.cross_entropy(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
        report[mode] = evaluate(model, binding, val, head, args.batch)
        report[mode + "_shuffled_state"] = evaluate(model, binding, val, head, args.batch, True)
        report[mode + "_gate"] = binding.gate.tanh().item()
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(mode, report[mode]["all"], flush=True)
        del lm, model, binding, optimizer, params


if __name__ == "__main__":
    main()
