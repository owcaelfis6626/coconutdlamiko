"""Evaluate explicit city-key memory with a frozen Pythia edge encoder."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .pilot import REVISIONS
from .solver import PAIR, Solver, fit_transition, parse_graph, parse_query, rows, swap_endpoints


def edge_text(edge):
    source, target, weight = edge
    return f"{source} -> {target} (+{weight} zl)."


def edge_cache(model_path, device):
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=REVISIONS["pythia-31m"])
    lm = AutoModelForCausalLM.from_pretrained(model_path, revision=REVISIONS["pythia-31m"])
    encoder = lm.base_model.eval()
    del lm
    encoder.to(device=device, dtype=torch.float16 if device == "cuda" else torch.float32)

    samples = {}
    graphs = {}
    for split in ("train", "val"):
        graphs[split] = []
        for branches, row in rows(split):
            start, edges = parse_graph(row["question"])
            graphs[split].append((branches, row, start, edges))
            for edge in edges:
                samples.setdefault(edge, split)
            if split == "val" and row["case_type"] == "trap_fin":
                left, right = parse_query(row["query"])
                for edge in swap_endpoints(edges, left[0], right[0]):
                    samples.setdefault(edge, "val")
    edge_ids = {edge: idx for idx, edge in enumerate(samples)}
    routes = sorted({edge[:2] for edge in samples if samples[edge] == "train"})
    held_out = set(random.Random(20261208).sample(routes, len(routes) // 5))
    train = [idx for edge, idx in edge_ids.items()
             if samples[edge] == "train" and edge[:2] not in held_out]
    tokenizer.pad_token = tokenizer.eos_token
    frozen = []
    with torch.inference_mode():
        edges = list(samples)
        for offset in range(0, len(edges), 128):
            texts = [edge_text(edge) for edge in edges[offset:offset + 128]]
            batch = tokenizer(texts, padding=True, return_tensors="pt").to(device)
            positions = batch.attention_mask.sum(1) - 1
            hidden = encoder(**batch, use_cache=False).last_hidden_state
            frozen.append(hidden[torch.arange(len(texts), device=device), positions].float())
    return graphs, edge_ids, torch.cat(frozen), train, held_out


def predict_weights(embeddings, train, edges, seed):
    torch.manual_seed(seed)
    device = embeddings.device
    targets = torch.tensor([edge[2] for edge in edges], device=device)
    selected = torch.tensor(train, device=device)
    head = nn.Sequential(nn.LayerNorm(embeddings.shape[-1]),
                         nn.Linear(embeddings.shape[-1], 64), nn.GELU(), nn.Linear(64, 8))
    head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.003)
    for _ in range(15):
        order = selected[torch.randperm(len(selected), device=device)]
        for batch in order.split(128):
            loss = F.cross_entropy(head(embeddings[batch]), targets[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return dict(zip(edges, head(embeddings).argmax(-1).cpu().tolist()))


def evaluate(solver, graphs, predictions, held_out, seed):
    examples = []
    hits, totals = Counter(), Counter()

    def record(group, hit):
        hits[group] += bool(hit)
        totals[group] += 1

    def think(start, edges):
        return solver.think(start, [(edge[0], edge[1], predictions[edge]) for edge in edges])

    for branches, row, start, edges in graphs:
        query = row["query"]
        city, cost = re.fullmatch(PAIR, row["answer"].removeprefix(query + " ")).groups()
        expected = (city, int(cost))
        state = think(start, edges)
        correct = solver.compare(state, query) == expected
        for group in ("all", f"b{branches}", f"b{branches}/{row['case_type']}"):
            record(group, correct)
        for edge in edges:
            record("decoded_edges", predictions[edge] == edge[2])
            if edge[:2] in held_out:
                record("held_out_route_edges", predictions[edge] == edge[2])
        examples.append((state, query, expected))
        if row["case_type"] == "trap_fin":
            left, right = parse_query(query)
            flipped = right if expected == left else left
            swapped = swap_endpoints(edges, left[0], right[0])
            record("counterfactual_pair", correct and solver.compare(think(start, swapped), query) == flipped)

            frontier = [(city, int(cost)) for city, cost in re.findall(PAIR, row["steps"][-1])]
            a, b = left[0], right[0]
            exchange = {a: b, b: a}
            before = np.sum([solver.bind(city, cost) for city, cost in frontier], axis=0)
            after = np.sum([solver.bind(exchange.get(city, city), cost)
                            for city, cost in frontier], axis=0)
            record("write_only_exact_collision", np.array_equal(before, after))

    permutation = list(range(len(examples)))
    random.Random(seed).shuffle(permutation)
    # Rotate a shuffled index cycle so every query receives another graph's state.
    donors = dict(zip(permutation, permutation[1:] + permutation[:1]))
    for idx, (_, query, expected) in enumerate(examples):
        record("shuffled_state", solver.compare(examples[donors[idx]][0], query) == expected)
    return {name: [hits[name], n] for name, n in sorted(totals.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--widths", nargs="+", type=int, default=[128, 256, 512])
    args = parser.parse_args()
    if any(width < 1 for width in args.widths):
        parser.error("Memory widths must be positive")
    source = str(args.local or "EleutherAI/pythia-31m")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    graphs, edges, embeddings, train, held_out = edge_cache(source, device)
    transition = fit_transition()
    report = {
        "model": "pythia-31m",
        "revision": REVISIONS["pythia-31m"],
        "train_graphs": len(graphs["train"]),
        "validation_graphs": len(graphs["val"]),
        "train_unique_edge_texts": len(train),
        "edge_texts_excluded_from_probe_training": len(edges) - len(train),
        "held_out_routes": len(held_out),
        "device": device,
        "runs": [],
    }
    for seed in args.seeds:
        predictions = predict_weights(embeddings, train, edges, seed)
        for width in args.widths:
            result = {"seed": seed, "width": width}
            for mode in ("additive", "hadamard"):
                result[mode] = evaluate(Solver(transition, width, mode),
                                        graphs["val"], predictions, held_out, seed)
                print(seed, width, mode, result[mode]["all"],
                      result[mode]["counterfactual_pair"], flush=True)
            report["runs"].append(result)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
