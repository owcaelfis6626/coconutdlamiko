"""Fit a codebook-independent four-round proposal for certified writes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .benchmark import ALPHABET, WIDTH, codes, episodes
from .certified import reconstruct_amp, run


SLOTS = 32
ROUNDS = 4
FALLBACK = 12


def train(steps, device):
    rng = np.random.default_rng(20261209)
    torch.manual_seed(20261209)
    # Each row controls temperature, self term, Onsager correction, and damping.
    parameters = nn.Parameter(torch.tensor([[0.0, 0.0, 0.0, -3.0]] * ROUNDS, device=device))
    optimizer = torch.optim.Adam([parameters], lr=0.01)
    keys = torch.arange(SLOTS, device=device)
    for step in range(steps):
        if step % 4 == 0:
            mode = "pair" if step % 8 == 0 else "hadamard"
            bank = torch.from_numpy(codes(rng, mode, SLOTS, WIDTH)).to(device)
            design = bank.flatten(0, 1) / WIDTH**0.5
        target = torch.randint(ALPHABET, (128, SLOTS), device=device)
        observed = bank[keys, target].sum(1) / WIDTH**0.5
        residual = observed
        beta = torch.zeros((len(target), SLOTS * ALPHABET), device=device)
        loss = 0.0
        for index, row in enumerate(parameters):
            temperature, self_weight, onsager = row[:3].exp()
            damping = row[3].sigmoid()
            noise = residual.square().mean(-1, keepdim=True).clamp_min(0.01)
            logits = ((self_weight * beta + residual @ design.T) / (noise * temperature))
            loss = loss + (0.25 if index < ROUNDS - 1 else 1.0) * F.cross_entropy(
                logits.reshape(-1, ALPHABET), target.flatten()
            )
            p = logits.reshape(-1, SLOTS, ALPHABET).softmax(-1).flatten(1)
            beta = damping * beta + (1 - damping) * p
            divergence = (SLOTS - p.square().sum(-1, keepdim=True)) / (noise * temperature)
            residual = observed - beta @ design + (
                onsager * (1 - damping) * divergence / WIDTH
            ) * residual
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([parameters], 1.0, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 500 == 0:
            print("trained", step + 1, "loss", round(loss.item(), 3), flush=True)
    raw = parameters.detach().cpu().numpy()
    return np.concatenate((np.exp(raw[:, :3]), 1 / (1 + np.exp(-raw[:, 3:]))), axis=1)


def proposal(state, book, coefficients, *, continue_rounds=0):
    keys, values, width = book.shape
    scale = np.float32(width**0.5)
    matrix = book.reshape(-1, width) / scale
    observed = state / scale
    residual = observed.copy()
    beta = np.zeros((len(state), keys * values), dtype=np.float32)
    found = np.zeros(len(state), dtype=bool)
    assigned = np.zeros((len(state), keys), dtype=np.intp)
    reads = 0
    schedule = [(*row, 0.01) for row in coefficients]
    schedule.extend([(1.0, 1.0, 1.0, 0.0, 1e-5)] * continue_rounds)
    for temperature, self_weight, onsager, damping, noise_floor in schedule:
        active = np.flatnonzero(~found)
        if not len(active):
            break
        r = residual[active]
        noise = np.maximum(np.mean(r * r, axis=-1, keepdims=True), noise_floor)
        logits = ((self_weight * beta[active] + r @ matrix.T) / (noise * temperature))
        logits = logits.reshape(-1, keys, values)
        assigned[active] = logits.argmax(axis=-1)
        found[active] = np.all(book[np.arange(keys), assigned[active]].sum(1) == state[active], axis=1)
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        p = (p / p.sum(axis=-1, keepdims=True)).reshape(-1, keys * values)
        beta[active] = damping * beta[active] + (1 - damping) * p
        divergence = (keys - (p * p).sum(-1, keepdims=True)) / (noise * temperature)
        residual[active] = observed[active] - beta[active] @ matrix + (
            onsager * (1 - damping) * divergence / width
        ) * r
        reads += len(active) * keys
    return assigned, found, reads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warm", type=Path, help="Reuse a trained schedule and continue AMP without restarting")
    args = parser.parse_args()
    if min(args.steps, args.count) < 1:
        parser.error("Steps and count must be positive")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.warm:
        trained = json.loads(args.warm.read_text())
        coefficients = np.asarray(trained["coefficients"], dtype=np.float32)
    else:
        coefficients = train(args.steps, device)

    def decode(state, book, iterations):
        if args.warm:
            return proposal(state, book, coefficients[:iterations],
                            continue_rounds=FALLBACK - iterations)
        assignment, found, reads = proposal(state, book, coefficients[:iterations])
        missing = np.flatnonzero(~found)
        if len(missing):
            recovered, accepted, extra = reconstruct_amp(state[missing], book, FALLBACK)
            assignment[missing] = recovered
            found[missing] = accepted
            reads += extra
        return assignment, found, reads

    report = dict(train_steps=trained["train_steps"] if args.warm else args.steps,
                  train_seed=20261209, learned_rounds=ROUNDS,
                  additional_rounds=FALLBACK - ROUNDS if args.warm else FALLBACK,
                  continuation="warm" if args.warm else "restart",
                  coefficients=coefficients.tolist(), runs=[])
    for seed in (200, 201, 202):
        stream = episodes(seed, args.count, SLOTS)
        for mode in ("pair", "hadamard"):
            bank = codes(np.random.default_rng(seed + 500), mode, SLOTS, WIDTH)
            initial = np.concatenate(stream[:2])
            state = bank[np.arange(SLOTS), initial].sum(axis=1)
            _, accepted, reads = proposal(state, bank, coefficients)
            trace = run(bank, stream, ROUNDS, False, decode)
            report["runs"].append(dict(seed=seed, mode=mode, static_accepted=int(accepted.sum()),
                                       static_count=len(state), static_reads=reads, metrics=trace))
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(seed, mode, trace[128], flush=True)


if __name__ == "__main__":
    main()
