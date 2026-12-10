"""Measure delayed recall under repeated, reversible, key-local updates."""

import argparse
import json
from pathlib import Path

import numpy as np


ALPHABET = 17
HORIZONS = (0, 8, 32, 128)
SLOTS = (8, 16, 32)
WIDTH = 128
MODES = ("hadamard", "pair")
TEMPERATURES = (0.0, 0.06, 0.12, 0.24)


def codes(rng, mode, slots, width):
    def signs(shape):
        return (rng.integers(0, 2, shape, dtype=np.int16) * 2 - 1).astype(np.float32)

    if mode == "hadamard":
        return signs((slots, 1, width)) * signs((1, ALPHABET, width))
    if mode == "pair":
        return signs((slots, ALPHABET, width))
    raise ValueError(f"Unknown codebook {mode}")


def episodes(seed, count, slots):
    """Both worlds start with the same value multiset and share all later commands."""
    rng = np.random.default_rng(seed)
    initial = rng.integers(ALPHABET, size=(count, slots))
    key = rng.integers(slots, size=count)
    other = (key + rng.integers(1, slots, size=count)) % slots
    row = np.arange(count)
    # Force different values so the same late query requires different answers.
    initial[row, other] = (initial[row, key] + rng.integers(1, ALPHABET, count)) % ALPHABET
    swapped = initial.copy()
    swapped[row, key], swapped[row, other] = initial[row, other], initial[row, key]
    address = rng.integers(slots, size=(max(HORIZONS), count))
    scale = rng.integers(1, ALPHABET, size=address.shape)
    bias = rng.integers(ALPHABET, size=address.shape)
    return initial, swapped, key, other, address, scale, bias


def apply(state, bank, table, temperature):
    """Erase and rebind a score-weighted mean contribution for the addressed key."""
    scores = np.einsum("nd,nvd->nv", state, bank) / state.shape[-1]
    row = np.arange(len(state))
    if temperature == 0:
        old = scores.argmax(axis=-1)
        return state + bank[row, table[row, old]] - bank[row, old]
    probability = np.exp((scores - scores.max(axis=-1, keepdims=True)) / temperature)
    probability /= probability.sum(axis=-1, keepdims=True)
    difference = bank[row[:, None], table] - bank
    return state + np.einsum("nv,nvd->nd", probability, difference)


def run(codebook, stream, temperature):
    initial, swapped, keys, other, address, scale, bias = stream
    truth = np.concatenate((initial, swapped))
    count, slots = initial.shape
    slot_ids = np.arange(slots)
    state = codebook[slot_ids, truth].sum(axis=1)
    row = np.arange(len(truth))
    fixed = np.ones_like(initial, dtype=bool)
    fixed[np.arange(count), keys] = False
    fixed[np.arange(count), other] = False
    trace = {}

    for step in range(max(HORIZONS) + 1):
        if step in HORIZONS:
            scores = (state @ codebook.reshape(-1, state.shape[-1]).T).reshape(
                len(state), slots, ALPHABET
            )
            predicted = scores.argmax(axis=-1)
            correct = predicted == truth
            paired = correct[:count] & correct[count:]
            read = paired[np.arange(count), keys]
            unaffected = (predicted[:count] == predicted[count:]) | ~fixed
            trace[step] = {
                "per_key": [int(correct.sum()), int(correct.size)],
                "exact_state": [int(correct.all(axis=-1).sum()), len(correct)],
                "paired_query": [int(read.sum()), count],
                "paired_query_and_preservation": [
                    int((read & (paired | ~fixed).all(axis=-1)).sum()), count
                ],
                "side_effect_rate": [int((~unaffected).sum()), int(fixed.sum())],
                "drift_per_coordinate": float(np.mean(
                    (state - codebook[slot_ids, truth].sum(axis=1)) ** 2
                )),
            }
        if step == max(HORIZONS):
            break
        addr = np.tile(address[step], 2)
        table = (
            np.tile(scale[step], 2)[:, None] * np.arange(ALPHABET)
            + np.tile(bias[step], 2)[:, None]
        ) % ALPHABET
        state = apply(state, codebook[addr], table, temperature)
        truth[row, addr] = table[row, truth[row, addr]]
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--seed", type=int, nargs="+", default=[100, 101, 102])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    results = []
    for seed in args.seed:
        for slots in SLOTS:
            stream = episodes(seed, args.count, slots)
            for mode in MODES:
                codebook = codes(np.random.default_rng(seed + 500), mode, slots, WIDTH)
                for temperature in TEMPERATURES:
                    trace = run(codebook, stream, temperature)
                    results.append(dict(seed=seed, slots=slots, mode=mode,
                                        temperature=temperature, metrics=trace))
    args.output.write_text(json.dumps(dict(width=WIDTH, alphabet=ALPHABET, runs=results),
                                      indent=2) + "\n")


if __name__ == "__main__":
    main()
