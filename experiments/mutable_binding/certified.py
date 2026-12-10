"""Audit a mutable vector memory by reconstructing its exact integer codeword."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .benchmark import ALPHABET, HORIZONS, WIDTH, apply, codes, episodes


def log2_collision_bound(slots, width, alphabet=ALPHABET):
    """Union bound for an independent bipolar code for each key-value pair."""
    log_terms = []
    for changed in range(1, slots + 1):
        log_probability = math.log2(math.comb(2 * changed, changed)) - 2 * changed
        log_count = (
            math.log2(math.comb(slots, changed))
            + changed * math.log2(alphabet * (alphabet - 1)) - 1
        )
        log_terms.append(log_count + width * log_probability)
    peak = max(log_terms)
    return min(0.0, peak + math.log2(sum(2 ** (term - peak) for term in log_terms)))


def reconstruct(state, codebook, sweeps):
    """Propose a full assignment by coordinate descent and check exact equality."""
    slots, alphabet, width = codebook.shape
    row = np.arange(len(state))
    assignment = (state @ codebook.reshape(-1, width).T).reshape(
        len(state), slots, alphabet
    ).argmax(axis=-1)
    residual = state - codebook[np.arange(slots), assignment].sum(axis=1)
    calls = len(state) * slots
    for _ in range(sweeps):
        active = row[np.any(residual != 0, axis=-1)]
        if len(active) == 0:
            break
        for slot, bank in enumerate(codebook):
            old = assignment[active, slot]
            with_old = residual[active] + bank[old]
            scores = with_old @ bank.T
            new = scores.argmax(axis=-1)
            better = scores[np.arange(len(active)), new] > scores[np.arange(len(active)), old]
            new = np.where(better, new, old)
            residual[active] = with_old - bank[new]
            assignment[active, slot] = new
        calls += len(active) * slots
    return assignment, np.all(residual == 0, axis=-1), calls


def reconstruct_amp(state, codebook, iterations, *, radius=0, trim_after=None):
    """Propose section-wise assignments with approximate message passing."""
    slots, alphabet, width = codebook.shape
    if trim_after is not None and not 0 <= radius < width:
        raise ValueError("Trimming must leave at least one coordinate")
    scale = np.float32(math.sqrt(width))
    design = codebook.reshape(-1, width) / scale
    observed = state / scale
    beta = np.zeros((len(state), slots * alphabet), dtype=np.float32)
    residual = observed.copy()
    assignment = np.zeros((len(state), slots), dtype=np.intp)
    found = np.zeros(len(state), dtype=bool)
    calls = 0

    for step in range(1, iterations + 1):
        active = np.flatnonzero(~found)
        if len(active) == 0:
            break
        projected = residual[active]
        if radius and trim_after is not None and step >= trim_after:
            # Remove the largest residual coordinates from the proposal only.
            tails = np.argpartition(np.abs(projected), -radius, axis=-1)[:, -radius:]
            projected[np.arange(len(active))[:, None], tails] = 0
            variance = np.sum(projected**2, axis=-1, keepdims=True) / (width - radius)
        else:
            variance = np.mean(projected**2, axis=-1, keepdims=True)
        noise = np.maximum(variance, 1e-5)
        score = ((beta[active] + projected @ design.T) / noise).reshape(
            len(active), slots, alphabet
        )
        probability = np.exp(score - score.max(axis=-1, keepdims=True))
        probability /= probability.sum(axis=-1, keepdims=True)
        assignment[active] = probability.argmax(axis=-1)
        reconstructed = codebook[np.arange(slots), assignment[active]].sum(axis=1)
        mismatch = reconstructed != state[active]
        found[active] = (mismatch.sum(axis=-1) <= radius if radius else
                         ~mismatch.any(axis=-1))
        beta[active] = probability.reshape(len(active), -1)
        divergence = (slots - np.sum(beta[active] ** 2, axis=-1, keepdims=True)) / noise
        residual[active] = observed[active] - beta[active] @ design + (
            divergence / width
        ) * residual[active]
        calls += len(active) * slots
    return assignment, found, calls


def run(codebook, stream, iterations, fallback, decode=reconstruct, *,
        commit_uncertified=False, expected_actions=None):
    initial, swapped, query, _, addresses, scales, biases = stream
    truth = np.concatenate((initial, swapped))
    expected = truth.copy() if expected_actions is not None else truth
    count, slots = initial.shape
    state = codebook[np.arange(slots), truth].sum(axis=1)
    live = np.ones(2 * count, dtype=bool)
    clean_history = live.copy()
    always_write = fallback or commit_uncertified
    work = 0
    trace = {}

    for step in range(HORIZONS[-1] + 1):
        if step in HORIZONS:
            assigned, found, _ = decode(state, codebook, iterations)
            valid = found & clean_history
            correct = assigned == expected
            predicted = correct[np.arange(len(truth)), np.tile(query, 2)]
            paired = predicted[:count] & predicted[count:]
            covered = valid[:count] & valid[count:]
            if not always_write and not np.array_equal(assigned[valid], truth[valid]):
                raise AssertionError("A certified history reached an incorrect state")
            trace[step] = {
                "paired_query": [int((paired if always_write else paired & covered).sum()), count],
                "certified_pairs": [int(covered.sum()), count],
                "paired_exact_state": [
                    int((correct.all(axis=-1)[:count] & correct.all(axis=-1)[count:]).sum()),
                    count,
                ],
                "scored_key_reads": work,
            }
        if step == HORIZONS[-1]:
            break
        active = np.flatnonzero(live)
        addressed = np.tile(addresses[step], 2)
        table = (
            np.tile(scales[step], 2)[:, None] * np.arange(ALPHABET)
            + np.tile(biases[step], 2)[:, None]
        ) % ALPHABET
        if fallback:
            state = apply(state, codebook[addressed], table, 0)
            work += len(state)
        elif len(active):
            assigned, found, calls = decode(state[active], codebook, iterations)
            work += calls
            clean_history[active[~found]] = False
            if commit_uncertified:
                accepted = active
            else:
                live[active[~found]] = False
                accepted = active[found]
                assigned = assigned[found]
            address = addressed[accepted]
            old = assigned[np.arange(len(accepted)), address]
            state[accepted] += codebook[address, table[accepted, old]] - codebook[address, old]
        row = np.arange(len(truth))
        truth[row, addressed] = table[row, truth[row, addressed]]
        if expected_actions is not None:
            gold_key, gold_scale, gold_bias = (np.tile(field[step], 2) for field in expected_actions)
            expected[row, gold_key] = (
                gold_scale * expected[row, gold_key] + gold_bias
            ) % ALPHABET
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--amp", action="store_true", help="Run the AMP decoder comparison")
    parser.add_argument("--commit-uncertified", action="store_true",
                        help="Always accept proposals with the four-sweep coordinate decoder")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    runs = []
    if args.amp and args.commit_uncertified:
        parser.error("Choose either --amp or --commit-uncertified")
    for seed in (200, 201, 202):
        for slots in ((16,) if args.commit_uncertified else (8, 16, 32)):
            stream = episodes(seed, args.count, slots)
            for mode in ("pair", "hadamard"):
                bank = codes(np.random.default_rng(seed + 500), mode, slots, WIDTH)
                configs = (
                    [(False, 4), (False, 12)] if args.amp else
                    [(True, 4), (False, 1), (False, 4)]
                )
                decoder = reconstruct_amp if args.amp else reconstruct
                if args.commit_uncertified:
                    configs = [(False, 4)]
                for local_write, iterations in configs:
                    trace = run(bank, stream, iterations, local_write, decoder,
                                commit_uncertified=args.commit_uncertified)
                    runs.append(dict(seed=seed, slots=slots, mode=mode, sweeps=iterations,
                                     local_write=local_write, metrics=trace))
                print(seed, slots, mode, flush=True)
    bounds = {n: log2_collision_bound(n, WIDTH) for n in (8, 16, 32)}
    args.output.write_text(json.dumps(dict(width=WIDTH, decoder="amp" if args.amp else "coordinate_descent",
                                          commit_uncertified=args.commit_uncertified,
                                          log2_union_bound_pair=bounds,
                                          runs=runs), indent=2) + "\n")


if __name__ == "__main__":
    main()
