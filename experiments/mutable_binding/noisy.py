"""Audit recurrent overwrites after bounded corruption of memory coordinates."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .benchmark import ALPHABET, HORIZONS, WIDTH, codes, episodes
from .certified import reconstruct_amp
from .channel import SparseChannelDecoder


def logsumexp2(terms):
    peak = max(terms)
    return peak + math.log2(math.fsum(2**(term - peak) for term in terms))


def log2_distance_bound(slots, width, distance, alphabet=ALPHABET):
    """Bound the probability that any distinct assignments are too close."""
    if not 0 <= distance <= width or slots < 1 or alphabet < 2:
        raise ValueError("Invalid register or Hamming distance")
    terms = []
    for changed in range(1, slots + 1):
        agree = math.log2(math.comb(2 * changed, changed)) - 2 * changed
        differ = math.log2(1 - 2**agree)
        tail = logsumexp2([
            math.log2(math.comb(width, k)) + k * differ + (width - k) * agree
            for k in range(distance + 1)
        ])
        log_count = (
            math.log2(math.comb(slots, changed))
            + changed * math.log2(alphabet * (alphabet - 1)) - 1
        )
        terms.append(log_count + tail)
    return min(0.0, logsumexp2(terms))


def run(codebook, stream, corruptions, radius, amplitude, seed, *,
        fallback_trim_after=None, fallback_channel=None, iterations=12):
    if not 0 <= corruptions <= radius:
        raise ValueError("The audit radius must cover the number of corruptions")
    initial, swapped, query, _, addresses, scales, biases = stream
    truth = np.concatenate((initial, swapped))
    count, slots = initial.shape
    keys = np.arange(slots)
    state = codebook[keys, truth].sum(axis=1)
    live = np.ones(len(state), dtype=bool)
    rng = np.random.default_rng(seed)
    trace = {}
    fallback_attempts = fallback_recoveries = fallback_reads = primary_reads = 0

    for step in range(HORIZONS[-1] + 1):
        if step in HORIZONS:
            assignment, found, _ = reconstruct_amp(state, codebook, 12)
            accepted = live & found
            correct = assignment == truth
            if not correct[accepted].all():
                raise AssertionError("A clean read returned an incorrect assignment")
            query_hits = (correct[np.arange(len(state)), np.tile(query, 2)] & accepted)
            trace[step] = {
                "paired_query": [int((query_hits[:count] & query_hits[count:]).sum()), count],
                "live_histories": int(live.sum()),
                "fallback_attempts": fallback_attempts,
                "fallback_recoveries": fallback_recoveries,
                "fallback_reads": fallback_reads,
                "primary_reads": primary_reads,
            }
        if step == HORIZONS[-1]:
            break

        active = np.flatnonzero(live)
        addressed = np.tile(addresses[step], 2)
        table = (
            np.tile(scales[step], 2)[:, None] * np.arange(ALPHABET)
            + np.tile(biases[step], 2)[:, None]
        ) % ALPHABET
        if len(active):
            # Draw the entire batch so conditions share noise wherever their histories overlap.
            if corruptions:
                coordinates = np.argpartition(
                    rng.random(state.shape), corruptions - 1, axis=-1,
                )[:, :corruptions]
                errors = amplitude * rng.choice((-1, 1), size=coordinates.shape)
                state[active[:, None], coordinates[active]] += errors[active]

            assignment, found, reads = reconstruct_amp(state[active], codebook, iterations, radius=radius)
            primary_reads += reads
            pending = np.flatnonzero(~found)
            if len(pending) and (fallback_trim_after is not None or fallback_channel is not None):
                uncertain = state[active[pending]]
                if fallback_channel is not None:
                    recovered, accepted, reads = fallback_channel(uncertain, 12)
                else:
                    recovered, accepted, reads = reconstruct_amp(
                        uncertain, codebook, 12, radius=radius, trim_after=fallback_trim_after,
                    )
                fallback_reads += reads
                assignment[pending[accepted]] = recovered[accepted]
                found[pending[accepted]] = True
                fallback_attempts += len(pending)
                fallback_recoveries += int(accepted.sum())
            accepted = active[found]
            live[active[~found]] = False
            recovered = assignment[found]
            if not np.array_equal(recovered, truth[accepted]):
                raise AssertionError("A corrupt state passed with an incorrect reconstruction")
            local_rows = np.arange(len(accepted))
            selected = addressed[accepted]
            recovered[local_rows, selected] = table[accepted, recovered[local_rows, selected]]
            state[accepted] = codebook[keys, recovered].sum(axis=1)

        row = np.arange(len(state))
        truth[row, addressed] = table[row, truth[row, addressed]]
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, nargs="+", default=[209, 210, 211])
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--compare-channels", action="store_true",
                        help="Compare plain AMP, trimming, and sparse-channel GAMP retries")
    policy.add_argument("--extended", action="store_true",
                        help="Measure plain AMP with a matched maximum of 24 rounds")
    policy.add_argument("--fallback-trim-after", type=int,
                        help="After standard AMP fails, retry with trimming from this round")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.fallback_trim_after is not None and not 1 <= args.fallback_trim_after <= 12:
        parser.error("--fallback-trim-after must be between 1 and 12")
    if args.count < 1:
        parser.error("--count must be positive")
    slots = 32
    report = dict(width=WIDTH, slots=slots, alphabet=ALPHABET, runs=[])
    for seed in args.seed:
        book = codes(np.random.default_rng(seed + 500), "pair", slots, WIDTH)
        stream = episodes(seed, args.count, slots)
        if args.compare_channels:
            conditions = [(4, amplitude, variant) for amplitude in (8, 10)
                          for variant in ("plain", "trim", "gamp")]
            offset = (seed % 3)
            conditions = conditions[offset:] + conditions[:offset]
        elif args.extended:
            conditions = [(4, amplitude, "extended") for amplitude in (8, 10)]
        elif args.fallback_trim_after is None:
            conditions = [(0, 0, "plain"), (1, 2, "plain"), (4, 2, "plain"), (4, 8, "plain")]
        else:
            conditions = [(4, 8, "trim")]
        for faults, amplitude, variant in conditions:
            trim = (args.fallback_trim_after or 5) if variant == "trim" else None
            start = perf_counter()
            channel = (SparseChannelDecoder(book, faults, (4, 8, 12), 0.15)
                       if variant == "gamp" else None)
            iterations = 24 if variant == "extended" else 12
            trace = run(book, stream, faults, faults, amplitude, seed + 1000,
                        fallback_trim_after=trim, fallback_channel=channel,
                        iterations=iterations)
            report["runs"].append(dict(
                seed=seed, corruptions=faults, amplitude=amplitude, policy=variant,
                primary_rounds=iterations,
                fallback_trim_after=trim, cpu_seconds=perf_counter() - start,
                prior_magnitudes=[4, 8, 12] if channel else [],
                damping=channel.damping if channel else None,
                log2_failure_bound=log2_distance_bound(slots, WIDTH, 2*faults),
                metrics=trace,
            ))
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(seed, faults, amplitude, variant, trace[128], flush=True)



if __name__ == "__main__":
    main()
