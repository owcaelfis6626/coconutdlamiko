"""Use private coordinates to constrain proposals in a shared vector memory."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .benchmark import ALPHABET, HORIZONS, WIDTH, codes, episodes
from .certified import reconstruct_amp, run


SLOTS = 32


def signature_codebook(rng, mode, slots, width, bits):
    shared = width - slots * bits
    if bits < 1 or shared < 1:
        raise ValueError("The signature must leave room for shared coordinates")
    bank = np.zeros((slots, ALPHABET, width), dtype=np.float32)
    bank[..., :shared] = codes(rng, mode, slots, shared)
    signs = 2 * ((np.arange(ALPHABET)[:, None] >> np.arange(bits)) & 1) - 1
    for key in range(slots):
        start = shared + key * bits
        bank[key, :, start:start + bits] = signs
    return bank


def signature_collision_bound(slots, width, bits):
    """Code-wide collision bound for independent codes in the shared block."""
    sizes = np.bincount(np.arange(ALPHABET) % (1 << bits))
    pairs = int(np.dot(sizes, sizes - 1))
    if pairs == 0:
        return None
    d_shared = width - slots * bits
    terms = [
        math.log2(math.comb(slots, r)) + r * math.log2(pairs) - 1
        + d_shared * (math.log2(math.comb(2 * r, r)) - 2 * r)
        for r in range(1, slots + 1)
    ]
    peak = max(terms)
    return min(0.0, peak + math.log2(sum(2 ** (term - peak) for term in terms)))


def fingerprints(book):
    weights = 5 ** np.arange(min(book.shape[-1], 16), dtype=np.int64)
    return book[..., :len(weights)].astype(np.int64) @ weights, weights


def repair_assignment(book, state, assignment, allowed, sketch=None):
    """Find an exact correction changing at most two signature-compatible values."""
    slots, alphabet, _ = book.shape
    keys = np.arange(slots)
    fingerprints_by_value, weights = fingerprints(book) if sketch is None else sketch
    old = fingerprints_by_value[keys, assignment]
    target = int(state[:len(weights)] @ weights) - int(old.sum())
    candidates = allowed & (np.arange(alphabet) != assignment[:, None])
    slot_ids, values = np.nonzero(candidates)
    delta = (fingerprints_by_value[slot_ids, values] - old[slot_ids]).tolist()
    lookup = {}
    for idx, difference in enumerate(delta):
        lookup.setdefault(difference, []).append(idx)

    def verify(changes):
        repaired = assignment.copy()
        repaired[slot_ids[changes]] = values[changes]
        if np.array_equal(book[keys, repaired].sum(axis=0), state):
            return repaired
        return None

    for idx in lookup.get(target, ()):
        repaired = verify([idx])
        if repaired is not None:
            return repaired
    for idx, difference in enumerate(delta):
        for other in lookup.get(target - difference, ()):
            if idx < other and slot_ids[idx] != slot_ids[other]:
                repaired = verify([idx, other])
                if repaired is not None:
                    return repaired
    return None


def commit_one_edit(book, state, assignment, reconstructed, row, key, value):
    edited = reconstructed[row] + book[key, value] - book[key, assignment[row, key]]
    exact = (edited == state[row]).all(axis=-1)
    matches = np.flatnonzero(exact)
    accepted, first = np.unique(row[matches], return_index=True)
    matches = matches[first]
    assignment[accepted, key[matches]] = value[matches]
    recovered = np.zeros(len(state), dtype=bool)
    recovered[accepted] = True
    return recovered


def repair_one_batch(book, state, assignment, allowed, reconstructed, sketch):
    """Update proposals in place only after exact reconstruction of a one-key edit."""
    fingerprints_by_value, weights = sketch
    old = fingerprints_by_value[np.arange(book.shape[0]), assignment]
    target = (state - reconstructed)[:, :len(weights)] @ weights
    delta = fingerprints_by_value - old[..., None]
    row, key, value = np.nonzero((delta == target[:, None, None]) & allowed)
    return commit_one_edit(book, state, assignment, reconstructed, row, key, value)


def index_edits(sketch):
    values, _ = sketch
    slots, alphabet = values.shape
    old, new = np.nonzero(~np.eye(alphabet, dtype=bool))
    delta = (values[:, new] - values[:, old]).ravel()
    order = np.argsort(delta, kind="stable")
    return (delta[order], np.repeat(np.arange(slots), len(old))[order],
            np.tile(old, slots)[order], np.tile(new, slots)[order])


def repair_one_indexed(book, state, assignment, allowed, reconstructed, weights, index):
    scores, keys, old_values, new_values = index
    target = ((state - reconstructed)[:, :len(weights)] @ weights).astype(np.int64)
    left = np.searchsorted(scores, target, side="left")
    counts = np.searchsorted(scores, target, side="right") - left
    row = np.repeat(np.arange(len(counts)), counts)
    offset = np.arange(len(row)) - np.repeat(counts.cumsum() - counts, counts)
    match = left[row] + offset
    key, old, new = keys[match], old_values[match], new_values[match]
    fits = (assignment[row, key] == old) & allowed[row, key, new]
    return commit_one_edit(
        book, state, assignment, reconstructed, row[fits], key[fits], new[fits],
    )


class SignatureDecoder:
    def __init__(self, book, bits, restrict=True, repair_at=(), *, repair_policy="two", prune_reverse=False):
        self.book = book
        self.bits = bits
        self.restrict = restrict
        self.repair_at = frozenset(repair_at)
        self.repair_policy = repair_policy
        self.prune_reverse = prune_reverse
        self.forward_rows = 0
        self.reverse_rows = 0
        self.repair_attempts = 0
        self.recovered = 0
        self.sketch = fingerprints(book) if self.repair_at else None
        self.edit_index = index_edits(self.sketch) if self.repair_at and repair_policy == "indexed" else None
        self.slots, self.alphabet, width = book.shape
        self.shared = width - self.slots * bits
        self.scale = np.float32(math.sqrt(self.shared))
        self.design = np.ascontiguousarray(book[..., :self.shared].reshape(-1, self.shared)) / self.scale

    def __call__(self, state, book, iterations):
        if book is not self.book:
            raise ValueError("Decoder and memory must use the same codebook")
        local = state[:, self.shared:].reshape(-1, self.slots, self.bits)
        bit_weights = 1 << np.arange(self.bits)
        groups = ((local > 0) * bit_weights).sum(axis=-1)
        allowed = groups[..., None] == np.arange(self.alphabet) % (1 << self.bits)
        if not self.restrict:
            allowed[:] = True
        live = np.all(np.abs(local) == 1, axis=(1, 2)) & allowed.any(-1).all(-1)
        chosen = np.zeros((len(state), self.slots), dtype=np.intp)
        observed = state[:, :self.shared] / self.scale
        residual = observed.copy()
        beta = np.zeros((len(state), self.slots * self.alphabet), dtype=np.float32)
        accepted = np.zeros(len(state), dtype=bool)
        calls = 0
        for step in range(1, iterations + 1):
            active = np.flatnonzero(live & ~accepted)
            if not len(active):
                break
            calls += len(active) * self.slots
            r = residual[active]
            noise = np.maximum(np.mean(r * r, -1, keepdims=True), 1e-5)
            logits = ((beta[active] + r @ self.design.T) / noise).reshape(
                len(active), self.slots, self.alphabet
            )
            logits = np.where(allowed[active], logits, -np.inf)
            chosen[active] = logits.argmax(-1)
            reconstructed = book[np.arange(self.slots), chosen[active]].sum(1)
            accepted[active] = (reconstructed == state[active]).all(-1)
            if step in self.repair_at:
                remaining = ~accepted[active]
                pending = active[remaining]
                self.repair_attempts += len(pending)
                if self.repair_policy in ("one", "indexed"):
                    proposals = chosen[pending]
                    inputs = (book, state[pending], proposals, allowed[pending], reconstructed[remaining])
                    recovered = (
                        repair_one_batch(*inputs, self.sketch) if self.edit_index is None else
                        repair_one_indexed(*inputs, self.sketch[1], self.edit_index)
                    )
                    chosen[pending[recovered]] = proposals[recovered]
                    accepted[pending[recovered]] = True
                    self.recovered += int(recovered.sum())
                else:
                    for idx in pending:
                        repaired = repair_assignment(
                            book, state[idx], chosen[idx], allowed[idx], self.sketch
                        )
                        if repaired is not None:
                            chosen[idx] = repaired
                            accepted[idx] = True
                            self.recovered += 1
            if self.prune_reverse:
                if step == iterations:
                    break
                pending = ~accepted[active]
                if not pending.any():
                    break
                if not pending.all():
                    active = active[pending]
                    logits = logits[pending]
                    noise = noise[pending]
                    r = r[pending]
            self.reverse_rows += len(active)
            p = np.exp(logits - logits.max(-1, keepdims=True))
            p = (p / p.sum(-1, keepdims=True)).reshape(len(active), -1)
            beta[active] = p
            divergence = (self.slots - (p * p).sum(-1, keepdims=True)) / noise
            residual[active] = observed[active] - p @ self.design + (
                divergence / self.shared
            ) * r
        self.forward_rows += calls // self.slots
        return chosen, accepted, calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--bits", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--repair", action="store_true",
                        help="Attempt exact two-key recovery on the final round")
    parser.add_argument("--repair-rounds", type=int, nargs="+",
                        help="Attempt exact two-key recovery on specified rounds")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-reverse", action="store_true",
                            help="Compare indexed repair with and without pruning reverse projections")
    comparison.add_argument("--compare-indexed", action="store_true",
                            help="Compare unmodified AMP, batched repair, and indexed repair")
    comparison.add_argument("--compare-batched", action="store_true",
                        help="Measure plain, one-key batched, and two-key repair on the same streams")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="Reuse an already measured fully shared baseline")
    parser.add_argument("--seeds", nargs="+", type=int, default=[200, 201, 202])
    parser.add_argument("--blind", action="store_true",
                        help="Also test the first signature layout without masking candidates")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1 or args.rounds < 1 or any(n not in (1, 2, 3) for n in args.bits):
        parser.error("Use positive episode and round counts and 1–3 signature bits")
    repair_at = args.repair_rounds or ([args.rounds] if args.repair else [])
    if any(n < 1 or n > args.rounds for n in repair_at):
        parser.error("Repair rounds must fall within the decoder's round budget")
    report = dict(width=WIDTH, slots=SLOTS, rounds=args.rounds, count=args.count, runs=[])
    settings = [(bits, True, "two" if repair_at else "none", False)
                for bits in (args.bits if args.skip_baseline else (0, *args.bits))]
    compare = args.compare_batched or args.compare_indexed or args.compare_reverse
    if compare:
        if not repair_at:
            parser.error("Repair comparisons need a repair round")
        policies = ("none", "one", "indexed" if args.compare_indexed else "two")
        settings = [(bits, True, policy, False) for bits in args.bits for policy in policies]
        if args.compare_reverse:
            settings = [(bits, True, "indexed", prune)
                        for bits in args.bits for prune in (False, True)]
    if args.blind:
        settings.append((args.bits[0], False, "two" if repair_at else "none", False))
    for index, seed in enumerate(args.seeds):
        stream = episodes(seed, args.count, SLOTS)
        # Rotate policy order to reduce timing bias from CPU warm-up and drift.
        rotation = index % len(settings) if compare else 0
        for bits, restrict, policy, prune in settings[rotation:] + settings[:rotation]:
            book = (signature_codebook(np.random.default_rng(seed + 500), "pair",
                                       SLOTS, WIDTH, bits) if bits else
                    codes(np.random.default_rng(seed + 500), "pair", SLOTS, WIDTH))
            start = perf_counter()
            rounds = repair_at if bits and policy != "none" else ()
            decoder = (SignatureDecoder(book, bits, restrict, rounds, repair_policy=policy,
                                        prune_reverse=prune)
                       if bits else reconstruct_amp)
            trace = run(book, stream, args.rounds, False, decoder)
            latest = trace[HORIZONS[-1]]
            dense_projection_macs = latest["scored_key_reads"] * ALPHABET * (
                WIDTH - bits * SLOTS
            ) * 2
            work = {"dense_projection_macs": dense_projection_macs}
            if args.compare_reverse:
                work = {
                    "forward_rows": decoder.forward_rows,
                    "reverse_rows": decoder.reverse_rows,
                    "timed_projection_macs": (decoder.forward_rows + decoder.reverse_rows)
                    * SLOTS * ALPHABET * decoder.shared,
                }
            report["runs"].append(dict(
                seed=seed, bits=bits, restrict=restrict, shared=WIDTH - bits * SLOTS,
                log2_collision_bound=signature_collision_bound(SLOTS, WIDTH, bits),
                cpu_seconds=perf_counter() - start, prune_reverse=prune, **work,
                repair_at=rounds, repair_policy=policy if bits else "none",
                repair_attempts=decoder.repair_attempts if bits else 0,
                recovered_proposals=decoder.recovered if bits else 0,
                metrics=trace,
            ))
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(seed, bits, restrict, policy, prune, latest["paired_query"],
                  latest["scored_key_reads"], flush=True)


if __name__ == "__main__":
    main()
