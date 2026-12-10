"""Fit the best real linear map for a key-local cyclic shift."""

import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import ALPHABET, codes


def fit(codebook):
    bank = codebook.astype(np.float64)
    centered = bank - bank.mean(axis=1, keepdims=True)
    desired = np.zeros_like(centered)
    desired[0] = np.roll(centered[0], -1, axis=0) - centered[0]
    slots, alphabet, width = centered.shape
    x = centered.reshape(slots * alphabet, width)
    y = desired.reshape(x.shape)
    update, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-10)
    fitted = (x @ update).reshape(desired.shape)
    signal = np.linalg.norm(desired)
    return {
        "span_rank": int(rank),
        "relative_target_error": float(np.linalg.norm(fitted[0] - desired[0]) / signal),
        "relative_collateral_change": float(np.linalg.norm(fitted[1:]) / signal),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    slots = 16
    runs = []
    for seed in (200, 201, 202):
        for width in (64, 128, 192, 256, 320):
            for mode in ("pair", "hadamard"):
                bank = codes(np.random.default_rng(seed), mode, slots, width)
                runs.append(dict(seed=seed, width=width, mode=mode, **fit(bank)))
    result = dict(slots=slots, alphabet=ALPHABET, exact_dimension=slots * (ALPHABET - 1),
                  runs=runs)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
