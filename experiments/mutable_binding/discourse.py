"""Isolate sentence boundaries and error sources in the language reader."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..weighted_paths.pilot import REVISIONS
from .benchmark import WIDTH, codes
from .certified import reconstruct_amp, run
from .language import (
    CHALLENGE_TEMPLATES, KEYS, ROUNDS, PointerReader, actions_split, commands, fit,
    language_streams, packed_pair_accuracy, predict, training_commands,
)


TRAIN_CLAUSES = (
    ("Use {a} times the old value of {key}", "add {b} and keep the result"),
    ("For {key}, reserve {b} as the addition",
     "multiply the stored value by {a} and add the reserved amount"),
)
TEST_CLAUSES = (
    ("Find {a} times the old value of {key}", "add {b} to the product and store it back"),
    ("Take {b} as the increment for {key}",
     "multiply its current value by {a} before adding that increment"),
    ("Compute the product of the current value at {key} and {a}",
     "add {b} to it and write the result there"),
)


def discourse_forms(clauses, boundary):
    join = "; then " if boundary == "joined" else ". Then "
    return tuple(join.join(parts) + "." for parts in clauses)


def training_examples(triples, variant):
    texts, labels = training_commands(triples, True, True, True, True)
    if variant != "base":
        by_boundary = {name: discourse_forms(TRAIN_CLAUSES, name)
                       for name in ("joined", "split")}
        # Keep two common forms per triple. Vary only the boundary in the two replacements.
        for idx in range(0, len(triples), 2):
            boundary = ("split" if idx % 4 else "joined") if variant == "mixed" else variant
            texts[4*idx + 2:4*idx + 4] = commands(triples[idx:idx+1], by_boundary[boundary])
    return texts, labels


def field_controls(predicted, truth):
    address = predicted.copy()
    address[..., 0] = truth[..., 0]
    roles = predicted.copy()
    roles[..., 1:] = truth[..., 1:]
    return {"given_key": address, "given_roles": roles}


def evaluate_rollouts(predictions, triples, count, report, output):
    for seed in (218, 219, 220):
        book = codes(np.random.default_rng(seed + 500), "pair", len(KEYS), WIDTH)
        oracle = None
        for pool, predicted in predictions.items():
            stream, decoded = language_streams(seed, count, triples, predicted)
            if oracle is None:
                oracle = run(book, stream, ROUNDS, False, reconstruct_amp)
            packed = packed_pair_accuracy(stream, decoded)
            controls = {}
            for name, fixed in field_controls(predicted, triples).items():
                _, actions = language_streams(seed, count, triples, fixed)
                controls[name] = packed_pair_accuracy(stream, actions)
            if all(np.array_equal(a, b) for a, b in zip(stream[4:], decoded)):
                hybrid = oracle
            else:
                hybrid = run(book, stream[:4] + decoded, ROUNDS, False, reconstruct_amp,
                             expected_actions=stream[4:])
            report["runs"].append(dict(
                seed=seed, pool=pool, oracle=oracle, packed=packed, hybrid=hybrid, **controls,
            ))
            print(seed, pool, oracle[128]["paired_query"], packed[128],
                  hybrid[128]["paired_query"], flush=True)
            output.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", choices=("base", "joined", "split", "mixed"), required=True)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.epochs, args.count) <= 0:
        parser.error("Epochs and episode count must be positive")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = str(args.local or "EleutherAI/pythia-31m")
    revision = REVISIONS["pythia-31m"]
    torch.manual_seed(args.seed)
    lm = AutoModelForCausalLM.from_pretrained(source, revision=revision)
    model = PointerReader(lm.base_model.float()).to(device)
    del lm
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    tokenizer.pad_token = tokenizer.eos_token
    train, test = actions_split()
    examples = training_examples(train, args.training)
    report = dict(model="EleutherAI/pythia-31m", revision=revision, seed=args.seed,
                  training=args.training, epochs=args.epochs, training_prompts=len(examples[0]),
                  parser={}, runs=[])
    report["training_tokens_per_epoch"] = fit(
        model, tokenizer, train, args.epochs, 128, device, True, examples=examples,
    )
    predictions = {}
    pools = {variant: discourse_forms(TEST_CLAUSES, variant) for variant in ("joined", "split")}
    pools["challenge"] = CHALLENGE_TEMPLATES
    for pool, templates in pools.items():
        predictions[pool], report["parser"][pool] = predict(
            model, tokenizer, test, templates, 128, device,
        )
        print(pool, report["parser"][pool], flush=True)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    joined, split = predictions["joined"], predictions["split"]
    report["paired_boundary"] = {
        "total": int(joined.shape[0] * joined.shape[1]),
        "both_correct": int(((joined == test) & (split == test)).all(-1).sum()),
        "same_prediction": int((joined == split).all(-1).sum()),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not args.diagnostics_only:
        evaluate_rollouts({
            "matched_boundaries": np.concatenate((joined, split)),
            "challenge": predictions["challenge"],
        }, test, args.count, report, args.output)


if __name__ == "__main__":
    main()
