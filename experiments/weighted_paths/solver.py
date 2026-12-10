"""Two-hop weighted path solver and binding benchmark."""

import argparse
import hashlib
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np


MATCH_THRESHOLD = 0.75

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = Path(__file__).with_name("transition.json")
CITY = r"[A-Za-z][A-Za-z0-9_-]*"
START = re.compile(rf"Poczatek: ({CITY})\.")
EDGE = re.compile(rf"({CITY}) -> ({CITY}) \(\+([0-7]) zl\)\.")
PAIR = rf"\(({CITY}), ([0-9]|1[0-4])\)"
QUERY = re.compile(rf"Compare {PAIR} vs {PAIR}\s*(?:->|\?)?")
WIDTH = 1024


def parse_graph(text):
    sentences = text.strip().split(".")
    start = START.fullmatch(sentences[0].strip() + ".")
    if not start or sentences[-1].strip() or len(sentences) < 3:
        raise ValueError("Expected 'Poczatek: City.' followed by directed edges")
    edges = []
    for sentence in sentences[1:-1]:
        match = EDGE.fullmatch(sentence.strip() + ".")
        if not match:
            raise ValueError(f"Invalid edge {sentence.strip()!r}")
        source, target, weight = match.groups()
        edges.append((source, target, int(weight)))
    return start[1], edges


def parse_query(text):
    match = QUERY.fullmatch(text.strip())
    if not match:
        raise ValueError("Expected 'Compare (City, cost) vs (City, cost) ->'")
    left, first, right, second = match.groups()
    if (left, first) == (right, second):
        raise ValueError("Comparison requires two different pairs")
    return (left, int(first)), (right, int(second))


@lru_cache(maxsize=256)
def code(label, width):
    seed = int.from_bytes(hashlib.sha256(label.encode("ascii")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return (2 * rng.integers(0, 2, width, dtype=np.int16) - 1).astype(np.float32)


class Solver:
    def __init__(self, transition, width=WIDTH, mode="hadamard"):
        if width < 1:
            raise ValueError("State width must be positive")
        if mode not in ("hadamard", "additive"):
            raise ValueError("Unknown binding mode")
        if (len(transition) != 8 or any(
            len(row) != 8 or any(type(v) is not int or not 0 <= v <= 14 for v in row)
            for row in transition
        )):
            raise ValueError("Expected an 8 by 8 transition table with costs in 0..14")
        self.transition = transition
        self.width = width
        self.mode = mode
        self.values = np.stack([code(f"cost:{value}", width) for value in range(15)])

    def bind(self, city, amount):
        key = code(f"city:{city}", self.width)
        if self.mode == "hadamard":
            return key * self.values[amount]
        return key + self.values[amount]

    def read(self, state, city):
        key = code(f"city:{city}", self.width)
        if self.mode == "hadamard":
            return np.sum(self.values * (state * key), axis=1) / self.width
        return (np.sum(self.values * state, axis=1) + np.dot(key, state)) / (2 * self.width)

    def advance(self, state, edges):
        reads = {city: self.read(state, city)[:8] for city in {src for src, _, _ in edges}}
        frontier = {
            (dst, self.transition[cost][weight])
            for src, dst, weight in edges
            for cost in np.flatnonzero(reads[src] > MATCH_THRESHOLD)
        }
        next_state = np.zeros(self.width, dtype=np.float32)
        for city, cost in frontier:
            next_state += self.bind(city, cost)
        return next_state

    def think(self, start, edges):
        state = self.bind(start, 0)
        for _ in range(2):
            state = self.advance(state, edges)
        return state

    def compare(self, state, query, *, require_unique=False):
        options = parse_query(query)
        scores = [float(self.read(state, city)[amount]) for city, amount in options]
        if require_unique:
            matches = [option for option, score in zip(options, scores) if score > MATCH_THRESHOLD]
            return matches[0] if len(matches) == 1 else None
        if scores[0] == scores[1]:
            return None
        return options[int(scores[1] > scores[0])]


def rows(split):
    for branches in (1, 2, 4):
        path = ROOT / f"data/weighted_paths/b{branches}/{split}.json"
        for row in json.loads(path.read_text(encoding="utf-8")):
            yield branches, row


def fit_transition():
    counts = [[Counter() for _ in range(8)] for _ in range(8)]
    for _, row in rows("train"):
        start, edges = parse_graph(row["question"])
        first, second = [
            {city: int(cost) for city, cost in re.findall(PAIR, step)}
            for step in row["steps"]
        ]
        for source, target, weight in edges:
            if source == start:
                counts[0][weight][first[target]] += 1
            elif source in first and target in second:
                counts[first[source]][weight][second[target]] += 1
    if any(len(count) != 1 for row in counts for count in row):
        raise ValueError("Training data does not define a deterministic transition for all inputs")
    return [[count.most_common(1)[0][0] for count in row] for row in counts]


def swap_endpoints(edges, left, right):
    rename = {left: right, right: left}
    # Exchange the complete routes by moving their endpoint labels.
    return [(src, rename.get(dst, dst), weight) for src, dst, weight in edges]


def evaluate(solver):
    metrics = {}
    examples = []
    for branches, row in rows("val"):
        start, edges = parse_graph(row["question"])
        state = solver.think(start, edges)
        answer = row["answer"].removeprefix(row["query"] + " ")
        left, right = parse_query(row["query"])
        if answer == f"({right[0]}, {right[1]})":
            expected = right
        elif answer == f"({left[0]}, {left[1]})":
            expected = left
        else:
            raise ValueError(f"Invalid answer {answer!r}")
        examples.append((branches, row, start, edges, state, expected, left, right))

    def record(group, hit):
        counts = metrics.setdefault(group, {"correct": 0, "total": 0})
        counts["correct"] += int(hit)
        counts["total"] += 1

    for idx, (branches, row, start, edges, state, expected, left, right) in enumerate(examples):
        predicted = solver.compare(state, row["query"])
        for group in ("all", f"b{branches}", f"b{branches}/{row['case_type']}"):
            record(group, predicted == expected)
        record("unique_match", solver.compare(state, row["query"], require_unique=True)
               == expected)
        shuffled = examples[(idx + 1) % len(examples)][4]
        record("shuffled_state", solver.compare(shuffled, row["query"]) == expected)
        if row["case_type"] == "trap_fin":
            swapped = solver.think(start, swap_endpoints(edges, left[0], right[0]))
            flipped = right if expected == left else left
            record("counterfactual_pair", predicted == expected
                   and solver.compare(swapped, row["query"]) == flipped)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit", help="Fit transitions on the training traces")
    fit.add_argument("output", type=Path)
    for name in ("solve", "evaluate"):
        command = sub.add_parser(name)
        command.add_argument("--transition", type=Path, default=ARTIFACT)
        command.add_argument("--width", type=int, default=WIDTH)
        if name == "solve":
            command.add_argument("graph", type=Path, help="ASCII graph text file")
            command.add_argument("query", nargs="?", help="Comparison, or read it from stdin after thinking")
    args = parser.parse_args()
    try:
        if args.command == "fit":
            args.output.write_text(json.dumps(fit_transition()) + "\n", encoding="ascii")
            return
        transition = json.loads(args.transition.read_text(encoding="ascii"))
        if args.command == "solve":
            solver = Solver(transition, args.width)
            state = solver.think(*parse_graph(args.graph.read_text(encoding="ascii")))
            query = args.query if args.query is not None else input()
            answer = solver.compare(state, query, require_unique=True)
            if answer is None:
                parser.exit(1, "The state does not identify a unique matching option.\n")
            print(f"({answer[0]}, {answer[1]})")
        else:
            report = {"width": args.width}
            for mode in ("hadamard", "additive"):
                report[mode] = evaluate(Solver(transition, args.width, mode))
            print(json.dumps(report, indent=2))
    except (ValueError, EOFError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
