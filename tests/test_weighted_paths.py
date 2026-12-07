import json
import re
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAIR = r"\((\w+), (\d+)\)"


def states(text):
    return [(node, int(amount)) for node, amount in re.findall(PAIR, text)]


class WeightedPathsTest(unittest.TestCase):
    def test_splits(self):
        for branches in (1, 2, 4):
            seen = set()
            for split, size in (("train", 20000), ("val", 1000)):
                with (ROOT / f"data/weighted_paths/b{branches}/{split}.json").open() as f:
                    rows = json.load(f)
                self.assertEqual(len(rows), size)
                counts = Counter()
                for row in rows:
                    self.assertTrue(all(value.isascii() for value in (
                        row["question"], *row["steps"], row["query"], row["answer"]
                    )))
                    sentences = row["question"].removesuffix(".").split(". ")
                    self.assertEqual(sentences[0], "Poczatek: Start")
                    edges = []
                    for sentence in sentences[1:]:
                        src, dst, weight = re.fullmatch(
                            r"(\w+) -> (\w+) \(\+([0-7]) zl\)", sentence
                        ).groups()
                        edges.append((src, dst, int(weight)))
                    graph = tuple(sorted(edges))
                    self.assertNotIn(graph, seen)
                    seen.add(graph)
                    self.assertIn(len(edges) - 2 * branches, (2, 3))
                    mids = {dst: w for src, dst, w in edges if src == "Start"}
                    paths = {dst: (mids[src], w) for src, dst, w in edges if src in mids}
                    totals = {dst: sum(ws) for dst, ws in paths.items()}
                    self.assertEqual((len(mids), len(paths), len(set(totals.values()))),
                                     (branches,) * 3)
                    self.assertEqual([sorted(states(s)) for s in row["steps"]],
                                     [sorted(mids.items()), sorted(totals.items())])
                    self.assertRegex(row["query"], rf"^Compare {PAIR} vs {PAIR} ->$")
                    left, right = states(row["query"])
                    self.assertTrue(row["answer"].startswith(row["query"] + " "))
                    correct, = states(row["answer"][len(row["query"]):])
                    self.assertIn(correct, (left, right))
                    good, amount = correct
                    self.assertEqual(totals[good], amount)
                    bad, wrong = right if left == correct else left
                    self.assertNotEqual(totals.get(bad), wrong)
                    case = row["case_type"]
                    if case == "node_ctrl":
                        self.assertNotIn(bad, mids.keys() | totals.keys() | {"Start"})
                        self.assertTrue(any(dst == bad for _, dst, _ in edges))
                    elif case == "chg_ctrl":
                        self.assertIn(bad, totals)
                        self.assertNotIn(wrong, set(totals.values()) | set(mids.values()))
                    elif case == "trap_fin":
                        self.assertNotEqual(bad, good)
                        self.assertIn(bad, paths)
                        self.assertEqual(wrong, amount)
                    elif case == "trap_mid":
                        self.assertNotEqual(bad, good)
                        self.assertEqual(wrong, paths[good][0] + paths[bad][1])
                    else:
                        self.fail(case)
                    counts[case, left == correct] += 1
                groups = 4 if branches == 1 else 8
                self.assertEqual(len(counts), groups)
                self.assertEqual(set(counts.values()), {size // groups})
