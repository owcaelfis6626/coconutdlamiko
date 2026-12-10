import json
import unittest

import numpy as np

from experiments.weighted_paths.solver import ARTIFACT, Solver, evaluate, parse_graph


class WeightedSolverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = Solver(json.loads(ARTIFACT.read_text(encoding="ascii")))

    def test_compare_after_thinking(self):
        graph = (
            "Poczatek: Start. Lodz -> Wroclaw (+1 zl). Gdynia -> Torun (+5 zl). "
            "Start -> Lodz (+6 zl). Krakow -> Gdansk (+3 zl). Start -> Krakow (+2 zl)."
        )
        state = self.solver.think(*parse_graph(graph))
        queries = [
            ("Compare (Wroclaw, 5) vs (Gdansk, 5) ->", ("Gdansk", 5)),
            ("Compare (Wroclaw, 7) vs (Gdansk, 7) ->", ("Wroclaw", 7)),
            ("Compare (Wroclaw, 7) vs (Gdansk, 5) ->", None),
            ("Compare (Torun, 5) vs (Gdansk, 0) ->", None),
        ]
        for query, answer in queries:
            with self.subTest(query=query):
                self.assertEqual(self.solver.compare(state, query, require_unique=True), answer)

    def test_endpoint_swap_changes_hadamard_state(self):
        transition = self.solver.transition
        for mode in ("additive", "hadamard"):
            solver = Solver(transition, width=512, mode=mode)
            before = solver.bind("Gdansk", 5) + solver.bind("Wroclaw", 7)
            after = solver.bind("Gdansk", 7) + solver.bind("Wroclaw", 5)
            self.assertEqual(np.array_equal(before, after), mode == "additive")
            if mode == "hadamard":
                query = "Compare (Gdansk, 5) vs (Wroclaw, 5) ->"
                self.assertEqual(solver.compare(before, query), ("Gdansk", 5))
                self.assertEqual(solver.compare(after, query), ("Wroclaw", 5))

    def test_validation_and_counterfactual(self):
        report = evaluate(self.solver)
        self.assertEqual(report["all"], {"correct": 3000, "total": 3000})
        self.assertEqual(report["unique_match"], {"correct": 3000, "total": 3000})
        self.assertEqual(report["counterfactual_pair"], {"correct": 500, "total": 500})
