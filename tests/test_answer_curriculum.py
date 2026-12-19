from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from experiments.attention.answer_curriculum import compose, panel, worlds


class FareSwaps(unittest.TestCase):
    def test_answers_follow_the_prompt_edges(self):
        for hops in (1, 2):
            for load in (1, 2, 4):
                x, y, _ = worlds(32, load, hops, torch.Generator().manual_seed(7))
                torch.testing.assert_close(x[:, 0, -4:], x[:, 1, -4:])
                if hops == 2:
                    torch.testing.assert_close(x[:, 0, 2 * load:], x[:, 1, 2 * load:])
                self.assertTrue((y[:, 0] != y[:, 1]).eq(load > 1).all())
                for prompt, answer in zip(x.flatten(0, 1).tolist(), y.flatten().tolist(), strict=True):
                    edges = dict(zip(prompt[:-4:2], prompt[1:-4:2], strict=True))
                    node = prompt[-1]
                    for _ in range(hops):
                        node = edges[node]
                    self.assertEqual(node, answer)

    def test_composition_passes_the_predicted_intermediate(self):
        def lookup(_, ids):
            keys, values = ids[:, :8:2], ids[:, 1:8:2]
            index = (keys == ids[:, -1:]).long().argmax(1, keepdim=True)
            selected = values.gather(1, index)
            logits = torch.zeros(len(ids), 40).scatter_(1, selected, 1)
            return SimpleNamespace(logits=logits[:, None])

        heldout = panel(1)
        with patch("experiments.attention.recall.forward", side_effect=lookup):
            scores = compose(Mock(), torch.arange(40), heldout)
        self.assertEqual(scores["both"], 1024)
        with patch("experiments.attention.recall.forward",
                   side_effect=lambda _, x: SimpleNamespace(logits=torch.zeros(len(x), 1, 40))):
            scores = compose(Mock(), torch.arange(40), heldout)
        self.assertEqual(scores["correct"], 0)
