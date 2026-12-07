import unittest

import torch

from binding import StateBinding


class BindingTest(unittest.TestCase):
    def test_gate_and_bipolar_delta(self):
        torch.manual_seed(7)
        branch = StateBinding(8)
        previous, proposal = torch.randn(2, 3, 8)
        torch.testing.assert_close(branch(previous, proposal), proposal, rtol=0, atol=0)
        branch(previous, proposal).sum().backward()
        self.assertNotEqual(branch.gate.grad.item(), 0)
        branch.zero_grad()

        with torch.no_grad():
            branch.gate.fill_(0.4)
            key = torch.where(branch.key(proposal) >= 0, 1, -1)
            delta = branch.update(proposal + previous * key)
            expected = proposal.lerp(previous + key * delta, branch.gate.tanh())
        actual = branch(previous, proposal)
        torch.testing.assert_close(actual, expected)
        actual.square().sum().backward()
        for parameter in branch.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().max().item(), 0)
