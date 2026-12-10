import re
import unittest

import numpy as np
import torch

from experiments.mutable_binding.addressing import (
    ALIASES, TEST_FORMS, candidate_mentions, evaluation_pairs, heldout_pair, render, training_pairs,
)
from experiments.mutable_binding.benchmark import ALPHABET, apply, codes, episodes
from experiments.mutable_binding.certified import log2_collision_bound, reconstruct, reconstruct_amp, run
from experiments.mutable_binding.channel import SparseChannelDecoder, residual_moments
from experiments.mutable_binding.discourse import (
    TEST_CLAUSES, discourse_forms, field_controls, training_examples,
)
from experiments.mutable_binding.learned import proposal
from experiments.mutable_binding.language import (
    CHALLENGE_TEMPLATES, actions_split, command_loss, commands, factorial_forms, language_streams, numeral_spans,
    packed_pair_accuracy, read_fields, swapped_action_indices, training_commands,
)
from experiments.mutable_binding.linear_action import fit
from experiments.mutable_binding.noisy import log2_distance_bound
from experiments.mutable_binding.signatures import (
    SignatureDecoder, fingerprints, index_edits, repair_assignment, repair_one_batch,
    repair_one_indexed,
    signature_codebook, signature_collision_bound,
)


class MutableBindingTest(unittest.TestCase):
    def test_paired_worlds_keep_a_distinct_late_answer(self):
        base, swap, query, other, addresses, scales, biases = episodes(19, 20, 8)
        row = np.arange(len(base))
        np.testing.assert_array_equal(np.sort(base, axis=1), np.sort(swap, axis=1))
        for keys, scale, bias in zip(addresses, scales, biases):
            base[row, keys] = (scale * base[row, keys] + bias) % ALPHABET
            swap[row, keys] = (scale * swap[row, keys] + bias) % ALPHABET
        mask = np.ones_like(base, dtype=bool)
        mask[row, query] = mask[row, other] = False
        np.testing.assert_array_equal(base[mask], swap[mask])
        self.assertTrue(np.all(base[row, query] != swap[row, query]))

    def test_reconstruct_and_apply_exact_delta(self):
        bank = codes(np.random.default_rng(42), "pair", 4, 128)
        assignment = np.array([[0, 3, 5, 7], [2, 0, 4, 8]])
        state = bank[np.arange(4), assignment].sum(axis=1)
        guessed, found, _ = reconstruct(state, bank, 4)
        self.assertTrue(found.all())
        np.testing.assert_array_equal(guessed, assignment)
        broken = state.copy()
        broken[0, 0] += 1
        self.assertFalse(reconstruct(broken, bank, 4)[1][0])
        guessed_amp, found_amp, _ = reconstruct_amp(state, bank, 4)
        self.assertTrue(found_amp.all())
        np.testing.assert_array_equal(guessed_amp, assignment)

        address = np.array([1, 3])
        table = np.tile((np.arange(ALPHABET) + 1) % ALPHABET, (2, 1))
        updated = apply(state, bank[address], table, 0)
        assignment[np.arange(2), address] += 1
        np.testing.assert_array_equal(updated, bank[np.arange(4), assignment].sum(axis=1))

    def test_learned_proposal_requires_exact_equality(self):
        bank = codes(np.random.default_rng(42), "pair", 4, 128)
        values = np.array([0, 3, 5, 7])
        valid = bank[np.arange(4), values].sum(axis=0)
        invalid = valid.copy()
        invalid[0] += 1
        coefficients = np.array([[1.0, 1.0, 1.0, 0.05]] * 4, dtype=np.float32)
        guesses, accepted, reads = proposal(np.stack((valid, invalid)), bank, coefficients)
        np.testing.assert_array_equal(accepted, [True, False])
        np.testing.assert_array_equal(guesses[0], values)
        self.assertLess(reads, 2 * len(values) * len(coefficients))

    def test_signatures_decode_and_verify_the_full_state(self):
        book = signature_codebook(np.random.default_rng(42), "pair", 4, 128, 2)
        values = np.array([4, 3, 5, 16])
        valid = book[np.arange(4), values].sum(axis=0)
        broken = valid.copy()
        broken[0] += 1
        guessed, found, _ = SignatureDecoder(book, 2)(np.stack((valid, broken)), book, 12)
        np.testing.assert_array_equal(found, [True, False])
        np.testing.assert_array_equal(guessed[0], values)
        self.assertAlmostEqual(signature_collision_bound(32, 128, 0), log2_collision_bound(32, 128))

    def test_exact_repair_changes_at_most_two_compatible_keys(self):
        book = signature_codebook(np.random.default_rng(42), "pair", 4, 128, 1)
        values = np.array([4, 3, 5, 16])
        state = book[np.arange(4), values].sum(axis=0)
        allowed = values[:, None] % 2 == np.arange(ALPHABET) % 2
        for changes in (1, 2):
            proposal = values.copy()
            proposal[:changes] += 2
            repaired = repair_assignment(book, state, proposal, allowed)
            np.testing.assert_array_equal(repaired, values)
            self.assertFalse(np.array_equal(proposal, values))
        proposal = values.copy()
        proposal[:3] += 2
        self.assertIsNone(repair_assignment(book, state, proposal, allowed))

    def test_batched_repair_picks_one_exact_edit_even_when_codewords_collide(self):
        book = np.array([[[1, 1], [-1, -1]]] * 2, dtype=np.float32)
        assignment = np.zeros((3, 2), dtype=np.intp)
        observed = np.array([[0, 0], [0, 0], [0, 2]], dtype=np.float32)
        allowed = np.ones((3, 2, 2), dtype=bool)
        allowed[1, 0, 1] = False
        guessed = book[np.arange(2), assignment].sum(axis=1)
        sketch = fingerprints(book)
        indexed = assignment.copy()
        accepted = repair_one_batch(book, observed, assignment, allowed, guessed, sketch)
        accepted_indexed = repair_one_indexed(
            book, observed, indexed, allowed, guessed, sketch[1], index_edits(sketch),
        )
        np.testing.assert_array_equal(accepted, [True, True, False])
        np.testing.assert_array_equal(assignment, [[1, 0], [0, 1], [0, 0]])
        np.testing.assert_array_equal(accepted_indexed, accepted)
        np.testing.assert_array_equal(indexed, assignment)

    def test_pruning_reverse_projections_preserves_mixed_batch_results(self):
        slots, width = 32, 128
        rng = np.random.default_rng(42)
        book = signature_codebook(rng, "pair", slots, width, 1)
        values = rng.integers(ALPHABET, size=(128, slots))
        states = book[np.arange(slots), values].sum(axis=1)
        states[::7, 0] += 1
        reference = SignatureDecoder(book, 1, repair_at=(3,), repair_policy="indexed")
        pruned = SignatureDecoder(
            book, 1, repair_at=(3,), repair_policy="indexed", prune_reverse=True,
        )
        expected, found, reads = reference(states, book, 6)
        result, found_pruned, pruned_reads = pruned(states, book, 6)
        self.assertTrue(found.any())
        self.assertFalse(found[::7].any())
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(found_pruned, found)
        self.assertEqual(reads, pruned_reads)
        self.assertLess(pruned.reverse_rows, reference.reverse_rows)

    def test_radius_audit_recovers_a_single_integer_perturbation(self):
        book = codes(np.random.default_rng(42), "pair", 4, 128)
        values = np.array([[4, 3, 5, 16]])
        state = book[np.arange(4), values].sum(axis=1)
        state[0, 0] += 2
        _, exact, _ = reconstruct_amp(state, book, 4)
        self.assertFalse(exact.any())
        repaired, matched, _ = reconstruct_amp(state, book, 4, radius=1)
        self.assertTrue(matched.all())
        np.testing.assert_array_equal(repaired, values)
        state[0, 1] += 2
        _, over_budget, _ = reconstruct_amp(state, book, 4, radius=1, trim_after=2)
        self.assertFalse(over_budget.any())
        self.assertAlmostEqual(log2_distance_bound(32, 128, 0), log2_collision_bound(32, 128))
        self.assertLess(log2_distance_bound(32, 128, 8), -75)

    def test_sparse_channel_proposal_keeps_full_radius_audit(self):
        levels = np.array([0.0, 1.0, -1.0], dtype=np.float32)
        prior = np.log(np.array([0.95, 0.025, 0.025], dtype=np.float32))
        mean, variance = residual_moments(np.array([[0.0, 1.0, -1.0]]),
                                          np.array([[0.01]]), levels, prior)
        np.testing.assert_allclose(mean, [[0, 1, -1]], atol=1e-10)
        self.assertTrue((variance >= 0).all())

        book = codes(np.random.default_rng(42), "pair", 4, 128)
        values = np.array([[4, 3, 5, 16]])
        state = book[np.arange(4), values].sum(axis=1)
        state[0, 0] += 8
        beyond_radius = state.copy()
        beyond_radius[0, 1] -= 8
        guessed, found, _ = SparseChannelDecoder(book, 1, (4, 8, 12))(
            np.vstack((state, beyond_radius)), 12,
        )
        self.assertTrue(found[0])
        self.assertFalse(found[1])
        np.testing.assert_array_equal(guessed[0], values[0])

    def test_language_action_errors_are_separate_from_memory_certificates(self):
        initial, swapped, _, other, addresses, scales, biases = episodes(19, 3, 4)
        query = np.zeros(3, dtype=int)
        gold = (np.zeros_like(addresses), np.ones_like(scales), np.zeros_like(biases))
        decoded = tuple(field.copy() for field in gold)
        decoded[2][0] = 1
        stream = (initial, swapped, query, other)
        book = codes(np.random.default_rng(42), "pair", 4, 128)
        self.assertEqual(packed_pair_accuracy(stream + gold, decoded)[128], [0, 3])
        measured = run(book, stream + decoded, 12, False, reconstruct_amp, expected_actions=gold)
        self.assertEqual(measured[128]["certified_pairs"], [3, 3])
        self.assertEqual(measured[128]["paired_query"], [0, 3])

    def test_language_split_holds_out_complete_actions(self):
        train, test = actions_split()
        self.assertFalse(set(map(tuple, train)) & set(map(tuple, test)))
        self.assertEqual(len(train) + len(test), 32 * (ALPHABET - 1) * ALPHABET)
        natural, plain = training_commands(train[:5], False)
        balanced, diverse = training_commands(train[:5], True)
        self.assertEqual(len(natural), len(balanced))
        np.testing.assert_array_equal(np.unique(plain, axis=0, return_counts=True)[1],
                                      np.unique(diverse, axis=0, return_counts=True)[1])
        self.assertNotEqual(natural, balanced)
        expected, predicted = language_streams(20, 3, test, test[None, ...])
        for gold, inferred in zip(expected[4:], predicted):
            np.testing.assert_array_equal(gold, inferred)

    def test_factorial_forms_and_swapped_pairs_hold_out_both_actions(self):
        train, test = actions_split()
        pairs = swapped_action_indices(test)
        self.assertGreater(len(pairs), 100)
        left, right = test[pairs[:, 0]], test[pairs[:, 1]]
        np.testing.assert_array_equal(left[:, 0], right[:, 0])
        np.testing.assert_array_equal(left[:, 1] + 1, right[:, 2])
        np.testing.assert_array_equal(left[:, 2], right[:, 1] + 1)
        self.assertTrue(np.all(left[:, 1] + 1 < left[:, 2]))

        diverse, targets = training_commands(train[:25], True, syntax_diverse=True)
        self.assertEqual(len(diverse), 100)
        np.testing.assert_array_equal(targets, np.repeat(train[:25], 4, axis=0))
        known = factorial_forms()["known_words_offset_first"][0]
        self.assertIn("sum of {b}", known)
        self.assertTrue(all("sum of" not in text or "product of" not in text for text in diverse))
        self.assertTrue(all("multiplication of" not in text for text in diverse))
        all_orders, ordered_targets = training_commands(
            train[:100], True, syntax_diverse=True, clause_diverse=True, operand_diverse=True,
        )
        np.testing.assert_array_equal(ordered_targets, np.repeat(train[:100], 4, axis=0))
        self.assertTrue(any("current value times " in text for text in all_orders))
        self.assertTrue(any("of the current value and " in text for text in all_orders))
        self.assertFalse(set(all_orders) & set(commands(train[:100], CHALLENGE_TEMPLATES)))
        fixed_order, fixed_targets = training_commands(
            train[:100], True, syntax_diverse=True, clause_diverse=True, operand_diverse=True,
            operand_words_only=True,
        )
        np.testing.assert_array_equal(fixed_targets, ordered_targets)
        self.assertNotEqual(fixed_order, all_orders)
        for fixed, varied in zip(fixed_order, all_orders):
            self.assertEqual(sorted(re.findall(r"\w+", fixed)), sorted(re.findall(r"\w+", varied)))

    def test_discourse_boundary_intervention_keeps_training_words_and_actions(self):
        train, test = actions_split()
        joined, labels_joined = training_examples(train[:20], "joined")
        split, labels_split = training_examples(train[:20], "split")
        np.testing.assert_array_equal(labels_joined, labels_split)
        self.assertEqual(len(joined), 80)
        self.assertNotEqual(joined, split)
        for left, right in zip(joined, split):
            np.testing.assert_array_equal(re.findall(r"\w+", left.lower()),
                                          re.findall(r"\w+", right.lower()))
        heldout = commands(train[:20], discourse_forms(TEST_CLAUSES, "split"))
        self.assertFalse(set(split) & set(heldout))

        correct = test[:3]
        predictions = (correct + 1)[None, ...]
        controls = field_controls(predictions, correct)
        np.testing.assert_array_equal(controls["given_key"][0, :, 0], correct[:, 0])
        np.testing.assert_array_equal(controls["given_key"][..., 1:], predictions[..., 1:])
        np.testing.assert_array_equal(controls["given_roles"][0, :, 1:], correct[:, 1:])
        np.testing.assert_array_equal(controls["given_roles"][..., 0], predictions[..., 0])

    def test_numeral_reader_copies_values_and_checks_multiplier_domain(self):
        positions, numerals = numeral_spans(
            ["Take 10 plus 0"], np.array([[(0, 4), (4, 7), (7, 12), (12, 14)]]),
        )
        np.testing.assert_array_equal(positions, [[1, 3]])
        np.testing.assert_array_equal(numerals, [[10, 0]])
        numbers = torch.tensor([[10, 0], [3, 3], [3, 16]])
        key_logits = torch.zeros(3, 32)
        order_logits = torch.tensor([[0.0, 5.0], [5.0, 0.0], [0.0, 5.0]])
        expected = torch.tensor([[0, 9, 0], [0, 2, 3], [0, 15, 3]])
        torch.testing.assert_close(read_fields([key_logits, order_logits], numbers), expected)
        self.assertTrue(command_loss([key_logits, order_logits], expected, numbers).isfinite())

    def test_address_swaps_use_heldout_pairs_and_hide_names(self):
        train, test = actions_split()
        actions, foils = evaluation_pairs(test)
        self.assertTrue(all(heldout_pair(a, b) for a, b in zip(actions[:, 0], foils)))
        self.assertFalse(any(heldout_pair(a, b) for a, b in zip(train[:, 0], training_pairs(train))))
        swapped = actions[:3].copy()
        swapped[:, 0] = foils[:3]
        known_test = set(map(tuple, test))
        self.assertTrue(all(tuple(row) in known_test for row in swapped))

        left = render(actions[:3], foils[:3], ALIASES, TEST_FORMS)
        right = render(swapped, actions[:3, 0], ALIASES, TEST_FORMS)
        aliases = {name: idx for idx, name in enumerate(ALIASES)}
        matcher = re.compile(r"\b(?:" + "|".join(ALIASES) + r")\b")
        for original, counterfactual in zip(left, right):
            first, _, named_first = candidate_mentions(original, aliases, matcher, True)
            second, _, named_second = candidate_mentions(counterfactual, aliases, matcher, True)
            self.assertEqual(first, second)
            self.assertEqual(named_first, named_second[::-1])

    def test_one_slot_collision_bound_is_birthday_bound(self):
        self.assertAlmostEqual(log2_collision_bound(1, 8, 2), -8)
        self.assertLess(log2_collision_bound(16, 128), -115)

    def test_disjoint_centered_one_hot_codes_allow_exact_linear_update(self):
        bank = np.eye(2 * ALPHABET).reshape(2, ALPHABET, 2 * ALPHABET)
        stats = fit(bank)
        self.assertEqual(stats["span_rank"], 2 * (ALPHABET - 1))
        self.assertLess(stats["relative_target_error"], 1e-12)
        self.assertLess(stats["relative_collateral_change"], 1e-12)
