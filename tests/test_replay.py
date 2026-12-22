"""Greedy replay with synthetic lattices, without MLX or a model."""

import unittest

import numpy as np

from draft.replay import Replay, lookup_lengths


def lattice():
    candidates = 10 + 20 * np.arange(7, dtype=np.int32)[:, None] + np.arange(16, dtype=np.int32)
    scores = np.full((7, 16, 16), -np.inf, dtype=np.float32)
    scores[:, :, 0] = 0
    return candidates, scores


class ReplayTest(unittest.TestCase):
    def test_alternate_branch_uses_its_own_predecessors_and_resumes_at_correction(self):
        ids = np.array([1, 11, 45, 63, 888, 10, 30, 50, 70, 90, 110, 130], dtype=np.int32)
        candidates, scores = lattice()
        scores[0, 0, 1] = 0
        scores[1, 1, [0, 15]] = [-np.inf, 0]
        scores[2, 15, [0, 13]] = [-np.inf, 0]
        replay = Replay(ids, 0)
        replay.step(candidates, scores)
        self.assertEqual(replay.position, 4)
        self.assertEqual(replay.totals['accepted'], 3)
        self.assertEqual(replay.totals['support_miss'], 1)
        self.assertEqual(replay.totals['miss_at_4'], 1)
        replay.step(*lattice())
        self.assertEqual(replay.position, len(ids) - 1)
        self.assertEqual(replay.totals['retained'], 11)
        self.assertEqual(replay.totals['accepted'], 10)
        self.assertEqual(replay.totals['cycles'], 2)
        self.assertEqual(sum(v for k, v in replay.totals.items() if k.startswith('miss_at_')), 1)

    def test_first_miss_distinguishes_selector_from_support(self):
        candidates, scores = lattice()
        scores.fill(0)
        for gold, reason in [(14, 'selector_miss'), (999, 'support_miss')]:
            with self.subTest(gold=gold):
                replay = Replay(np.array([1, gold, 30, 50, 70]), 0)
                replay.step(candidates, scores)
                self.assertEqual(replay.position, 1)
                self.assertEqual(replay.totals[reason], 1)
                self.assertEqual(replay.totals['miss_at_1'], 1)
                self.assertEqual(replay.totals['accepted'], 0)

    def test_corrected_tie_uses_slot_order_and_single_label_has_no_bonus(self):
        candidates, scores = lattice()
        candidates[0, :2] = [500, 499]
        scores[0, 0, 1] = 0
        for token, matched in [(500, 1), (499, 0)]:
            with self.subTest(token=token):
                replay = Replay(np.array([1, token]), 0)
                replay.step(candidates, scores)
                self.assertEqual(replay.totals['verified'], 2)
                self.assertEqual(replay.totals['retained'], 1)
                self.assertEqual(replay.totals['accepted'], matched)
                self.assertEqual(replay.totals['budget_miss'], 1 - matched)
                self.assertEqual(replay.totals['miss_at_1'], 1 - matched)

    def test_stop_never_expands_but_dispatch_still_costs_two_rows(self):
        candidates, scores = lattice()
        candidates[0, 0] = 248046
        replay = Replay(np.array([1, 248046]), 0)
        replay.step(candidates, scores)
        self.assertEqual(replay.totals['laid'], 1)
        self.assertEqual(replay.totals['cost_ms'], 17.854625)
        self.assertEqual(replay.totals['retained'], 1)
        self.assertEqual(replay.totals['miss_at_1'], 0)

    def test_width_uses_previous_lattice_not_current_confidence(self):
        replay = Replay(np.arange(1000, 1020), 0)
        candidates, scores = lattice()
        replay.step(candidates, np.zeros_like(scores))
        self.assertEqual(replay.totals['verified'], 8)
        replay.step(candidates, scores)
        # Four roughly 13% siblings were worth verifying, their children were not.
        self.assertEqual(replay.totals['verified'], 8 + 5)
        self.assertAlmostEqual(replay.totals['cost_ms'], 23.568417 + 21.11025 + (23.568417 - 21.11025) * 2 / 5)
        replay.step(candidates, np.zeros_like(scores))
        self.assertEqual(replay.totals['verified'], 8 + 5 + 8)

    def test_host_competes_with_draft_without_knowing_the_target(self):
        history = [1, 2, 3, 804, 805, 806, 7, 1, 2, 3]
        candidates, scores = lattice()
        scores.fill(0)
        # Four root draft children and three lookup-only rows fit. The draft's
        # first grandchild is offered but does not fit the executed prefix.
        for gold, copied, tested, budget in [([804, 805, 806], 3, 3, 0), ([10, 30, 50], 0, 1, 1)]:
            with self.subTest(gold=gold):
                replay = Replay(np.array(history + gold + [900, 901, 902, 903, 904]), len(history) - 1)
                replay.step(candidates, scores)
                self.assertEqual(replay.totals['verified'], 8)
                self.assertEqual(replay.totals['lookup_retained'], copied)
                self.assertEqual(replay.totals['lookup_verified'], tested)
                self.assertEqual(replay.totals['retained'], 4 if copied else 2)
                self.assertEqual(replay.totals['budget_miss'], budget)

    def test_shared_child_costs_one_row_and_draft_can_leave_chain(self):
        history = [1, 2, 3, 10, 801, 7, 1, 2, 3]
        replay = Replay(np.array(history + [10, 30, 50]), len(history) - 1)
        replay.step(*lattice())
        self.assertEqual(replay.totals['verified'], 4)
        self.assertEqual(replay.totals['accepted'], 3)
        self.assertEqual(replay.totals['lookup_retained'], 1)
        self.assertEqual(replay.totals['budget_miss'], 0)

    def test_reached_history_indexes_both_matches_and_corrections(self):
        replay = Replay(np.array([1, 10, 30, 1, 10, 30, 1, 10, 30, 1]), 0)
        for expected in [3, 6, 9]:
            replay.step(*lattice())
            self.assertEqual(replay.position, expected)
        self.assertEqual(replay.totals['lookup_retained'], 3)
        self.assertEqual(replay.totals['support_miss'], 2)

    def test_long_host_chain_can_pay_for_the_wide_cap(self):
        prefix = list(range(1000, 1064))
        continuation = [10, 30, 50, 70, 90, 110, 130] + list(range(2000, 2008))
        history = prefix + continuation + prefix
        for labels, width, price in [(9, 8, 23.568417), (11, 12, 30.964834 + (34.577583 - 30.964834) * 3 / 7),
                                     (15, 16, 34.577583)]:
            with self.subTest(labels=labels):
                replay = Replay(np.array(history + continuation[:labels]), len(history) - 1)
                replay.step(*lattice())
                self.assertEqual(replay.totals['verified'], width)
                self.assertAlmostEqual(replay.totals['cost_ms'], price)
                self.assertEqual(replay.totals['lookup_retained'], width - 1)
                self.assertEqual(replay.totals['retained'], min(labels, width))
                self.assertEqual(replay.totals['budget_miss'], int(width == 8))


class LookupLengthsTest(unittest.TestCase):
    def test_longest_then_latest_without_future_leakage_or_reordering(self):
        ids = np.array([9, 1, 2, 3, 40, 41, 90, 4, 1, 2, 3, 80, 81, 91, 9, 1, 2, 3, 40, 42, 90])
        # At 17 the older four-token suffix wins. 42 breaks the copy before 90.
        np.testing.assert_array_equal(lookup_lengths(ids, np.array([17, 3, 10, 17, 20])), [1, 0, 0, 1, 0])
        ids = np.array([1, 2, 3, 0, 4, 1, 2, 3, 5, 6, 7, 1, 2, 3, 5, 6])
        np.testing.assert_array_equal(lookup_lengths(ids, np.array([13])), [2])

    def test_overlap_never_tiles_and_copies_stop_at_seven_or_eos(self):
        np.testing.assert_array_equal(lookup_lengths(np.ones(100, dtype=np.int32), np.array([2, 3, 90])), [0, 1, 1])
        block = np.arange(20)
        np.testing.assert_array_equal(lookup_lengths(np.tile(block, 2), np.array([22, 38])), [7, 1])
        block[5] = 248046
        np.testing.assert_array_equal(lookup_lengths(np.tile(block, 2), np.array([22])), [2])
