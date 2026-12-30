import unittest

import numpy as np
import torch

from curriculum import STRESS, batches, handoff, hard_roads, rank_training
from optimizer_study import (CAR, LOCAL, PENALTY, PROFILE, RADIO, initial, parameters, policy,
                             rank_population)
from train import Batch, drive_stages


class SearchTest(unittest.TestCase):
    def test_same_start_and_only_pedal_gets_bit(self):
        solo = parameters(initial(19, LOCAL))
        joint = parameters(initial(19, RADIO))
        self.assertEqual(solo, joint[:8])
        self.assertEqual(joint[8], 0)
        joint[8] = .5
        head = policy(joint)[0].driver.mean
        obs = torch.zeros(3, 12)
        obs[:, 11] = torch.tensor([-1, 0, 1])
        actions = head(obs)
        torch.testing.assert_close(actions[:, 0], torch.zeros(3))
        torch.testing.assert_close(actions[:, 1], torch.tensor([-.5, 0., .5]))

    def test_same_tracks_same_outcomes_in_native_population_and_pytorch(self):
        seeds = np.arange(90, 114, dtype=np.uint32)
        local = [-.5, -1., -.8, -5.3, 3., 4.7, -8., -1.5]
        for radio in ([], [.3, .1, 1., -.75]):
            weights = np.array([local + radio, [-.2, -.1, 0, 0, 0, 0, 0, 1] + radio], np.float32)
            results = np.empty((2, len(seeds), 3), np.float32)
            channel = RADIO if radio else LOCAL
            with Batch(1, channel, PENALTY, car=CAR, road_profile=PROFILE) as env:
                search = env.lib.rally_batch_search
                args = (env.handle, 2, weights, len(seeds), seeds)
                self.assertEqual(search(*args, 31, results), -31)
                steps = search(*args, 100000, results)
                self.assertEqual(steps, results[:, :, 1].sum())
                for w, rows in zip(weights, results):
                    status, ticks = drive_stages(*policy(w), seeds)
                    np.testing.assert_array_equal(rows[:, 0], status)
                    np.testing.assert_array_equal(rows[:, 1], ticks)
                self.assertEqual(search(*args, steps, results), steps)
                self.assertEqual(search(*args, steps-1, results), 1-steps)

    def test_zero_gain_preserves_a_trained_parent_for_either_symbol(self):
        local = [-.5, -1., -.8, -5.3, 3., 4.7, -8., -1.5]
        obs = torch.randn(64, 11, generator=torch.Generator().manual_seed(17))
        solo = policy(handoff(24, 'solo', local))[0].driver.controls(obs)
        child = policy(handoff(24, 'bit', local))[0]
        for symbol in (-1., 0., 1.):
            received = torch.cat((obs, torch.full((len(obs), 1), symbol)), 1)
            torch.testing.assert_close(child.driver.controls(received), solo, rtol=0, atol=0)

    def test_curriculum_breaks_safety_ties_differently_after_handoff(self):
        results = np.array([[[1, 500, 60], [2, 10, 0]],
                            [[1, 520, 60], [2, 300, 40]],
                            [[1, 880, 50], [1, 880, 50]]])
        np.testing.assert_array_equal(rank_training(results, True), [2, 1, 0])
        np.testing.assert_array_equal(rank_training(results, False), [2, 0, 1])

    def test_matched_road_streams_with_fresh_high_speed_approaches(self):
        solo, bit = batches(24, False), batches(24, False)
        prior = next(batches(24, True))
        for _ in range(3):
            current = next(solo)
            np.testing.assert_array_equal(current, next(bit))
            self.assertFalse(np.array_equal(prior, current))
            np.testing.assert_array_equal(hard_roads(current[-STRESS:]), current[-STRESS:])
            prior = current

    def test_capped_fitness_never_prefers_an_early_crash_for_being_fast(self):
        # Time decides first; shaped return only breaks equal capped costs.
        results = np.array([[[2, 40, 3]], [[1, 600, 50]], [[1, 580, 49]], [[2, 350, 40]]])
        np.testing.assert_array_equal(rank_population(results, False), [2, 1, 3, 0])
        np.testing.assert_array_equal(rank_population(results, True), [1, 2, 3, 0])
