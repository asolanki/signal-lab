import unittest

import numpy as np
import torch

from governor import CHANNELS, actor, margin
from optimizer_study import CAR, PENALTY, PROFILE, population
from train import Batch, drive_stages


class GovernorTest(unittest.TestCase):
    local = [-.5, -1., -.8, -5.3, 3., 4.7, -8., -1.5]
    coeff = [-.4, 1.2, 3., .9, .06, .2]

    def test_identical_local_sensors_but_opposite_preview_decisions(self):
        seeds = np.arange(3, dtype=np.uint32)
        with Batch(3, CHANNELS['full'], road_profile=PROFILE) as env:
            env.reset(seeds)
            env.set_course(np.array([0, -55, 55], np.int32))
            env.listen()
            x = torch.from_numpy(env.driver)
            torch.testing.assert_close(x[:, :11], x[0, :11].expand(3, -1))
            speeds = torch.full((3,), 30.)
            m = margin(x[:, 11:], speeds, torch.tensor(self.coeff))
            self.assertGreater(m[0], 0)
            self.assertLess(m[1], 0)
            self.assertAlmostEqual(float(m[1]), float(m[2]), places=4)

    def test_no_pedal_change_until_delivery_and_no_map_to_bit_driver(self):
        for arm in ('delayed', 'bit'):
            team, ch = actor(self.local + self.coeff, arm)
            seeds = np.array([4], np.uint32)
            with Batch(1, ch, road_profile=PROFILE) as env:
                env.reset(seeds)
                env.set_course(np.array([0], np.int32))
                env.symbols.fill(1)
                for tick in range(9):
                    env.listen()
                    x = torch.from_numpy(env.driver)
                    if arm == 'bit':
                        self.assertEqual(x.size(1), 13)
                    head = team.driver.mean
                    diff = head(x) - head.local(x[:, :11])
                    torch.testing.assert_close(diff, torch.tensor([[0., 0. if tick < 8 else 1.2]]))
                    env.step(env.actions, seeds)

    def test_native_search_matches_greedy_replay_for_all_channels(self):
        seeds = np.arange(32, 64, dtype=np.uint32)
        weights = np.array([self.local + self.coeff, self.local + [0.]*6], np.float32)
        results = np.empty((2, len(seeds), 3), np.float32)
        for arm, ch in CHANNELS.items():
            with Batch(1, ch, PENALTY, car=CAR, road_profile=PROFILE) as env:
                steps = population(env, weights, seeds, 100000, results)
                self.assertEqual(steps, results[:, :, 1].sum())
            for values, rows in zip(weights, results):
                status, ticks = drive_stages(*actor(values, arm), seeds)
                np.testing.assert_array_equal(rows[:, 0], status, err_msg=arm)
                np.testing.assert_allclose(rows[:, 1], ticks, atol=1, rtol=0, err_msg=arm)
