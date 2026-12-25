import unittest

import numpy as np
import torch

from train import Batch, Channel, GAMMA, LAMBDA, Rollout, Team, Validation, gae


class TemporalCredit(unittest.TestCase):
    def test_rewards_cross_silent_ticks_but_not_resets(self):
        # A message at t=0 should receive the reward at t=8 (400 ms latency).
        # The two driver values between decisions are arbitrary and must cancel.
        reward = torch.zeros(12, 1)
        reward[8] = 1
        reward[11] = 100
        done = torch.zeros_like(reward)
        done[9] = 1
        value = torch.zeros(13, 1)
        value[1] = 5
        value[7] = -3
        due = torch.zeros_like(value, dtype=torch.bool)
        due[[0, 8, 10]] = True
        adv = gae(reward, done, value, due)
        self.assertAlmostEqual(adv[8].item(), 1)
        self.assertAlmostEqual(adv[0].item(), LAMBDA * GAMMA**8, places=5)


class DriverVisibility(unittest.TestCase):
    def test_different_bends_behind_identical_straights(self):
        seeds = np.arange(4, dtype=np.uint32)
        local, full = Channel("local", 0, 0), Channel("full", 0, 0)
        with Batch(len(seeds), local) as near, Batch(len(seeds), full) as far:
            for env in (near, far):
                env.reset(seeds)
                env.listen()
            sensors = torch.from_numpy(near.driver)
            preview = torch.from_numpy(far.driver)
            torch.testing.assert_close(sensors, sensors[0].expand_as(sensors))
            self.assertFalse(torch.equal(preview, preview[0].expand_as(preview)))

            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(3)
                a = Team(local).driver
                torch.manual_seed(3)
                b = Team(full).driver
            # With future geometry masked, neither actor nor critic should
            # distinguish these stages or know which input mode was selected.
            preview[:, 11:] = 0
            policy_a, value_a = a(sensors)
            policy_b, value_b = b(preview)
            torch.testing.assert_close(policy_a.mean, policy_b.mean)
            torch.testing.assert_close(value_a, value_b)


class DriverHandoff(unittest.TestCase):
    def test_unseen_context_initially_preserves_policy_and_value(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            local = Channel("local", 0, 0)
            source = Team(local)
            checkpoint = {"channel": local._asdict(), "team": source.state_dict()}
            obs = torch.randn(4, 11)
            policy, value = source.driver(obs)
            for channel in (local, Channel("full", 0, 0), Channel("learned", 1, 400)):
                target = Team(channel)
                target.start_from_driver(checkpoint)
                with Batch(len(obs), channel) as env:
                    extended = torch.randn(*env.driver.shape)
                extended[:, :11] = obs
                new_policy, new_value = target.driver(extended)
                torch.testing.assert_close(new_policy.mean, policy.mean)
                torch.testing.assert_close(new_policy.stddev, policy.stddev)
                torch.testing.assert_close(new_value, value)

    def test_bootstrap_does_not_skip_a_message_at_the_rollout_boundary(self):
        with torch.random.fork_rng(devices=[]):
            channel = Channel("learned", 1, 400)
            torch.manual_seed(7)
            with Batch(2, channel) as env:
                roll = Rollout(env, Team(channel), 8, seed=0)
                roll.collect()
                first = roll.symbol[0].clone()
                roll.collect()
                self.assertTrue(roll.due[0].all())
                torch.testing.assert_close(roll.obs[0, :, 11:13].argmax(-1), first)
                torch.testing.assert_close(roll.obs[0, :, -1], torch.full((2,), 0.4))


class Plateau(unittest.TestCase):
    def test_failure_floor_is_not_convergence(self):
        validation = Validation()
        for _ in range(12):
            validation.record(60, 0)
        self.assertFalse(validation.plateau)

    def test_small_gains_accumulate_but_do_not_extend_training_forever(self):
        validation = Validation()
        for score in (40, 39.9, 39.8, 39.7, 39.6):
            self.assertTrue(validation.record(score, 0.8))
        for _ in range(3):
            validation.record(40.1, 0.8)
        self.assertFalse(validation.plateau)
        validation.record(40.1, 0.8)
        self.assertTrue(validation.plateau)
        self.assertEqual(validation.best, 39.6)


if __name__ == '__main__':
    unittest.main()
