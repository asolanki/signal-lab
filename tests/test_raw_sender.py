import unittest

import numpy as np
import torch

from raw_sender import AFFINE, CHORD, MIRRORED, PROFILE, RADIO, SENSORS, RawSender, actor, encode, population, threshold
from train import Batch, drive_stages


class RawSenderTest(unittest.TestCase):
    def test_point_sees_only_last_xy_and_speed(self):
        frames = torch.zeros(4, 59)
        frames[1, :56] = 100.
        frames[2, -3] = -1.
        frames[3, -1] = .7
        for mirror, expected in [(False, [False, False, False, True]), (True, [False, False, True, True])]:
            sender = RawSender([1., .1, 1., -.5], MIRRORED if mirror else AFFINE)
            self.assertEqual(sender.greedy(frames).tolist(), expected)

    def test_xy_is_blind_to_speed_but_can_use_both_coordinates(self):
        frames = torch.zeros(5, 59)
        frames[:, -3:] = torch.tensor([[.2, .8, .2], [.2, .8, 1.2], [-.2, .8, .6],
                                        [.5, .8, .2], [.2, .4, .2]])
        blind = RawSender([1., -1., .5], MIRRORED)
        informed = RawSender([1., -1., .2, .5], MIRRORED)
        self.assertEqual(blind.greedy(frames).tolist(), [False, False, False, True, True])
        self.assertEqual(informed.greedy(frames)[:2].tolist(), [False, True])

    def test_one_cutoff_reads_only_forward_and_includes_equality(self):
        frames = torch.randn(6, 59, generator=torch.Generator().manual_seed(42))
        frames[:, -2] = torch.tensor([.74, .75, .76, .74, .75, .76])
        weights = threshold(np.array([0., 1., .5]), local=[0.]*8, mean=.5, std=.5)
        self.assertEqual(RawSender(weights[10:], AFFINE).greedy(frames).tolist(),
                         [False, True, True]*2)

    def test_distance_sees_only_the_chord_even_when_waypoint_is_behind(self):
        frames = torch.randn(5, 59, generator=torch.Generator().manual_seed(91))
        frames[:, -3:-1] = torch.tensor([[.75, 0.], [0., -.75], [.45, .61], [.45, .59], [.2, 0.]])
        self.assertEqual(RawSender([.75], CHORD).greedy(frames).tolist(),
                         [True, True, True, False, False])

    def test_native_distance_uses_the_same_cutoff_as_replay(self):
        local = [-.5, -1., -.8, -5.3, 3., 4.7, -8., -1.5]
        seeds = np.arange(34, 58, dtype=np.uint32)
        weights = np.array([local + [-.15, 2., t] for t in (.8, .99, 1.1)], np.float32)
        results = np.empty((len(weights), len(seeds), 3), np.float32)
        with Batch(1, RADIO, road_profile=PROFILE) as env:
            population(env, weights, seeds, 100000, results, arm='chord')
        for w, rows in zip(weights, results):
            status, ticks = drive_stages(*actor(w, 'chord'), seeds)
            np.testing.assert_array_equal(rows[:, 0], status)
            np.testing.assert_array_equal(rows[:, 1], ticks)
        self.assertTrue(np.any(results[0, :, 1] != results[-1, :, 1]))

    def test_forward_native_matches_xy_with_lateral_weight_removed(self):
        local = [-.5, -1., -.8, -5.3, 3., 4.7, -8., -1.5]
        seeds = np.arange(34, 58, dtype=np.uint32)
        weights = np.array([local + [-.15, 2., t] for t in (.8, 1., 1.1)], np.float32)
        results = np.empty((len(weights), len(seeds), 3), np.float32)
        with Batch(1, RADIO, road_profile=PROFILE) as env:
            population(env, weights, seeds, 100000, results, arm='y')
        for w, rows in zip(weights, results):
            xy = [*w[:10], 0., 1., -w[10]]
            status, ticks = drive_stages(*actor(xy, 'xy'), seeds)
            np.testing.assert_array_equal(rows[:, 0], status)
            np.testing.assert_array_equal(rows[:, 1], ticks)
        self.assertTrue(np.any(results[0, :, 1] != results[-1, :, 1]))

    def test_threshold_folds_into_a_single_intercept_on_unseen_frames(self):
        rng = np.random.default_rng(12)
        for inputs, mirror in SENSORS.values():
            frames = rng.normal(size=(96, 59))
            x = frames[:, 56:58] if inputs == 2 else frames[:, -inputs:]
            z = rng.normal(size=inputs+3)
            packed = encode(z, local=[0.]*8, frames=x[:48], mirror=mirror)
            reflected = x.copy()
            reflected[:, :-1:2] *= -1
            logits = x @ z[2:-1]
            if mirror:
                logits = np.maximum(logits, reflected @ z[2:-1])
            expected = logits[48:] - logits[:48].mean() + z[-1]*logits[:48].std() >= 0
            actual = RawSender(packed[10:], MIRRORED if mirror else AFFINE).greedy(torch.tensor(frames[48:]))
            np.testing.assert_array_equal(actual.numpy(), expected)

    def test_raw_search_matches_replay_and_reversing_labels_is_harmless(self):
        local = [-.5, -1., -.8, -5.3, 3., 4.7, -8., -1.5]
        seeds = np.arange(34, 58, dtype=np.uint32)
        rng = np.random.default_rng(28)
        for arm, (inputs, mirror) in SENSORS.items():
            sender = rng.normal(0., .02, size=inputs+1).astype(np.float32)
            if inputs == 2:
                sender[:] = [.6, 1., -.62]
            else:
                sender[-4:] = [.6, 1., -.3, -.62]
            first = local + [-.15, .8] + sender.tolist()
            # Negating a mirrored max is not a max of negations. Only swap
            # labels for ordinary hyperplanes without an exact zero logit.
            second = local + [.8, -.15] + (-sender).tolist()
            weights = np.array([first, second], np.float32)
            results = np.empty((2, len(seeds), 3), np.float32)
            with Batch(1, RADIO, road_profile=PROFILE) as env:
                steps = population(env, weights, seeds, 100000, results, arm=arm)
                self.assertEqual(steps, results[:, :, 1].sum())
            for w, rows in zip(weights, results):
                status, ticks = drive_stages(*actor(w, arm), seeds)
                np.testing.assert_array_equal(rows[:, 0], status, err_msg=arm)
                np.testing.assert_array_equal(rows[:, 1], ticks, err_msg=arm)
            if not mirror:
                np.testing.assert_array_equal(results[0], results[1])
