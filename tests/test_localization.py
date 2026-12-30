import unittest

import numpy as np

from localization import _errors, replay
from raw_sender import RADIO, actor
from train import Batch, MAP_RANGE, drive_stages


class LocalizationTest(unittest.TestCase):
    weights = [-.5, -1., -.8, -5.3, 3., 4.7, -8., -1.5, 0., 2., .99]

    def test_straight_reprojects_longitudinal_error_within_local_window(self):
        errors = np.array([[0, -4.5], [3, 2.75], [0, -20]], np.float32)
        with Batch(3, RADIO) as env:
            env.reset(np.arange(3, dtype=np.uint32))
            env.set_course(np.zeros(3, np.int32))
            env.localize(errors)
            xy = env.preview(env.due != 0)[:, -3:-1] * MAP_RANGE
            # The third match stops at +12 m even though the fix is 20 m ahead.
            np.testing.assert_allclose(xy, [[0, 140], [-3, 140], [0, 132]], atol=1e-5)

    def test_advance_into_turn_uses_noisy_station_and_origin(self):
        with Batch(1, RADIO) as env:
            env.reset(np.array([7], np.uint32))
            env.set_course(np.array([140], np.int32))
            env.localize(np.array([[2, -10]], np.float32))
            xy = env.preview(env.due != 0)[0, -3:-1] * MAP_RANGE
            angles = (np.arange(10) + .5) / 20
            expected = [np.sin(angles).sum() - 2, 130 + np.cos(angles).sum()]
            np.testing.assert_allclose(xy, expected, atol=5e-5)

    def test_lookahead_extends_past_map_end(self):
        seeds = np.array([9], np.uint32)
        track = np.zeros((1, 2), np.float32)
        throttle = np.array([[0, 1]], np.float32)
        with Batch(1, RADIO) as env:
            env.reset(seeds)
            env.set_course(np.zeros(1, np.int32))
            while track[0, 0] < 594:
                env.listen()
                env.step(throttle, seeds)
                self.assertEqual(env.status[0], 0)
                env.lib.rally_batch_track(env.handle, track)
            env.localize(np.array([[0, -11]], np.float32))
            xy = env.preview(np.array([True]))[0, -3:-1] * MAP_RANGE
            np.testing.assert_allclose(xy, [0, 140], atol=1e-4)

    def test_paired_noise_is_keyed_by_road_not_order_or_cep(self):
        seeds = np.array([6, 17, 28], np.uint32)
        first = np.stack(list(_errors(seeds, .5, 11)))
        other = np.stack(list(_errors(seeds[[2, 0, 2]], 1.5, 11)))
        np.testing.assert_allclose(other, 3 * first[:, [2, 0, 2]], rtol=3e-7)
        self.assertFalse(np.array_equal(first[:, 0], first[:, 1]))
        self.assertFalse(np.array_equal(first[0], next(_errors(seeds, .5, 12))))

    def test_noisy_fix_changes_only_the_delayed_radio(self):
        seeds = np.array([8], np.uint32)
        entries = np.zeros(1, np.int32)
        weights = [0.] * 8 + [0., 2., 1.0001]

        def trace(errors):
            frames = []

            def capture(env, running):
                if len(frames) < 9:
                    frames.append(env.driver[0].copy())

            drive_stages(*actor(weights, 'chord'), seeds, capture, entries=entries,
                         position_errors=errors)
            return np.stack(frames)

        clean = trace(None)
        # A 3 m lateral fix moves the chord above the cutoff at transmission.
        noisy = trace(iter(np.tile(np.array([3, 0], np.float32), (60, 1, 1))))
        np.testing.assert_array_equal(noisy[:8], clean[:8])
        np.testing.assert_array_equal(noisy[8, :-2], clean[8, :-2])
        np.testing.assert_array_equal(clean[8, -2:], [1, 0])
        np.testing.assert_array_equal(noisy[8, -2:], [0, 1])

    def test_repeatable_replay_and_exact_zero_noise(self):
        seeds = np.array([7, 18, 2, 4], np.uint32)
        baseline = drive_stages(*actor(self.weights, 'chord'), seeds)
        clean = replay(self.weights, seeds, 0., 31)
        noisy = replay(self.weights, seeds, 1.5, 31)
        reverse = replay(self.weights, seeds[::-1], 1.5, 31)
        for i in range(2):
            np.testing.assert_array_equal(clean[i], baseline[i])
            np.testing.assert_array_equal(noisy[i], reverse[i][::-1])
