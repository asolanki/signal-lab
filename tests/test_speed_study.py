import unittest

import torch

from raw_sender import AFFINE, CHORD, RawSender
from speed_study import HeadingBias, REPORT_SIZE, choices, useful


class SpeedStudyTest(unittest.TestCase):
    def test_heading_bias_can_change_forward_but_not_distance(self):
        frame = torch.zeros(1, 59)
        frame[0, -2] = 1.
        forward, distance = RawSender([.995], AFFINE), RawSender([.995], CHORD)
        self.assertTrue(forward.greedy(frame).item())
        for degrees in (-8, 8):
            self.assertFalse(HeadingBias(forward, degrees).greedy(frame).item())
            self.assertTrue(HeadingBias(distance, degrees).greedy(frame).item())

    def test_long_run_and_restarts_can_retain_only_their_own_feasible_picks(self):
        def candidate(seconds, misses=0):
            return dict(seconds=seconds, finished=2048-misses)

        runs = [dict(restart=0, blocks=[candidate(28), candidate(25), candidate(20, 3), candidate(27)]),
                dict(restart=1, blocks=[candidate(24, 2)]),
                dict(restart=2, blocks=[candidate(21, 5)]),
                dict(restart=3, blocks=[candidate(26)])]
        self.assertEqual({k: p['seconds'] for k, p in choices(runs).items()},
                         {'1x': 28, '4x': 25, '4x1': 24})
        runs[0]['blocks'][0] = candidate(23)
        self.assertEqual(choices(runs)['4x1']['seconds'], 23)
        self.assertEqual(choices(runs)['4x']['seconds'], 23)

    def test_fast_but_unreliable_or_constant_policy_does_not_qualify(self):
        point = dict(finished=REPORT_SIZE-4, cappedSeconds=26.,
                     constant0={'cappedSeconds': 27.}, constant1={'cappedSeconds': 50.})
        self.assertTrue(useful(point, 27.))
        self.assertFalse(useful(point, 26.99))
        self.assertFalse(useful(dict(point, finished=REPORT_SIZE-5), 27.))
        self.assertFalse(useful(dict(point, constant0={'cappedSeconds': 26.}), 27.))
        self.assertFalse(useful(dict(point, constant1={'cappedSeconds': 25.}), 27.))
