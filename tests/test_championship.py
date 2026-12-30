import unittest

import numpy as np

from championship import pack, race, rank, summary, total_ticks
from train import FINISHED, TICKS_PER_SECOND, VALIDATION_SEED_START


class ChampionshipTest(unittest.TestCase):
    def test_dnf_replaces_elapsed_and_changes_the_winner(self):
        # A fast but unreliable lap saves 4 s on each of nine finishes.
        # A DNF costs 60 instead of 29, so the trade reverses above 65 s.
        laps = np.full((2, 10, 3), [FINISHED, 29*TICKS_PER_SECOND, 1000.], np.float32)
        laps[0, :, 1:] = [25*TICKS_PER_SECOND, -1000.]
        for time in (1, 60*TICKS_PER_SECOND):
            laps[0, -1, :2] = [FINISHED+1, time]
            self.assertEqual(rank(laps, 60).tolist(), [0, 1])
            self.assertEqual(rank(laps, 600).tolist(), [1, 0])
            self.assertEqual(summary(laps[0], 60), dict(seconds=25., misses=1, score=28.5))
            self.assertEqual(total_ticks(laps[0], 60000), (60000+225)*TICKS_PER_SECOND)

    def test_silent_radio_and_solo_start_on_identical_trajectories(self):
        driver = np.array([-1.9, -.81, -.89, -1.41, 3.77, -3.32, -5.72, 1.1])
        seeds = np.arange(VALIDATION_SEED_START, VALIDATION_SEED_START+64, dtype=np.uint32)
        solo = pack(np.zeros(8), local=driver, navigator=None)
        bit = pack(np.zeros(10), local=driver, navigator=[.03, -1.625, 1.619])
        a = race('solo', [dict(weights=solo)], seeds)
        b = race('bit', [dict(weights=bit)], seeds)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.any(a[..., 0] == FINISHED))
        bit[8] = 2.
        boosted = race('bit', [dict(weights=bit)], seeds)
        self.assertTrue(np.any(boosted[..., 1] < a[..., 1]))
