import unittest

import numpy as np
import torch

from optimizer_study import policy
import raw_sender as raw
from ten_numbers import CAL, SOLO, THREE, TWO, candidate, compare, pack
from train import VALIDATION_SEED_START, drive_stages


class FrozenStudyTest(unittest.TestCase):
    parent = [-1.9, -.81, -.89, -1.41, 3.77, -3.32, -5.72, 1.1]

    def test_two_numbers_preserve_startup_and_zero_bit_at_any_speed(self):
        team, _ = raw.actor(pack(self.parent, TWO, [139., 2.]), 'chord')
        solo, _ = policy(self.parent)
        sensors = torch.randn(12, 13, generator=torch.Generator().manual_seed(7))
        sensors[:, 11:] = torch.tensor([[0., 0.], [1., 0.], [0., 1.]] * 4)
        expected = solo.driver.mean(sensors[:, :11]).detach()
        expected[:, 1] += 2*sensors[:, 12]
        torch.testing.assert_close(team.driver.controls(sensors), torch.tanh(expected))

    def test_gain_trim_calibrates_only_pedal_without_touching_the_parent(self):
        template = np.array(self.parent, np.float32)
        weights = pack(template, CAL, [[1., 0.], [1.4, -.15]])
        base, calibrated = [policy(w)[0] for w in weights]
        sensors = torch.randn(20, 11, generator=torch.Generator().manual_seed(7))
        expected = base.driver.mean(sensors).detach()
        expected[:, 1] = 1.4*(expected[:, 1]-.15)
        torch.testing.assert_close(calibrated.driver.controls(sensors), torch.tanh(expected))
        np.testing.assert_array_equal(template, np.array(self.parent, np.float32))

    def test_two_and_asymmetric_match_when_response_to_zero_is_zero(self):
        seeds = np.arange(VALIDATION_SEED_START, VALIDATION_SEED_START+64, dtype=np.uint32)
        team = {a: candidate(self.parent, a, p) for a, p in [
            (SOLO, []), (CAL, [1, 0]), (TWO, [139.3, 2]), (THREE, [139.3, 2, 0])]}
        result = compare(1, team, seeds)
        self.assertEqual(result['scores'][SOLO], result['scores'][CAL])
        self.assertEqual(result['scores'][TWO], result['scores'][THREE])
        self.assertEqual(result['twoVs'][THREE]['faster'], 0)
        self.assertEqual(result['twoVs'][THREE]['savedSeconds'], 0)
        self.assertGreater(result['twoVs'][SOLO]['faster'], 0)
        a, channel = raw.actor(team[TWO]['weights'], 'chord')
        bits = []
        def capture(env, active):
            if len(bits) <= 8:
                bits.append(env.driver[:, 11:13].copy())
        drive_stages(a, channel, seeds, capture)
        self.assertFalse(np.any(bits[:8]))
        self.assertTrue(np.all(bits[8].sum(axis=1) == 1))
        self.assertEqual(set(bits[8][:, 1]), {0., 1.})
