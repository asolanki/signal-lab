import unittest

from frontier import fastest, mark_frontier
from handoff import choose


class ReliabilitySelection(unittest.TestCase):
    def test_fast_crashes_lose_to_a_qualifier_and_best_fallback_survives(self):
        fast = dict(finished=998, seconds=29.5)
        slower = dict(finished=999, seconds=32.)
        safe = dict(finished=1000, seconds=34.)
        failed = dict(finished=0, seconds=None)
        self.assertIs(fastest([fast, safe, slower], 0.999, 1000), slower)
        self.assertIs(fastest([failed, fast, slower], 1.0, 1000), slower)

    def test_fallback_is_per_target_and_does_not_replace_the_measured_branch(self):
        parent = dict(finished=2048, seconds=35.)
        fast = dict(finished=2045, seconds=32.)
        safe = dict(finished=2048, seconds=36.)
        points = choose([fast, safe], parent)
        self.assertEqual(points, [fast, safe])
        self.assertEqual(fast['targets'], [0.9, 0.98])
        self.assertEqual(fast['fallback'], [])
        self.assertEqual(safe['targets'], [0.999])
        self.assertEqual(safe['fallback'], [0.999])
        self.assertEqual(safe['seconds'], 36.)

    def test_frontier_is_per_architecture_and_retains_ties_not_failures(self):
        rows = [('8', 0, None), ('8', 10, 33), ('8', 10, 34), ('8', 9, 32),
                ('8', 8, 32), ('8', 9, 32), ('16', 10, 31), ('8+8', 9, 36)]
        points = [dict(arch=a, finished=f, seconds=t) for a, f, t in rows]
        mark_frontier(points)
        self.assertEqual([p['frontier'] for p in points], [False, True, False, True, False, True, True, True])
