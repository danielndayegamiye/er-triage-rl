import unittest
import numpy as np
from triage import Shift, evaluate, highest, longest


class TestQueue(unittest.TestCase):
    def test_repeatable(self):
        for rule in (highest, longest):
            self.assertEqual(evaluate(rule, 10), evaluate(rule, 10))

    def test_sequence(self):
        for seed in range(100):
            shift = Shift()
            obs = shift.reset(seed)
            while shift.clock < 480:
                self.assertEqual(obs.shape, (61,))
                self.assertTrue(np.all((obs >= 0) & (obs <= 1)))
                before = shift.clock
                obs, reward, done = shift.step(highest(obs))
                self.assertGreater(shift.clock, before)
                self.assertEqual(done, shift.clock >= 480)
                self.assertLessEqual(reward, 0)
            self.assertLessEqual(shift.stats['late'], shift.stats['urgent'])

    def test_known_queue(self):
        shift = Shift()
        shift.reset(1)
        shift.clock = 30
        shift.queue = [(5, 0, 30), (2, 10, 75)]
        shift.events = []
        self.assertEqual(highest(shift.observe()), 1)
        self.assertEqual(longest(shift.observe()), 0)
        shift.step(1)
        self.assertEqual(shift.stats['weighted_wait'], 140)
        self.assertEqual(shift.stats['late'], 1)
