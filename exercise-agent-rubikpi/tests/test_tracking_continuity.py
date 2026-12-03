import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'payload'))
from exercise_agent.movement import Movement
from exercise_agent.workout import Workout


class TrackingContinuityTests(unittest.TestCase):
    def test_delayed_fresh_frames_survive_dashboard_polling(self):
        w = Workout(1, 2, 0)
        for i in range(14):
            at = i * 0.55
            w.observe({'valid': True, 'angle': 170}, at, at + 0.70, 160)
            w.tick(at + 0.88)
        self.assertEqual(w.phase, 'exercising')

    def test_lost_feed_cannot_complete_countdown(self):
        w = Workout(1, 1, 0)
        for i in range(10):
            at = i * .5
            w.observe({'valid': True, 'angle': 170}, at, at + .7, 160)
        self.assertEqual(w.phase, 'countdown')
        w.tick(at + 1.6)
        self.assertEqual(w.phase, 'calibration')

    def run_squat(self, lost_for, shoulder=False):
        motion = Movement('squat')
        scores = np.ones(17)
        points = np.full((17, 2), [300., 150.])
        points[[11,12]] = [300., 250.]
        points[[13,14]] = [300., 350.]

        def feed(at, degrees, hidden=False):
            a = math.radians(degrees)
            points[[15,16]] = [300 + 100 * math.sin(a), 350 - 100 * math.cos(a)]
            confidence = scores.copy()
            if hidden:
                confidence[[5,6] if shoulder else [13,14]] = 0
            return motion.process(points, confidence, at, (720,1280))[1]
        for i, degrees in enumerate([170]*5+[140,110]+[90]*5):
            feed(i*.1, degrees)
        self.assertTrue(motion.counter.reached_target)
        self.assertIsNone(feed(1.36, 90, hidden=True))
        events = []
        for i, degrees in enumerate([95,120,145]+[170]*6):
            event = feed(1.1+lost_for+i*.1, degrees)
            if event:
                events.append(event['result'])
        return events

    def test_brief_joint_or_torso_loss_preserves_observed_depth(self):
        for shoulder in (False, True):
            with self.subTest(shoulder=shoulder):
                self.assertEqual(self.run_squat(.65, shoulder), ['target'])

    def test_long_loss_discards_unfinished_rep(self):
        self.assertEqual(self.run_squat(1.1), [])


if __name__ == '__main__':
    unittest.main()
