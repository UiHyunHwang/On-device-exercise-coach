import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'payload'))
from exercise_agent import replay_memory


class ReplayMemoryTests(unittest.TestCase):
    def test_only_continuous_recorded_time_adds_mesh_frames(self):
        entries = [{'epoch': 1, 't': 0}, {'epoch': 1, 't': .2},
                   {'epoch': 2, 't': 60}, {'epoch': 2, 't': 180}]
        self.assertEqual(replay_memory.required_mib(entries), 2562)
        long_set = [{'epoch': 1, 't': i / 25} for i in range(3000)]
        self.assertEqual(replay_memory.required_mib(long_set), 3072)

    def test_low_memory_still_stops_generation(self):
        with patch.object(replay_memory, 'available_mib', return_value=2048):
            with self.assertRaisesRegex(RuntimeError, 'needs 2700 MiB'):
                replay_memory.wait_for_room(minimum_mib=2700, timeout=0)


if __name__ == '__main__':
    unittest.main()
