"""Replay timed angle observations against the production counter, without a camera."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exercise-agent-rubikpi/payload'))
from exercise_agent.movement import Counter
from exercise_agent.workout import Workout


def check(exercise):
    counter = Counter(exercise)
    workout = Workout(1, 2, 0)
    for index in range(61):
        now = index / 10
        workout.observe({'valid': True, 'angle': 170}, now, now, 160)
        workout.tick(now)
    assert workout.phase == 'exercising'
    # At 10 Hz, each block includes top, descent, low hold, and confirmed return.
    results = []
    # Check an invalid movement before the final counted repetition.
    for bottom in (95, 145, 120):
        for degrees in [170] * 5 + [148, bottom] + [bottom] * 4 + [150] + [170] * 5:
            now += 0.1
            event = counter.update(degrees, now)
            if event:
                results.append(event['result'])
                if event['result'] != 'invalid':
                    workout.rep(now)
    assert results == ['target', 'invalid', 'shallow'], results
    assert (counter.total, counter.good, counter.invalid) == (2, 1, 1)
    assert workout.phase == 'complete'
    print(exercise, results, 'count=2 good=1 invalid=1 phase=complete')


if __name__ == '__main__':
    for exercise in ('squat', 'pushup'):
        check(exercise)
