"""Set progression and timers. Only the exercising phase permits rep counting."""
import math


class Workout:
    def __init__(self, sets, reps, rest_seconds):
        for value, low, high, label in ((sets, 1, 30, 'Sets'), (reps, 1, 200, 'Reps'),
                                        (rest_seconds, 0, 600, 'Rest time')):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'{label} must be a whole number from {low} to {high}.')
        self.sets, self.reps, self.rest_seconds = sets, reps, rest_seconds
        self.current_set = 1
        self.set_count = self.completed_sets = 0
        self.arm_occluded = False
        self.phase = 'calibration'
        self.deadline = self.ready_since = self.last_ready = self.last_ready_received = self.counting_since = None
        self.paused = False
        self.remaining = None

    def calibrate(self):
        self.arm_occluded = False
        self.phase = 'calibration'
        self.deadline = self.ready_since = self.last_ready = self.last_ready_received = self.counting_since = None

    def observe(self, observation, at, now, up):
        if self.paused:
            return
        if self.arm_occluded and self.last_ready is not None and now-self.last_ready > .45:
            self.tick(now)
        # Bridge a brief arm-tracking dropout, but require a fresh valid frame to advance.
        self.arm_occluded = bool(observation.get('arm_occluded') and self.last_ready is not None
                                 and 0 <= now-self.last_ready <= .45 and 0 <= now-at <= .8)
        if self.arm_occluded:
            return
        ready = observation.get('valid') and observation.get('angle', 0) >= up and 0 <= now-at <= .8
        if not ready:
            self.ready_since = self.last_ready = None
            if self.phase in ('announcing', 'countdown'):
                self.calibrate()
            return
        if self.last_ready is None or at-self.last_ready > .8:
            if self.phase in ('announcing', 'countdown'):
                self.calibrate()
            self.ready_since = at
        self.last_ready = at
        self.last_ready_received = now
        if self.phase == 'calibration' and at-self.ready_since >= 1:
            self.phase = 'announcing'
            self.deadline = now+1.5
        elif self.phase in ('announcing', 'countdown'):
            self.tick(now)

    def tick(self, now):
        if self.paused:
            return
        if self.arm_occluded and self.last_ready is not None:
            if now-self.last_ready > .45:
                self.ready_since = self.last_ready = None
                self.arm_occluded = False
            elif self.phase in ('announcing', 'countdown'):
                return
        if self.phase in ('announcing', 'countdown') and (self.last_ready is None or now-self.last_ready > .8):
            # A slow, valid result may arrive shortly before its capture timestamp expires.
            # Wait for the next fresh observation before advancing the countdown.
            if self.last_ready_received is None or now-self.last_ready_received > .8:
                self.calibrate()
            return
        elif self.phase == 'rest' and now >= self.deadline:
            self.current_set += 1
            self.set_count = 0
            if not self.arm_occluded and self.last_ready is not None and now-self.last_ready <= .8 and now-self.ready_since >= 1:
                self.phase = 'countdown'
                self.deadline = now+3
            else:
                self.calibrate()
        elif self.phase == 'announcing' and now >= self.deadline:
            self.phase = 'countdown'
            self.deadline = now+3
        elif self.phase == 'countdown' and now >= self.deadline:
            self.phase = 'exercising'
            self.counting_since = now
            self.deadline = None

    def rep(self, now):
        if self.paused or self.phase != 'exercising':
            return False
        self.set_count += 1
        if self.set_count < self.reps:
            return False
        self.completed_sets += 1
        self.phase = 'complete' if self.completed_sets == self.sets else 'rest'
        self.deadline = None if self.phase == 'complete' else now+self.rest_seconds
        self.ready_since = self.last_ready = self.counting_since = None
        return True

    def pause(self, now):
        if self.paused:
            return
        self.remaining = max(0, self.deadline-now) if self.deadline is not None else None
        self.paused = True

    def resume(self, now):
        if not self.paused:
            return
        self.paused = False
        if self.phase == 'rest':
            self.deadline = now+(self.remaining or 0)
            self.ready_since = self.last_ready = None
        else:
            self.calibrate()
        self.remaining = None

    def snapshot(self, now):
        remaining = self.remaining if self.paused else max(0, self.deadline-now) if self.deadline is not None else None
        return dict(sets=self.sets, reps=self.reps, rest_seconds=self.rest_seconds,
                    current_set=self.current_set, set_count=self.set_count, completed_sets=self.completed_sets,
                    phase=self.phase, paused=self.paused, remaining_seconds=math.ceil(remaining) if remaining is not None else None,
                    remaining_exact=remaining, start_signal=self.phase == 'exercising' and self.counting_since is not None and now-self.counting_since < 1)

    @classmethod
    def restore(cls, saved, now):
        workout = cls(saved['sets'], saved['reps'], saved['rest_seconds'])
        for key in ('current_set', 'set_count', 'completed_sets', 'paused'):
            setattr(workout, key, saved[key])
        if saved['phase'] in ('rest', 'complete'):
            workout.phase = saved['phase']
            workout.remaining = saved.get('remaining_exact', saved['remaining_seconds'])
            if workout.phase == 'rest':
                workout.deadline = now+(workout.remaining or 0)
        return workout


def feedback(counter):
    return rep_feedback(counter.total, counter.good, counter.invalid)


def rep_feedback(count, good, invalid):
    if not count:
        return 'There are no completed reps to review.'
    text = f'Completed reps: {count}. Reps that reached the target depth: {good}. '
    if count != good:
        text += f'{count-good} met the minimum requirements for a counted rep. '
    if invalid:
        text += f'Movements that were not counted: {invalid}. '
    return text+'This feedback is based on camera-measured joint angles and the rep count.'
