"""Set progression and timers. Only the exercising phase permits rep counting."""
import math


class Workout:
    def __init__(self, sets, reps, rest_seconds):
        for value, low, high, label in ((sets, 1, 30, '세트'), (reps, 1, 200, '횟수'),
                                        (rest_seconds, 0, 600, '휴식 시간')):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'{label}은 {low}~{high} 사이의 정수로 입력해 주세요.')
        self.sets, self.reps, self.rest_seconds = sets, reps, rest_seconds
        self.current_set = 1
        self.set_count = self.completed_sets = 0
        self.phase = 'calibration'
        self.deadline = self.ready_since = self.last_ready = self.counting_since = None
        self.paused = False
        self.remaining = None

    def calibrate(self):
        self.phase = 'calibration'
        self.deadline = self.ready_since = self.last_ready = self.counting_since = None

    def observe(self, observation, at, now, up):
        if self.paused:
            return
        ready = observation.get('valid') and observation.get('angle', 0) >= up and 0 <= now-at <= .8
        if not ready:
            self.ready_since = self.last_ready = None
            if self.phase in ('announcing', 'countdown'):
                self.calibrate()
            return
        if self.last_ready is None or at-self.last_ready > .8:
            self.ready_since = at
        self.last_ready = at
        if self.phase == 'calibration' and at-self.ready_since >= 1:
            self.phase = 'announcing'
            self.deadline = now+1.5

    def tick(self, now):
        if self.paused:
            return
        if self.phase in ('announcing', 'countdown') and (self.last_ready is None or now-self.last_ready > .8):
            self.calibrate()
        elif self.phase == 'rest' and now >= self.deadline:
            self.current_set += 1
            self.set_count = 0
            if self.last_ready is not None and now-self.last_ready <= .8 and now-self.ready_since >= 1:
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
    count, good, invalid = counter.total, counter.good, counter.invalid
    if not count:
        return '완료한 반복이 없어 자세에 대한 전반적인 피드백을 만들기 어려워요.'
    text = f'총 {count}회를 완료했고, {good}회는 설정한 목표 깊이에 도달했어요. '
    if count == good:
        text += '기록된 모든 반복에서 목표 깊이까지 내려갔다가 다시 펴는 동작을 확인했어요. '
    else:
        text += f'{count-good}회는 최소 인정 범위를 채웠지만 목표 깊이 또는 유지 시간을 채우지 못했어요. 다음에는 편안한 범위에서 깊이와 속도를 일정하게 유지해 보세요. '
    if invalid:
        text += f'미인정 동작은 {invalid}회였어요. 최소 깊이와 동작 시간을 채운 뒤 다시 펴 주세요. '
    return text+'이 피드백은 카메라에서 측정한 관절각과 반복 기록을 기준으로 합니다.'
