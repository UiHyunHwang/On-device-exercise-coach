"""Rest-only observation processing with a shared live-inference gate."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from .avatar import atomic_json, identifier


def gate_file(root):
    folder = Path(root)/'data/avatars'
    folder.mkdir(parents=True, exist_ok=True)
    return (folder/'preprocess.lock').open('a+')


class RestReplay:
    def __init__(self, engine, enabled=True):
        self.engine = engine
        self.root = engine.root
        self.enabled = enabled
        self.process = None
        self.sid = None
        self.log = None
        self.closed = threading.Event()
        self.state_lock = threading.RLock()
        self.thread = None

    def start(self):
        if self.enabled and self.thread is None:
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

    def snapshot(self):
        with self.engine.lock:
            e = self.engine
            w = e.workout
            state = dict(session=e.session_id, phase=w.phase if w else None, active=e.active,
                         archived=e.archived, busy=e.busy, paused=w.paused if w else False,
                         closed_set=w.completed_sets if w else 0,
                         deadline=w.deadline if w else None, updated=time.monotonic())
            if e.archived and not e.active:
                state.update(phase='finished', closed_set=1000)
        return state

    def publish(self):
        state = self.snapshot()
        with self.state_lock:
            if self.sid:
                state['cancelled'] = self.closed.is_set() or state['session'] != self.sid
                atomic_json(self.root/'data/avatars'/self.sid/'prefetch-control.json', state)
        return state

    def live_gate(self):
        if not self.enabled:
            return None
        stream = gate_file(self.root)
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return stream
        except BlockingIOError:
            stream.close()
            return False

    def resting(self):
        w = self.engine.workout
        return bool(self.enabled and w and not w.paused and w.phase == 'rest'
                    and w.deadline and time.monotonic() < w.deadline-1.5)

    def before_llm(self):
        if self.enabled:
            self.publish()
            with gate_file(self.root) as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)

    def stop_worker(self):
        p = self.process
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill();p.wait(timeout=3)
        if self.log:
            self.log.close();self.log = None
        self.process = None

    def run(self):
        from .replay_observation_cache import planned
        while not self.closed.wait(.05):
            try:
                state = self.publish()
                if self.sid and state['session'] != self.sid:
                    self.stop_worker();self.sid = None
                sid = state['session']
                if (self.process is None and sid and state['phase'] == 'rest' and state['closed_set']
                        and not state['busy'] and not state['paused'] and planned(self.root, sid)
                        and state['deadline'] and time.monotonic() < state['deadline']-3):
                    self.sid = sid
                    self.publish()
                    folder = self.root/'data/avatars'/sid
                    self.log = (folder/'prefetch.log').open('w')
                    self.process = subprocess.Popen([str(self.root/'.venv/bin/python'), '-m',
                        'exercise_agent.replay_prefetch', '--root', str(self.root), '--session', sid],
                        cwd=self.root, stdout=self.log, stderr=subprocess.STDOUT,
                        env={**os.environ, 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1'})
            except Exception:
                import logging
                logging.getLogger(__name__).exception('Replay prefetch unavailable')
                self.stop_worker()
                self.closed.wait(1)
        self.publish()
        self.stop_worker()

    def wait(self, sid, timeout=240):
        self.publish()
        p = self.process
        if self.sid != sid or p is None:
            return
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.stop_worker()

    def status(self):
        result = dict(enabled=self.enabled, session_id=self.sid,
                      running=bool(self.process and self.process.poll() is None))
        if self.sid:
            try:
                result.update(json.loads((self.root/'data/avatars'/self.sid/'prefetch-progress.json').read_text()))
            except (OSError, ValueError):
                pass
        return result

    def close(self):
        self.closed.set()
        if self.thread:
            self.thread.join(timeout=8)


class StreamPlan:
    def __init__(self, root, sid):
        self.root, self.sid = Path(root), sid
        self.folder = self.root/'data/avatars'/sid
        self.lock = gate_file(root)
        self.done = set()
        self.total = 0
        self.work_start = None
        policy = json.loads((self.folder/'observation-policy.json').read_text())
        self.exercise = policy.get('exercise','squat')

    def state(self):
        state = json.loads((self.folder/'prefetch-control.json').read_text())
        if state.get('cancelled') or time.monotonic()-state['updated'] > 5:
            raise RuntimeError('Prefetch controller stopped')
        return state

    @staticmethod
    def allowed(state, now):
        if state.get('busy') or state.get('paused'):
            return False
        return state['phase'] == 'finished' or (state['phase'] == 'rest'
            and state.get('deadline') is not None and now < state['deadline']-1.5)

    def acquire(self):
        while True:
            state = self.state()
            if self.allowed(state, time.monotonic()):
                try:
                    fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    state = self.state()
                    if self.allowed(state, time.monotonic()):
                        self.work_start = time.monotonic()
                        return state
                    self.release()
                except BlockingIOError:
                    pass
            time.sleep(.02)

    def release(self):
        fcntl.flock(self.lock, fcntl.LOCK_UN)

    def pairs(self):
        from .avatar import load_pose_rows
        from .replay_capture import ImageArchive
        from .replay_observation_cache import samples
        from .replay_speed import adaptive_pairs
        while True:
            state = self.acquire()
            archive = ImageArchive(self.root, self.sid, set_number=1)
            rows = load_pose_rows(self.root, self.sid)
            pairs = [p for p in samples(self.root, self.sid, archive.entries, .2)
                     if p[0]['set'] <= state['closed_set']]
            precise = {(e['epoch'], e['set'], e['sequence'], side)
                       for pair in adaptive_pairs(pairs, rows, self.exercise)
                       for side, e in enumerate(pair) if e is not None}
            pending = [p for p in pairs if (p[0]['epoch'], p[0]['set'], p[0]['sequence']) not in self.done]
            self.release()
            if not pending and state['phase'] == 'finished':
                return
            for pair in pending:
                self.acquire()
                key = (pair[0]['epoch'], pair[0]['set'], pair[0]['sequence'])
                self.done.add(key)
                yield pair, precise
            # Only set 1 is prefetched. Once drained, check for late
            # archive writes once at finish instead of rescanning every rest.
            if not pending:
                while self.state()['phase'] != 'finished':
                    time.sleep(.2)

    def completed(self):
        self.total += 1
        with (self.folder/'prefetch-work.jsonl').open('a') as log:
            log.write(json.dumps(dict(start=self.work_start, end=time.monotonic()))+'\n')
        atomic_json(self.folder/'prefetch-progress.json', dict(phase='processing', pairs=self.total))
        self.release()

    def close(self):
        self.lock.close()


def run(root, sid):
    if hasattr(os, 'sched_getaffinity') and {4, 5, 6, 7} <= os.sched_getaffinity(0):
        os.sched_setaffinity(0, {4, 5, 6, 7})
    from .smplx_observations import collect
    from .replay_observation_cache import identity
    root = Path(root);folder = root/'data/avatars'/sid
    plan = StreamPlan(root, sid)
    output = folder/'prefetch'
    try:
        plan.acquire()
        collect(root, sid, output, interval=.2, parallel=True, adaptive=True, stream=plan)
        details = json.loads((output/'observations.json').read_text())
        details.update(sampling_interval=.2, complete=True,
            input_identity=identity(root, sid, details['calibration_id'], .2, 'adaptive_v2'))
        (output/'observations.npz').replace(folder/'board-observations.npz')
        atomic_json(folder/'board-observations.json', details)
        atomic_json(folder/'prefetch-progress.json', dict(phase='ready', pairs=plan.total))
    except Exception as exc:
        atomic_json(folder/'prefetch-progress.json', dict(phase='fallback', message=str(exc), pairs=plan.total))
        raise
    finally:
        plan.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--session', required=True)
    args = parser.parse_args()
    run(args.root, identifier(args.session))
