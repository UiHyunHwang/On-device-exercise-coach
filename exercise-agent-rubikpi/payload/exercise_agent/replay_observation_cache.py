"""Versioned sampling and input identities for replay observations."""
import hashlib
import json
from pathlib import Path

POLICY = 'shared_live_v2'


def sampling_policy(root, sid):
    path = Path(root)/'data/avatars'/sid/'observation-policy.json'
    try:
        return json.loads(path.read_text()).get('policy')
    except (OSError, ValueError):
        return None


def planned(root, sid):
    return sampling_policy(root, sid) in ('closed_sets_v1', POLICY)


def shared_inputs(root, sid):
    return sampling_policy(root, sid) == POLICY


def samples(root, sid, entries, interval):
    from .smplx_observations import paired_samples
    if not planned(root, sid):
        return paired_samples(entries, interval)
    preferred = None
    if shared_inputs(root, sid):
        from .live_pose import LiveObservations
        live = LiveObservations(root, sid)
        live.refresh()
        preferred = lambda entry: live.match(entry) is not None
    groups = sorted({(e['epoch'], e['set']) for e in entries[0]})
    result = []
    for key in groups:
        group = [[e for e in side if (e['epoch'], e['set']) == key] for side in entries]
        duration = max(e['t'] for e in group[0])-min(e['t'] for e in group[0])
        result.extend(paired_samples(group, max(.2, duration/180), stable=True, preferred=preferred))
    return sorted(result, key=lambda p: p[0]['t'])


def identity(root, sid, cid, interval, policy):
    root = Path(root)
    files = [root/'data/replay_images'/sid/'index.jsonl',
             root/'data/avatars'/sid/'observation-policy.json']
    files += [root/'data/poses'/(sid+suffix) for suffix in ('.jsonl', '.details.jsonl', '.tracking.jsonl')]
    files += [root/'exercise_agent'/name for name in ('smplx_observations.py', 'replay_speed.py',
              'replay_observation_cache.py', 'vision.py', 'wholebody.py', 'npu.py', 'temporal_stereo.py',
              'live_pose.py', 'precision.py', 'replay_capture.py')]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None for p in files}
    weights = {}
    for folder in ('npu', 'rtmpose_l', 'rtmw_wholebody'):
        for p in sorted((root/'models'/folder).rglob('*')):
            if p.is_file():
                stat = p.stat()
                weights[str(p.relative_to(root))] = [stat.st_size, stat.st_mtime_ns]
    for side in (0, 1):
        p = root/'data/replay_images'/sid/f'camera{side}.mjpg'
        if p.exists():
            stat = p.stat()
            weights[str(p.relative_to(root))] = [stat.st_size, stat.st_mtime_ns]
    value = dict(version=1, calibration=cid, interval=interval, policy=policy, files=hashes, weights=weights)
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
