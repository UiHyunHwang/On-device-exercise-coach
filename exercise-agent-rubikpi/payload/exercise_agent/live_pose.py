"""Exact-frame, model-versioned reuse of live network observations."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(maxsize=8)
def _fingerprint(files):
    digest = hashlib.sha256(b'live-pose-v1')
    for name, _, _ in files:
        with Path(name).open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
    return digest.hexdigest()


def fingerprint(root, context='pose_hrnet_w8a16.bin'):
    root = Path(root)
    paths = [root/'models/rtmpose_l/end2end.onnx', root/'models/npu'/context]
    paths += [root/'exercise_agent'/name for name in ('vision.py', 'precision.py', 'npu.py', 'live_pose.py')]
    try:
        return _fingerprint(tuple((str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths))
    except OSError:
        return None


def record(snapshot, packet, epoch):
    if snapshot is None or packet is None or not packet.get('jpeg'):
        return None
    return dict(snapshot, camera=0, epoch=epoch, at=packet['at'], sequence=packet['sequence'],
        source_sequence=packet['source_sequence'], pts_ns=packet['pts_ns'],
        size=list(packet['frame'].shape[1::-1]), jpeg_sha256=hashlib.sha256(packet['jpeg']).hexdigest())


class LiveObservations:
    def __init__(self, root, sid):
        self.path = Path(root)/'data/poses'/f'{sid}.jsonl'
        self.fingerprint = fingerprint(root)
        self.stamp = None
        self.rows = {}

    def refresh(self):
        try:
            stat = self.path.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
            if stamp == self.stamp:
                return
            rows = {}
            for line in self.path.read_text().splitlines():
                try:
                    row = json.loads(line)
                    live = row.get('live_observation')
                    if isinstance(live, dict):
                        key = (live.get('epoch'), row.get('set'), live.get('sequence'), live.get('at'))
                        rows[key] = (row, live)
                except (ValueError, TypeError, AttributeError):
                    continue
            self.rows, self.stamp = rows, stamp
        except OSError:
            self.rows = {}

    def match(self, entry):
        if entry['camera'] != 0 or self.fingerprint is None:
            return None
        pair = self.rows.get((entry['epoch'], entry['set'], entry['sequence'], entry['at']))
        if pair is None:
            return None
        row, live = pair
        if (live.get('model_identity') != self.fingerprint or live.get('camera') != 0
                or row.get('camera_sequence') != entry['sequence'] or row.get('at') != entry['at']
                or row.get('observation_source') != 'network' or row.get('size') != entry['size']
                or any(live.get(k) != entry.get(k) for k in ('source_sequence', 'pts_ns', 'size'))
                or not isinstance(live.get('jpeg_sha256'), str) or len(live['jpeg_sha256']) != 64):
            return None
        try:
            result = {k: np.asarray(live[k], np.float32) for k in
                      ('bbox', 'points', 'scores', 'fast_points', 'fast_scores')}
            if result['bbox'].shape != (4,) or not np.isfinite(result['bbox']).all():
                return None
            x1, y1, x2, y2 = result['bbox']
            if x2 <= x1 or y2 <= y1:
                return None
            for prefix in ('', 'fast_'):
                p, s = result[prefix+'points'], result[prefix+'scores']
                if p.shape != (17, 2) or s.shape != (17,) or not np.isfinite(p).all() or not np.isfinite(s).all():
                    return None
            if np.count_nonzero(result['scores'][5:17] > .55) < 10:
                return None
            result['jpeg_sha256'] = live['jpeg_sha256']
            return result
        except (KeyError, TypeError, ValueError):
            return None

    def lookup(self, entry, jpeg_sha256):
        result = self.match(entry)
        if result is not None and result['jpeg_sha256'] == jpeg_sha256:
            return result
        return None
