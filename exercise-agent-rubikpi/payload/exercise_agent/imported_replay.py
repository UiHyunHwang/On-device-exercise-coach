"""Validate and atomically select an externally fitted replay."""
import argparse
import fcntl
import hashlib
import json
import re
import shutil
import time
from pathlib import Path
import numpy as np
from .avatar import atomic_json, identifier


def sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def validate(source):
    source = Path(source)
    meta = json.loads((source/'status.json').read_text())
    sid = identifier(meta['source_session'])
    name = meta['replay_file']
    if meta.get('state') != 'ready' or meta.get('backend') != 'moro_smplx_stereo':
        raise ValueError('Unsupported imported replay')
    if not re.fullmatch(r'replay-smplx-[a-f0-9]{16}\.npz', name):
        raise ValueError('Invalid replay filename')
    mesh = source/name
    if sha256(mesh) != meta['replay_sha256']:
        raise ValueError('Replay checksum mismatch')
    calpath = source/'calibration.json'
    cal = json.loads(calpath.read_text())
    if sha256(calpath) != meta['calibration_sha256'] or not cal.get('quality_passed'):
        raise ValueError('Calibration validation mismatch')
    if cal.get('validation_scope', {}).get('session') != sid:
        raise ValueError('Calibration belongs to another recording')
    with np.load(mesh, allow_pickle=False) as z:
        v, f, t = z['vertices'], z['faces'], z['times']
        n = meta['frames']
        if v.ndim != 3 or v.shape[0] != n or v.shape[2] != 3 or not np.isfinite(v).all():
            raise ValueError('Invalid mesh vertices')
        if f.ndim != 2 or f.shape[1] != 3 or not f.size or f.min() < 0 or f.max() >= v.shape[1]:
            raise ValueError('Invalid mesh faces')
        if t.shape != (n,) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError('Invalid time axis')
        if not np.array_equal(t, meta['times']):
            raise ValueError('Metadata time axis mismatch')
        for key in ('reliable', 'sets', 'segments', 'ground_supported', 'stereo_fit_landmarks'):
            if len(meta[key]) != n:
                raise ValueError('Metadata frame count mismatch: '+key)
        if not np.array_equal(z['stereo_fit_mask'].sum(1), meta['stereo_fit_landmarks']):
            raise ValueError('Stereo usage labels do not match applied constraints')
        if z['ground_supported'].any() or any(meta['ground_supported']):
            raise ValueError('This export has no measured floor transform')
        if not np.array_equal(z['reliable'], meta['reliable']):
            raise ValueError('Reliability labels mismatch')
    return meta


def install(root, source):
    root, source = Path(root), Path(source)
    meta = validate(source)
    folder = root/'data/avatars'/meta['source_session']
    if not folder.is_dir():
        raise ValueError('Import requires the existing recorded session')
    lockpath = folder.parent/'worker.lock'
    with lockpath.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = folder/'status.json'
        if old.exists():
            backup = folder/('status.before-smplx-'+str(time.time_ns())+'.json')
            shutil.copy2(old, backup)
        for filename in (meta['replay_file'], 'calibration.json'):
            target = folder/(filename if filename != 'calibration.json' else
                'calibration-smplx-'+meta['calibration_sha256'][:16]+'.json')
            temporary = target.with_suffix(target.suffix+'.incoming')
            shutil.copyfile(source/filename, temporary)
            temporary.replace(target)
        atomic_json(old, meta)
    return meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    result = install(args.root, args.source)
    print(json.dumps({k:result[k] for k in ('source_session', 'model', 'replay_file', 'stereo_summary')}))
