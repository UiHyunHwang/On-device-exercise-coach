"""Board-only sparse image observations for the parametric replay."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from .avatar import replay_set
import cv2
import numpy as np
from .avatar import atomic_json, identifier, load_pose_rows
from .replay_capture import ImageArchive


def calibration_for_session(root, sid, rows):
    root = Path(root)
    folder = root/'data/avatars'/sid
    for path in sorted(folder.glob('calibration-smplx-*.json')):
        data = json.loads(path.read_text())
        if (data.get('quality_passed') and data.get('scene_validation', {}).get('passed')
                and data.get('validation_scope', {}).get('session') == sid):
            return data, hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    ids = {r.get('camera_calibration') for r in rows if r.get('camera_calibration')}
    if len(ids) == 1:
        cid = identifier(next(iter(ids)))
        path = root/'data/poses/calibrations'/f'{cid}.json'
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()[:16] == cid:
            data = json.loads(path.read_text())
            if data.get('quality_passed') and not data.get('validation_scope'):
                return data, cid
    return None, None


def paired_samples(entries, interval=.20, stable=False, preferred=None):
    right = {}
    for e in entries[1]:
        right.setdefault((e['epoch'], e['set'], tuple(e['size'])), []).append(e)
    groups = {}
    for e in entries[0]:
        groups.setdefault((e['epoch'], e['set'], tuple(e['size'])), []).append(e)
    out = []
    for key, left in groups.items():
        other = right.get(key, [])
        stamps = np.array([e['pts_ns'] for e in other], dtype=np.int64)
        buckets = {}
        for e in left:
            pair = None
            if len(stamps):
                k = int(np.argmin(abs(stamps-e['pts_ns'])))
                if abs(int(stamps[k])-e['pts_ns']) <= 45_000_000:
                    pair = other[k]
            bucket = int((e['t']-left[0]['t'])/interval+(1e-7 if stable else 0))
            delta = abs(pair['pts_ns']-e['pts_ns']) if pair else 10**12
            # Reuse only within the existing stereo synchronization limit.
            rank = (delta > 10_000_000, not (delta <= 10_000_000 and preferred(e)), delta) if preferred else (delta,)
            if bucket not in buckets or rank < buckets[bucket][0]:
                buckets[bucket] = (rank, e, pair)
        out.extend((e, r) for _, e, r in buckets.values())
    return sorted(out, key=lambda x: x[0]['t'])


def triangulate(points, scores, calibration, delta_ms):
    n = points.shape[1]
    if calibration is None:
        return np.zeros((n, 3), np.float32), np.zeros(n, bool), points.copy()
    c = calibration
    k = [np.asarray(c[f'K{s}'], float) for s in (0, 1)]
    r, t = np.asarray(c['R'], float), np.asarray(c['T'], float).reshape(3)
    uv = np.stack([cv2.undistortPoints(points[s].astype(np.float32).reshape(-1, 1, 2),
        k[s], np.asarray(c[f'D{s}'], float), P=k[s]).reshape(-1, 2) for s in (0, 1)])
    h = cv2.triangulatePoints(k[0]@np.c_[np.eye(3), np.zeros(3)], k[1]@np.c_[r, t],
                             uv[0].T.astype(float), uv[1].T.astype(float)).T
    xyz = h[:, :3]/np.where(abs(h[:, 3:]) > 1e-9, h[:, 3:], np.nan)
    other = xyz@r.T+t
    projected = [x@intrinsic.T for x, intrinsic in zip((xyz, other), k)]
    error = np.maximum(*[np.linalg.norm(q[:, :2]/np.maximum(q[:, 2:], 1e-6)-u, axis=1)
                          for q, u in zip(projected, uv)])
    ray0 = xyz/np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1e-6)
    ray1 = other@r
    ray1 /= np.maximum(np.linalg.norm(ray1, axis=1, keepdims=True), 1e-6)
    angle = np.degrees(np.arccos(np.clip((ray0*ray1).sum(1), -1, 1)))
    valid = ((scores.min(0) > .7) & (error < 2) & (angle > .5) & (xyz[:, 2] > .5)
             & (xyz[:, 2] < 6) & (other[:, 2] > .5) & (abs(delta_ms) <= 10)
             & np.isfinite(xyz).all(1))
    valid[:5] = False
    width, height = c['image_size']
    for p in points:
        valid &= (p[:, 0] > 8) & (p[:, 0] < width-8) & (p[:, 1] > 8) & (p[:, 1] < height-8)
    for a, b, low, high in [(5, 6, .12, .7), (11, 12, .08, .55), (5, 7, .1, .6),
                           (6, 8, .1, .6), (7, 9, .08, .6), (8, 10, .08, .6),
                           (11, 13, .15, .8), (12, 14, .15, .8), (13, 15, .15, .8), (14, 16, .15, .8)]:
        if valid[a] and valid[b] and not low < np.linalg.norm(xyz[a]-xyz[b]) < high:
            valid[[a, b]] = False
    return np.where(valid[:, None], xyz, 0).astype(np.float32), valid, uv.astype(np.float32)


def collect(root, sid, output, interval=.20, parallel=True, adaptive=False, stream=None, reuse_live=True):
    import os
    if hasattr(os,'sched_getaffinity') and {4,5,6,7} <= os.sched_getaffinity(0):
        os.sched_setaffinity(0,{4,5,6,7})
    from .npu import NPUDetector, NPUPose
    from .vision import Pose
    from .wholebody import WholeBodyPose
    from .temporal_stereo import track
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    started = time.monotonic()
    rows = load_pose_rows(root, sid)
    calibration, cid = calibration_for_session(root, sid, rows)
    archive = ImageArchive(root, sid, set_number=replay_set())
    from .live_pose import LiveObservations
    live_observations = LiveObservations(root, sid)
    from .replay_observation_cache import samples as session_samples, shared_inputs
    shared = shared_inputs(root, sid)
    samples = session_samples(root, sid, archive.entries, interval)
    session = root/'data/sessions'/f'{sid}.json'
    policy = root/'data/avatars'/sid/'observation-policy.json'
    exercise = (json.loads(session.read_text()).get('counter',{}).get('rules',{}).get('exercise','squat')
        if session.exists() else json.loads(policy.read_text()).get('exercise','squat') if policy.exists() else 'squat')
    precise_samples = None
    if adaptive:
        from .replay_speed import adaptive_pairs
        precise_samples = {(e['epoch'],e['set'],e['sequence'],side)
            for pair in adaptive_pairs(samples,rows,exercise) for side,e in enumerate(pair) if e is not None}
    if not samples:
        raise ValueError('No workout footage is available to generate a replay on the board.')
    detector = NPUDetector(root)
    fast = NPUPose(root, 'pose_hrnet_w8a16.bin')
    precise = Pose(root/'models/rtmpose_l/end2end.onnx', refine=False, threads=2)
    whole = WholeBodyPose(root, threads=2)
    states = [None, None]
    kept = []
    report = dict(device='Rubik Pi', detector_backend=detector.backend, body_backend=fast.backend,
                  precise_backend='RTMPose-L FP32 CPU', detail_backend=whole.backend,
                  npu_body_calls=0, cpu_body_calls=0, wholebody_calls=0, tracked_detail_frames=0,
                  live_frame_matches=0,live_crop_matches=0,live_npu_reused=0,live_cpu_reused=0,live_reuse_enabled=reuse_live,
                  shared_input_policy=shared,shared_crop_frames=0,detector_calls=0,
                  archive_frames=[len(x) for x in archive.entries], calibration_id=cid, parallel_views=parallel,
                  observation_policy='adaptive_v2' if adaptive else 'reference',tracked_body_frames=0,
                  precise_keyframes=sum(key[-1]==0 for key in precise_samples) if precise_samples is not None else len(samples))
    floor_ids = {r.get('stereo', {}).get('floor_id') for r in rows if r.get('stereo', {}).get('floor_id')}
    report['floor_id'] = next(iter(floor_ids)) if len(floor_ids) == 1 else None
    def observe(side, e):
        if e is None:
            return None
        image, image_digest = archive.image(e,with_digest=True)
        live = live_observations.lookup(e,image_digest)
        if live is not None:
            report['live_frame_matches'] += 1
        if calibration and list(image.shape[1::-1]) != calibration['image_size']:
            raise ValueError('The frame size differs from the calibration settings.')
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5)
        old = states[side]
        compatible = old is not None and old['key'] == (e['epoch'], e['set']) and 0 < e['t']-old['t'] < .45
        box = old['box'] if compatible else None
        if shared and live is not None:
            box, detected = live['bbox'], e['t']
            report['shared_crop_frames'] += 1
        elif not compatible or e['t']-old['detected'] > .6 or old.get('shared_crop'):
            boxes = detector(image)
            report['detector_calls'] += 1
            if len(boxes) != 1:
                states[side] = None
                return None
            box = boxes[0][:4]
            detected = e['t']
        else:
            detected = old['detected']
        if live is not None:
            if not np.array_equal(live['bbox'],np.asarray(box,np.float32)):
                live = None
            else:
                report['live_crop_matches'] += 1
        if live is not None and reuse_live:
            p,s = live['fast_points'].copy(),live['fast_scores'].copy()
            report['live_npu_reused'] += 1
        else:
            p, s, _ = fast(image, box)
            report['npu_body_calls'] += 1
        if not compatible or e['t']-old['detail'] >= .55:
            detail, _ = whole.observation(image, box)
            wp, ws = np.array(detail['points'], np.float32), np.array(detail['scores'], np.float32)
            detailed = e['t']
            report['wholebody_calls'] += 1
        else:
            wp, ws = np.zeros((133, 2), np.float32), np.zeros(133, np.float32)
            ids = np.r_[np.arange(23), np.arange(91, 133)]
            q, good = track(old['gray'], gray, old['points'][ids]*.5)
            wp[ids], ws[ids] = q*2, old['scores'][ids]*good*.98
            detailed = old['detail']
            report['tracked_detail_frames'] += 1
        anchor = ws[5:17] > .55
        agreement = np.linalg.norm(wp[5:17]-p[5:17], axis=1)
        if anchor.sum() < 8 or np.percentile(agreement[anchor], 80) > 5 or np.mean(s[5:17]) < .6:
            keyframe = precise_samples is None or (e['epoch'],e['set'],e['sequence'],side) in precise_samples
            track_ok = compatible and anchor.sum()>=10 and np.percentile(agreement[anchor],80)<25
            if not keyframe and track_ok:
                p,s=wp[:17].copy(),ws[:17].copy()
                report['tracked_body_frames']+=1
            else:
                if live is not None and reuse_live:
                    p,s = live['points'].copy(),live['scores'].copy()
                    report['live_cpu_reused'] += 1
                else:
                    p, s, _ = precise(image, box)
                    report['cpu_body_calls'] += 1
        wp[:17], ws[:17] = p, np.clip(s, 0, 1)
        states[side] = dict(key=(e['epoch'], e['set']), t=e['t'], detail=detailed,
            detected=detected, box=box, points=wp, scores=ws, gray=gray,
            shared_crop=shared and live is not None)
        return wp, ws
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=2) if parallel else None
    try:
        if stream: stream.release()
        iterator = stream.pairs() if stream else ((pair, precise_samples) for pair in samples)
        for i, (pair, precise_samples) in enumerate(iterator):
            try:
                live_observations.refresh()
                if pool:
                    pending = [pool.submit(observe, side, e) for side, e in enumerate(pair)]
                    found = [future.result() for future in pending]
                else:
                    found = [observe(side, e) for side, e in enumerate(pair)]
            finally:
                if stream: stream.completed()
            if found[0] is None or np.count_nonzero(found[0][1][5:17] > .55) < 6:
                continue
            points = np.zeros((2, 133, 2), np.float32)
            scores = np.zeros((2, 133), np.float32)
            for side in (0, 1):
                if found[side] is not None:
                    points[side], scores[side] = found[side]
            e, right = pair
            delta = (right['pts_ns']-e['pts_ns'])/1e6 if right is not None else 1e6
            xyz, valid, uv = triangulate(points[:, :17], scores[:, :17], calibration, delta)
            if calibration:
                upoints = np.stack([cv2.undistortPoints(points[s].reshape(-1, 1, 2),
                    np.array(calibration[f'K{s}']), np.array(calibration[f'D{s}']),
                    P=np.array(calibration[f'K{s}'])).reshape(-1, 2) for s in (0, 1)])
            else:
                upoints = points.copy()
            kept.append(dict(t=e['t'], set=e['set'], epoch=e['epoch'], size=e['size'],
                sequence=e['sequence'], right_sequence=right['sequence'] if right else -1,
                delta_ms=delta, points=points, scores=scores, undistorted=upoints, xyz=xyz, stereo=valid))
            if i % 10 == 0:
                atomic_json(output/'status.json', dict(state='processing', progress=5+min(35,int(35*i/len(samples))),
                    message=f'Checking body and hand joints in both views: {i+1}/{len(samples)}',
                    elapsed_seconds=round(time.monotonic()-started)))
        if len(kept) < 3:
            raise ValueError('Too few consecutive full-body observations.')
        np.savez_compressed(output/'observations.npz', **{k: np.array([r[k] for r in kept]) for k in kept[0]})
        report.update(seconds=time.monotonic()-started, source_frames=len(kept),
                      direct_stereo_frames=sum(bool(r['stereo'].any()) for r in kept),
                      direct_joint_constraints=sum(int(r['stereo'].sum()) for r in kept))
        atomic_json(output/'observations.json', report)
        atomic_json(output/'calibration.json', dict(data=calibration, identifier=cid))
        print(json.dumps(report), flush=True)
    finally:
        if pool: pool.shutdown(wait=True)
        detector.close()
        fast.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--session', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--interval', type=float, default=.20)
    parser.add_argument('--serial', action='store_true')
    parser.add_argument('--adaptive', action='store_true')
    args = parser.parse_args()
    collect(args.root, identifier(args.session), args.output, max(.1, args.interval), not args.serial, args.adaptive)
