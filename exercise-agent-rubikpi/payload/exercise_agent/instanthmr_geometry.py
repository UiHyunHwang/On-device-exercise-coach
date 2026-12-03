"""Appearance and session-scoped ground inputs for InstantHMR."""
import json
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from .avatar import replay_folder
import cv2
import numpy as np
from .avatar import identifier
from .ground import load_floor


def observation_cache_matches(cache, metadata, cid, interval, policy, fingerprint):
    try:
        previous = json.loads(metadata.read_text())
        if not (previous.get('calibration_id') == cid and previous.get('sampling_interval') == interval
                and previous.get('observation_policy') == policy and previous.get('complete') is True
                and previous.get('input_identity') == fingerprint):
            return False
        with np.load(cache, allow_pickle=False) as data:
            count = len(data['t'])
            return count >= 3 and all(len(data[key]) == count for key in
                ('points', 'scores', 'xyz', 'stereo', 'set', 'epoch', 'undistorted'))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def ensure_stereo_observations(root, sid, calibration, cid, archive, force=False, fast=False):
    """Reuse matching observations or extract a sparse pair sequence on the board."""
    from .avatar import atomic_json
    from .replay_observation_cache import identity, planned, samples as session_samples
    root = Path(root)
    def reuse_counts(details):
        return {key:int(details.get(key,0)) for key in
                ('live_frame_matches','live_crop_matches','live_npu_reused','live_cpu_reused')}
    folder = replay_folder(root, sid)
    cache, metadata = folder/'board-observations.npz', folder/'board-observations.json'
    if not calibration or not cid or not calibration.get('quality_passed'):
        return dict(available=False, reason='no_valid_calibration', seconds=0.)
    if not archive.entries[1]:
        return dict(available=False, reason='no_right_recording', seconds=0.)
    left = archive.entries[0]
    duration = max(e['t'] for e in left)-min(e['t'] for e in left)
    interval = .2 if planned(root, sid) else max(.2, duration/180)
    policy = 'adaptive_v2' if fast else 'reference'
    fingerprint = identity(root, sid, cid, interval, policy)
    if not force and cache.exists() and metadata.exists():
        if observation_cache_matches(cache, metadata, cid, interval, policy, fingerprint):
            return dict(available=True, reused=True, seconds=0., interval=interval,
                        live_observations=reuse_counts(json.loads(metadata.read_text())))
    pairs = session_samples(root, sid, archive.entries, interval)
    synchronized = sum(r is not None and abs(l['pts_ns']-r['pts_ns']) <= 10_000_000 for l, r in pairs)
    if synchronized < 18:
        return dict(available=False, reason='insufficient_synchronized_pairs', seconds=0.)
    output = folder/'stereo-observation-worker'
    output.mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        with (folder/'stereo-observation-worker.log').open('w') as log:
            subprocess.run([str(root/'.venv/bin/python'), '-m', 'exercise_agent.smplx_observations',
                '--root', str(root), '--session', sid, '--output', str(output), '--interval', str(interval)]
                +(['--adaptive'] if fast else []),
                cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
        details = json.loads((output/'observations.json').read_text())
        if details.get('calibration_id') != cid:
            raise ValueError('Observation calibration changed')
        details['sampling_interval'] = interval
        details['observation_policy'] = policy
        details.update(complete=True, input_identity=fingerprint)
        (output/'observations.npz').replace(cache)
        atomic_json(metadata, details)
        return dict(available=True, reused=False, seconds=time.monotonic()-started, interval=interval,
                    live_observations=reuse_counts(details))
    except (subprocess.SubprocessError, OSError, ValueError) as error:
        return dict(available=False, reason='observation_worker_failed', error=str(error), seconds=time.monotonic()-started)


def ground_context(root, sid, rows, calibration, cid):
    root = Path(root)
    floor = None
    source_ids = {r.get('stereo', {}).get('floor_id') for r in rows if r.get('stereo', {}).get('floor_id')}
    if len(source_ids) == 1:
        path = root/'data/poses/floors'/f'{identifier(next(iter(source_ids)))}.json'
        floor = load_floor(path, cid)
        if floor:
            floor = {**floor, 'mode': 'measured'}
        elif calibration and calibration.get('validation_scope', {}).get('session') == sid and path.exists():
            old = json.loads(path.read_text())
            old = load_floor(path, old.get('calibration_id'))
            poses = calibration.get('recovery', {}).get('current_camera_poses', [])
            if old and poses and calibration.get('scene_validation', {}).get('passed'):
                r, t = np.array(poses[0]['R']), np.array(poses[0]['T'])
                n = r@np.array(old['normal'])
                floor = dict(normal=n.tolist(), offset_m=float(old['offset_m']-n@t), id=old['id'],
                    calibration_id=cid, mode='historical_prior_refined', source_calibration_id=old['calibration_id'])
    observations = {}
    folder = replay_folder(root, sid)
    meta = folder/'board-observations.json'
    cache = folder/'board-observations.npz'
    if calibration and meta.exists() and cache.exists() and json.loads(meta.read_text()).get('calibration_id') == cid:
        from .smplx_observations import triangulate
        with np.load(cache) as data:
            observations = dict(obs_times=data['t'].copy(), obs_points=data['undistorted'][:, 0, 17:23].copy(),
                obs_scores=data['scores'][:, 0, 17:23].copy(), obs_sets=data['set'].copy())
            observations.update(obs_ankles=data['undistorted'][:, 0, 15:17].copy(),
                obs_ankle_scores=data['scores'][:, 0, 15:17].copy())
            observations.update(obs_stereo_points=data['undistorted'][:, :, 17:23].copy(),
                obs_stereo_scores=data['scores'][:, :, 17:23].copy(), obs_delta_ms=data['delta_ms'].copy())
            observations.update(obs_lower_points=data['undistorted'][:, :, 11:17].copy(),
                obs_lower_scores=data['scores'][:, :, 11:17].copy())
            xyz, valid = [], []
            for points, scores, dt in zip(data['points'], data['scores'], data['delta_ms']):
                p, mask, _ = triangulate(points[:, :23], scores[:, :23], calibration, dt)
                xyz.append(p[17:23]); valid.append(mask[17:23])
            observations.update(foot_xyz=np.array(xyz), foot_valid=np.array(valid))
    if not observations:
        selected = [r for r in rows if r.get('wholebody')]
        if selected:
            points = np.array([r['wholebody']['points'][17:23] for r in selected], np.float32)
            if calibration:
                points = cv2.undistortPoints(points.reshape(-1, 1, 2), np.array(calibration['K0']),
                    np.array(calibration['D0']), P=np.array(calibration['K0'])).reshape(-1, 6, 2)
            observations = dict(obs_times=np.array([r['t'] for r in selected]), obs_points=points,
                obs_scores=np.array([r['wholebody']['scores'][17:23] for r in selected]),
                obs_sets=np.array([r['set'] for r in selected]))
    return floor, observations


def prepare_contact_input(root, sid, params, trans, shape, scale, times, segments, sets, rows, calibration, cid, neutral_bottom=None, work_folder=None, fast=False):
    root = Path(root)
    folder = replay_folder(root, sid)
    floor, observations = ground_context(root, sid, rows, calibration, cid)
    folder=Path(work_folder) if work_folder is not None else folder
    source, target = folder/'contact-input.npz', folder/'contact-output.npz'
    context = dict(floor=floor, calibration_id=cid, image_size=calibration['image_size'] if calibration else None,fast_fit=fast)
    if calibration:
        context.update({key: calibration[key] for key in ('K0', 'K1', 'R', 'T') if key in calibration})
    if neutral_bottom is None:
        from .instanthmr_runtime import session
        body = session(root/'models/instanthmr/mhr-body.onnx')
        neutral = params[:1].copy(); neutral[:, :130] = 0
        _, vertices = body.run(['joints_3d', 'vertices'], {'mhr_params': neutral, 'shape_params': shape})
        neutral_bottom = float(vertices[0, :, 1].max())
    np.savez(source, params=params, trans=trans, shape=shape, scale=np.array(scale), times=times,
        segments=np.array(segments), sets=np.array(sets), neutral_bottom_y=np.array(neutral_bottom),
        context_json=np.array(json.dumps(context)), **observations)
    return folder, source, target


def contact_result(target, params, trans, seconds):
    with np.load(target) as data:
        corrected, translated = data['params'].copy(), data['trans'].copy()
        details = json.loads(str(data['metadata_json']))
        details['weights'] = data['weights'].copy()
    details['processing_seconds'] = seconds
    if (corrected.shape != params.shape or translated.shape != trans.shape or
            details['weights'].shape != (len(params), 2) or not np.isfinite(details['weights']).all() or
            not np.isfinite(corrected).all() or not np.isfinite(translated).all()):
        raise ValueError('Foot contact correction produced an invalid result.')
    return corrected, translated, details


def refine_contact(root, sid, params, trans, shape, scale, times, segments, sets, rows, calibration, cid, enabled=True, neutral_bottom=None, work_folder=None, fast=False):
    root = Path(root)
    if not enabled:
        return params, trans, None
    folder, source, target = prepare_contact_input(root, sid, params, trans, shape, scale, times,
        segments, sets, rows, calibration, cid, neutral_bottom, work_folder,fast)
    started = time.monotonic()
    with (folder/'contact-worker.log').open('w') as log:
        subprocess.run([str(root/'.avatar-venv/bin/python'), '-m', 'exercise_agent.instanthmr_contact',
            '--root', str(root), '--input', str(source), '--output', str(target)], cwd=root,
            stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    return contact_result(target, params, trans, time.monotonic()-started)


def appearance_weights(neutral_vertices, neutral_joints, mass):
    hip = neutral_joints[[9, 10]].mean(0)
    shoulder = neutral_joints[[5, 6]].mean(0)
    up = shoulder-hip
    height = (neutral_vertices-hip)@up/max(float(up@up), 1e-6)
    ramp = lambda x: np.clip(x, 0, 1)**2*(3-2*np.clip(x, 0, 1))
    return (mass*ramp((height+.4)/.3)*ramp((1-height)/.35)
        *np.exp(-.5*((height-.2)/.5)**2)).astype(np.float32)


def stereo_source(root, sid, calibration, cid):
    root = Path(root)
    folder = replay_folder(root, sid)
    cache, metadata = folder/'board-observations.npz', folder/'board-observations.json'
    if not calibration or not cid or not cache.exists() or not metadata.exists():
        return None, dict(used=False, reason='no_calibrated_stereo_observations')
    saved = json.loads(metadata.read_text())
    if saved.get('calibration_id') != cid:
        return None, dict(used=False, reason='calibration_mismatch')
    scope = calibration.get('validation_scope')
    if not calibration.get('quality_passed') or (scope and (scope.get('session') != sid or
            not calibration.get('scene_validation', {}).get('passed'))):
        return None, dict(used=False, reason='calibration_not_validated')
    return cache, None


def stereo_result(target, params, trans, seconds, cid):
    with np.load(target) as data:
        corrected, translated = data['mhr_params'].copy(), data['cam_trans'].copy()
        details = json.loads(str(data['metadata_json']))
    if corrected.shape != params.shape or translated.shape != trans.shape or not np.isfinite(corrected).all() or not np.isfinite(translated).all():
        raise ValueError('Invalid stereo correction')
    details.update(processing_seconds=seconds, calibration_id=cid)
    return (corrected, translated, details) if details.get('used') else (params, trans, details)


def refine_stereo(root, sid, params, trans, shape, scale, times, segments, calibration, cid, contact, work_folder=None, fast=False):
    root = Path(root)
    cache, unavailable = stereo_source(root, sid, calibration, cid)
    if unavailable:
        return params, trans, unavailable
    folder=Path(work_folder) if work_folder is not None else replay_folder(root, sid)
    source, target = folder/'stereo-body-input.npz', folder/'stereo-body-output.npz'
    calfile = folder/'stereo-body-calibration.json'
    calfile.write_text(json.dumps(calibration))
    weights = contact['weights'] if contact else np.zeros((len(times), 2), np.float32)
    np.savez(source, mhr_params=params, cam_trans=trans, shape_params=shape, body_scale=np.array(scale),
        times=times, segments=np.array(segments), contact_weights=weights,fast_fit=np.array(fast))
    started = time.monotonic()
    try:
        with (folder/'stereo-body-worker.log').open('w') as log:
            subprocess.run([str(root/'.avatar-venv/bin/python'), '-m', 'exercise_agent.instanthmr_stereo',
                '--root', str(root), '--input', str(source), '--observations', str(cache),
                '--calibration', str(calfile), '--output', str(target)], cwd=root,
                stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
        return stereo_result(target, params, trans, time.monotonic()-started, cid)
    except (subprocess.SubprocessError, OSError, ValueError, KeyError) as error:
        return params, trans, dict(used=False, reason='worker_failed', error=str(error),
                                  processing_seconds=time.monotonic()-started)


def refine_motion(root, sid, params, trans, shape, scale, times, segments, sets, rows, calibration, cid,
                  enabled=True, neutral_bottom=None, work_folder=None, fast=False):
    root = Path(root)
    if not enabled:
        p, t, stereo = refine_stereo(root, sid, params, trans, shape, scale, times, segments,
                                     calibration, cid, None, work_folder,fast)
        return p, t, None, stereo
    cache, unavailable = stereo_source(root, sid, calibration, cid)
    if unavailable:
        p, t, contact = refine_contact(root, sid, params, trans, shape, scale, times, segments, sets,
            rows, calibration, cid, True, neutral_bottom, work_folder,fast)
        return p, t, contact, unavailable
    folder, source, _ = prepare_contact_input(root, sid, params, trans, shape, scale, times, segments,
        sets, rows, calibration, cid, neutral_bottom, work_folder,fast)
    calfile = folder/'stereo-body-calibration.json'
    calfile.write_text(json.dumps(calibration))
    # Fresh outputs keep a failed worker from reusing a previous correction.
    with tempfile.TemporaryDirectory(prefix='motion-fit-', dir=folder) as temporary:
        temporary = Path(temporary)
        contact_path, stereo_path = temporary/'contact-output.npz', temporary/'stereo-body-output.npz'
        started = time.monotonic()
        failure = None
        try:
            with (folder/'motion-fit-worker.log').open('w') as log:
                subprocess.run([str(root/'.avatar-venv/bin/python'), '-m', 'exercise_agent.instanthmr_fit',
                    '--root', str(root), '--input', str(source), '--output', str(contact_path),
                    '--observations', str(cache), '--calibration', str(calfile), '--stereo-output', str(stereo_path)],
                    cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=270)
        except (subprocess.SubprocessError, OSError) as error:
            failure = error
        p, t, contact = contact_result(contact_path, params, trans, 0.)
        try:
            if failure is not None:
                raise failure
            corrected, translated, stereo = stereo_result(stereo_path, p, t, 0., cid)
        except (subprocess.SubprocessError, OSError, ValueError, KeyError) as error:
            corrected, translated = p, t
            stereo = dict(used=False, reason='worker_failed', error=str(error), calibration_id=cid)
        elapsed = time.monotonic()-started
        timing_path = temporary/'fit-timing.json'
        timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
        stereo_seconds = timing.get('stereo_seconds', max(0., elapsed-contact['metrics']['total_seconds']))
        stereo_seconds = min(elapsed, max(0., float(stereo_seconds)))
        contact.update(processing_seconds=elapsed-stereo_seconds, shared_worker=True)
        stereo.update(processing_seconds=stereo_seconds, shared_worker=True)
        contact_path.replace(folder/'contact-output.npz')
        for name in ('stereo-body-input.npz', 'stereo-body-output.npz', 'fit-timing.json'):
            if (temporary/name).exists():
                (temporary/name).replace(folder/name)
        return corrected, translated, contact, stereo


def refine_ground_motion(root, sid, params, trans, shape, scale, times, segments, sets, rows,
                         calibration, cid, contact, neutral_bottom, output, reuse=True, fast=False):
    """Apply validated floor contact after stereo pose refinement."""
    from .stereo_ground import resolve_floor
    root, output = Path(root), Path(output)
    if not contact:
        return params, trans, contact, dict(used=False, reason='contact_not_enabled', seconds=0., fit_seconds=0.)
    floor, report = resolve_floor(root, sid, calibration, cid, contact['floor'], output, reuse)
    report['fit_seconds'] = 0.
    if floor is None:
        return params, trans, contact, report
    _, observations = ground_context(root, sid, rows, calibration, cid)
    if 'obs_times' not in observations:
        return params, trans, contact, {**report, 'used':False, 'reason':'no_foot_observations'}
    count = len(observations['obs_times'])
    selected = np.arange(count) % 3 != 2
    observations = {key:value[selected] if isinstance(value,np.ndarray) and len(value)==count else value
                    for key,value in observations.items()}
    context = dict(floor=floor, calibration_id=cid, final_ground_contact=True,fast_fit=fast,
                   **{key:calibration[key] for key in ('K0','K1','R','T','image_size')})
    folder = output/'final-ground'
    folder.mkdir(exist_ok=True)
    source = folder/'input.npz'
    np.savez(source, params=params, trans=trans, shape=shape, scale=np.array(scale), times=times,
        segments=np.array(segments), sets=np.array(sets), neutral_bottom_y=np.array(neutral_bottom),
        context_json=np.array(json.dumps(context)), **observations)
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix='fit-',dir=folder) as temporary:
            target = Path(temporary)/'output.npz'
            with (folder/'worker.log').open('w') as log:
                subprocess.run([str(root/'.avatar-venv/bin/python'),'-m','exercise_agent.instanthmr_contact',
                    '--root',str(root),'--input',str(source),'--output',str(target)],cwd=root,
                    stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
            corrected, translated, final = contact_result(target,params,trans,time.monotonic()-started)
            if (not np.array_equal(translated,trans) or not np.array_equal(corrected[:,:50],params[:,:50])
                    or not np.array_equal(corrected[:,68:],params[:,68:])):
                raise ValueError('Ground contact changed the root or upper body')
            if final['floor']['mode'] != 'stereo_background_plane' or not final['floor'].get('quality_passed'):
                raise ValueError('Ground contact rejected the validated plane')
            target.replace(folder/'output.npz')
        final['final_ground_contact'] = True
        report.update(used=True, fit_seconds=time.monotonic()-started)
        return corrected, translated, final, report
    except (subprocess.SubprocessError,OSError,ValueError,KeyError) as error:
        report.update(used=False,reason='ground_contact_failed',error=str(error),fit_seconds=time.monotonic()-started)
        return params, trans, contact, report


def slim_torso(vertices, joints, weights, amount):
    amount = float(np.clip(amount, 0, .15))
    if not amount:
        return vertices
    hip = joints[[9, 10]].mean(0)
    up = joints[[5, 6]].mean(0)-hip
    up /= max(float(np.linalg.norm(up)), 1e-6)
    across = joints[5]-joints[6]
    across -= up*(across@up)
    across /= max(float(np.linalg.norm(across)), 1e-6)
    front = np.cross(across, up)
    local = vertices-hip
    change = np.outer(local@across, across)+1.2*np.outer(local@front, front)
    return vertices-change*(weights*amount)[:, None]
