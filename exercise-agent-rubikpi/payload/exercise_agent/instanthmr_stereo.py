"""Conservative stereo refinement of an existing articulated motion."""
import json
import time
from pathlib import Path
import numpy as np

COCO = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14])
FEET = [15, 16, 17, 18, 19, 20]
FINGERS = [42, 46, 50, 54, 58, 21, 25, 29, 33, 37]
FINGER_OBS = [95, 99, 103, 107, 111, 116, 120, 124, 128, 132]


def interpolate(times, values, target):
    flat = values.reshape(len(times), -1)
    return np.stack([np.interp(target, times, v) for v in flat.T], 1).reshape(len(target), *values.shape[1:])


def spline_basis(times, segments, spacing=1.2):
    """Use independent cubic splines with zero correction at each clip boundary."""
    blocks = []
    for segment in np.unique(segments):
        ids = np.flatnonzero(segments == segment)
        t = times[ids]
        if len(t) < 3 or t[-1]-t[0] < .8:
            continue
        count = max(2, int(np.ceil((t[-1]-t[0])/spacing)))
        x = (t-t[0])/(t[-1]-t[0])*count
        i = np.floor(x).astype(int)
        u = x-i
        weights = np.stack(((1-u)**3, 3*u**3-6*u*u+4,
                            -3*u**3+3*u*u+3*u+1, u**3), 1)/6
        block = np.zeros((len(times), count+4), np.float32)
        for j in range(4):
            block[ids, i+j] += weights[:, j]
        phase = np.clip(np.minimum(t-t[0], t[-1]-t)/.8, 0, 1)
        block[ids] *= (phase**3*(10-15*phase+6*phase**2))[:, None]
        blocks.append(block)
    return np.concatenate(blocks, 1) if blocks else np.zeros((len(times), 0), np.float32)


def depth_weights(obs, calibration):
    valid = obs['stereo'].copy() & np.isfinite(obs['xyz']).all(-1)
    valid[:, :5] = False
    valid &= abs(obs['delta_ms'][:, None]) <= 10
    confidence = np.minimum(obs['scores'][:, 0, :17], obs['scores'][:, 1, :17])
    valid &= confidence > .7
    z = np.maximum(np.nan_to_num(obs['xyz'][..., 2], nan=.5, posinf=6., neginf=.5), .5)
    focal = float(calibration['K0'][0][0])
    baseline = float(np.linalg.norm(calibration['T']))
    sigma = np.maximum(.08, 1.5*z*z/max(focal*baseline, 1e-6))
    # A small baseline makes absolute depth less certain at longer range.
    return np.where(valid, confidence, 0.), sigma


def fit(body, baseline, obs, calibration, train_ids, depth_strength=.35, iterations=65):
    import torch
    tensor = lambda value: torch.tensor(value, dtype=torch.float32)
    times = baseline['times']
    basis = spline_basis(times, baseline['segments'])
    if not basis.shape[1]:
        raise ValueError('No continuous segment for stereo refinement')
    sample_t = obs['t'][train_ids]
    matrix = tensor(interpolate(times, basis, sample_t))
    full_matrix = tensor(basis)
    base = tensor(interpolate(times, baseline['mhr_params'], sample_t))
    trans = tensor(interpolate(times, baseline['cam_trans'], sample_t))
    identity = tensor(baseline['shape_params'])
    scale = float(baseline['body_scale'])
    weights = tensor(interpolate(times, baseline['contact_weights'], sample_t))
    k0, k1, r = [tensor(calibration[key]) for key in ('K0', 'K1', 'R')]
    tr = tensor(calibration['T']).reshape(3)
    ids = list(COCO)+FEET+FINGERS
    observed_ids = list(range(23))+FINGER_OBS
    points = obs['undistorted'][train_ids][:, :, observed_ids]
    target = tensor(np.nan_to_num(points))
    scores = obs['scores'][train_ids][:, :, observed_ids]
    mask = np.where((scores > .7) & np.isfinite(points).all(-1), scores, 0.)
    mask[:, :, :5] = 0
    mask[:, 1] *= (abs(obs['delta_ms'][train_ids]) <= 10)[:, None]
    mask[:, 1, :17] *= obs['stereo'][train_ids]
    mask = tensor(mask)
    depth_mask, depth_sigma = depth_weights(obs, calibration)
    depth_mask = tensor(depth_mask[train_ids])
    depth_sigma = tensor(depth_sigma[train_ids])
    target3d = tensor(np.nan_to_num(obs['xyz'][train_ids]))
    limits = tensor([.18]*65+[.04, .04, .06])
    limits[:3] = .06
    limits[47:65] = .12
    control = torch.zeros((basis.shape[1], 68), requires_grad=True)
    optimizer = torch.optim.Adam([control], lr=.025)
    with torch.no_grad():
        initial, _ = body(base, identity)
        initial = initial*scale+trans[:, None]
    def robust(error, weight):
        loss = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error), reduction='none')
        return (loss*weight[..., None]).sum()/weight.sum().clamp_min(1)/error.shape[-1]
    started = time.monotonic()
    from .replay_speed import FitBudget
    budget = FitBudget(25,45) if baseline.get('fast_fit',False) else None
    best_control,early_stopped=None,False
    for step in range(budget.maximum if budget else iterations):
        optimizer.zero_grad()
        correction = matrix@(torch.tanh(control)*limits)
        params = torch.cat((base[:, :3], base[:, 3:68]+correction[:, :65], base[:, 68:]), 1)
        joints, _ = body(params, identity)
        xyz = joints*scale+(trans+correction[:, 65:])[:, None]
        q0 = xyz[:, ids]@k0.T
        q1 = (xyz[:, ids]@r.T+tr)@k1.T
        uv = torch.stack((q0[..., :2]/q0[..., 2:].clamp_min(.2), q1[..., :2]/q1[..., 2:].clamp_min(.2)), 1)
        loss = robust((uv[:, :, :17]-target[:, :, :17])/6, mask[:, :, :17])
        loss = loss+1.5*robust((uv[:, :, 17:]-target[:, :, 17:])/6, mask[:, :, 17:])
        residual = xyz[:, COCO]-target3d
        sigma = torch.stack((depth_sigma*.5, depth_sigma*.5, depth_sigma), -1)
        loss = loss+depth_strength*robust(residual/sigma, depth_mask)
        planted = weights.repeat_interleave(3, dim=1)
        loss = loss+4*robust((xyz[:, FEET]-initial[:, FEET])/.006, planted)
        loss = loss+.08*(correction[:, :65]/.12).square().mean()
        loss = loss+.04*(correction[:, 65:]/.04).square().mean()
        # Smooth the correction, preserving the original rapid movement.
        full = full_matrix@(torch.tanh(control)*limits)
        links = tensor((np.diff(baseline['segments'], n=1)[:-1] == 0) &
                       (np.diff(baseline['segments'], n=1)[1:] == 0))
        acceleration = (full[2:]-2*full[1:-1]+full[:-2])/(np.median(np.diff(times))**2)
        loss = loss+.16*(acceleration/.2).square().mean(1).mul(links).mean()
        if budget:
            improved,early_stopped=budget.update(float(loss.detach()))
            if improved:best_control=control.detach().clone()
            if early_stopped:break
        loss.backward()
        optimizer.step()
    if best_control is not None:
        with torch.no_grad():control.copy_(best_control)
    correction = basis@(torch.tanh(control).detach().numpy()*limits.numpy())
    params = baseline['mhr_params'].copy()
    params[:, 3:68] += correction[:, :65]
    translation = baseline['cam_trans']+correction[:, 65:]
    joints = []
    with torch.inference_mode():
        for start in range(0, len(times), 48):
            j = body(tensor(params[start:start+48]), identity)[0].numpy()
            joints.append(j*scale+translation[start:start+48, None])
    return dict(mhr_params=params, cam_trans=translation, camera_joints=np.concatenate(joints),
                correction=correction), dict(fit_seconds=time.monotonic()-started,
                depth_strength=depth_strength, depth_observations=int((depth_mask.numpy()>0).sum()),
                iterations=step+1,early_stopped=early_stopped,adaptive_fitting=bool(budget),
                max_angle_change_deg=float(abs(correction[:, :65]).max()*180/np.pi))


def metrics(joints, baseline, obs, cal, ids):
    k0, k1, r, tr = [np.array(cal[key]) for key in ('K0', 'K1', 'R', 'T')]
    sample = interpolate(baseline['times'], joints, obs['t'][ids])
    scores = obs['scores'][ids]
    valid, _ = depth_weights(obs, cal)
    result = {}
    for camera, xyz, k in ((0, sample, k0), (1, sample@r.T+tr.reshape(3), k1)):
        q = xyz@k.T
        uv = q[..., :2]/q[..., 2:]
        for name, model_ids, observed_ids in (
            ('body', list(COCO[5:]), list(range(5, 17))),
            ('feet', FEET, list(range(17, 23))), ('fingers', FINGERS, FINGER_OBS)):
            mask = scores[:, camera, observed_ids] > .7
            mask &= (abs(obs['delta_ms'][ids]) <= 10)[:, None]
            if name == 'body' and camera == 1:
                mask &= obs['stereo'][ids, 5:]
            error = np.linalg.norm(uv[:, model_ids]-obs['undistorted'][ids, camera][:, observed_ids], axis=-1)
            result[f'{name}_{camera}_px'] = float(error[mask].mean()) if mask.any() else None
    mask = valid[ids] > 0
    result['depth_abs_m'] = float(abs(sample[:, COCO, 2]-obs['xyz'][ids, :, 2])[mask].mean())
    accelerations = []
    for segment in np.unique(baseline['segments']):
        frames = np.flatnonzero(baseline['segments'] == segment)
        t = baseline['times'][frames]
        if len(t) < 3:
            continue
        grid = np.arange(t[0], t[-1], 1/14)
        if len(grid) < 3:
            continue
        j = interpolate(t, joints[frames], grid)
        local = j-j[:, [9, 10]].mean(1, keepdims=True)
        accelerations.extend(np.linalg.norm(np.diff(local[:, COCO[5:]], n=2, axis=0), axis=-1)*14**2)
    acc = np.asarray(accelerations)
    result['acceleration_mean'] = float(acc.mean()) if acc.size else 0.
    result['acceleration_p95'] = float(np.quantile(acc, .95)) if acc.size else 0.
    planted = baseline['contact_weights'].repeat(3, axis=1) > .95
    movement = np.linalg.norm(joints[:, FEET]-baseline['camera_joints'][:, FEET], axis=-1)
    result['contact_change_mm'] = float(movement[planted].mean()*1000) if planted.any() else 0.
    result['contact_change_p95_mm'] = float(np.quantile(movement[planted], .95)*1000) if planted.any() else 0.
    return result


def acceptable(before, after):
    if any(value is None or not np.isfinite(value) for value in after.values()):
        return False
    body = lambda m: (m['body_0_px']+m['body_1_px'])/2
    return bool(body(after) < body(before)*.97
        and all(after[f'body_{s}_px'] <= before[f'body_{s}_px']+.1 for s in (0, 1))
        and all(after[f'feet_{s}_px'] <= before[f'feet_{s}_px']+.15 for s in (0, 1))
        and all(after[f'fingers_{s}_px'] <= before[f'fingers_{s}_px']+.5 for s in (0, 1))
        and after['depth_abs_m'] <= before['depth_abs_m']+.005
        and after['acceleration_mean'] <= before['acceleration_mean']*1.03+.005
        and after['acceleration_p95'] <= before['acceleration_p95']*1.05+.01
        and after['contact_change_mm'] < 2 and after['contact_change_p95_mm'] < 5)


def refine(root, baseline, obs, calibration):
    import torch
    from .instanthmr_contact import load_body
    depth, _ = depth_weights(obs, calibration)
    supported = (depth > 0).sum(1) >= 3
    indices = np.flatnonzero(supported)
    unchanged = {k: baseline[k] for k in ('mhr_params', 'cam_trans')}
    if len(indices) < 18:
        return unchanged, dict(used=False, reason='insufficient_synchronized_depth')
    # Restrict corrections to observed intervals, without bridging capture gaps.
    segments = np.full(len(baseline['times']), -1, int)
    label = 0
    cuts = np.r_[0, np.flatnonzero((np.diff(obs['t'][indices]) > .9) |
        (np.diff(obs['set'][indices]) != 0) | (np.diff(obs['epoch'][indices]) != 0))+1, len(indices)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        group = indices[a:b]
        for original in np.unique(baseline['segments']):
            mask = ((baseline['segments'] == original) & (baseline['times'] >= obs['t'][group[0]]) &
                    (baseline['times'] <= obs['t'][group[-1]]))
            if mask.sum() >= 20:
                segments[mask] = label
                label += 1
    # Unsupported frames get individual labels and therefore zero spline weight.
    missing = segments < 0
    segments[missing] = np.arange(missing.sum())+label
    baseline = {**baseline, 'segments': segments}
    identity = torch.tensor(baseline['shape_params'], dtype=torch.float32)
    body = load_body(Path(root), identity)
    with torch.inference_mode():
        joints = []
        for start in range(0, len(baseline['times']), 48):
            j = body(torch.tensor(baseline['mhr_params'][start:start+48]), identity)[0].numpy()
            joints.append(j*float(baseline['body_scale'])+baseline['cam_trans'][start:start+48, None])
        baseline['camera_joints'] = np.concatenate(joints)
    split = {name: indices[np.arange(len(indices)) % 3 == part] for part, name in enumerate(('fit', 'validation', 'test'))}
    if len(split['fit']) < 6 or label == 0:
        return unchanged, dict(used=False, reason='insufficient_continuous_observations')
    candidate, details = fit(body, baseline, obs, calibration, split['fit'])
    before = {name: metrics(baseline['camera_joints'], baseline, obs, calibration, ids) for name, ids in split.items()}
    after = {name: metrics(candidate['camera_joints'], baseline, obs, calibration, ids) for name, ids in split.items()}
    passed = acceptable(before['validation'], after['validation'])
    local_reports = []
    if not passed:
        selected = np.zeros(len(baseline['times']), bool)
        for segment in range(label):
            frames = np.flatnonzero(segments == segment)
            if len(frames) < 20:
                continue
            t = baseline['times'][frames]
            local_ids = {name: ids[(obs['t'][ids] >= t[0]) & (obs['t'][ids] <= t[-1])]
                         for name, ids in split.items()}
            if min(len(ids) for ids in local_ids.values()) < 4:
                continue
            local = {k: (v[frames] if isinstance(v, np.ndarray) and len(v.shape) and
                         len(v) == len(segments) else v) for k, v in baseline.items()}
            old = metrics(baseline['camera_joints'][frames], local, obs, calibration, local_ids['validation'])
            new = metrics(candidate['camera_joints'][frames], local, obs, calibration, local_ids['validation'])
            accepted = acceptable(old, new)
            local_reports.append(dict(segment=int(segment), start=float(t[0]), end=float(t[-1]),
                accepted=accepted, before=old, after=new, validation_frames=len(local_ids['validation'])))
            if accepted:
                selected[frames] = True
        if selected.any():
            candidate['mhr_params'][~selected] = baseline['mhr_params'][~selected]
            candidate['cam_trans'][~selected] = baseline['cam_trans'][~selected]
            candidate['camera_joints'][~selected] = baseline['camera_joints'][~selected]
            candidate['correction'][~selected] = 0
            after = {name: metrics(candidate['camera_joints'], baseline, obs, calibration, ids)
                     for name, ids in split.items()}
            # Local gains must also pass the unchanged whole-sequence validation.
            passed = acceptable(before['validation'], after['validation'])
    details['local_validation'] = local_reports
    used_ids = split['fit']
    details.update(used=passed, reason='validated' if passed else 'validation_rejected', version=1,
        before=before, after=after, validation_scope='same_recording_observation_holdout',
        fit_frames=len(used_ids), depth_joint_counts=(depth[used_ids]>0).sum(0).tolist(),
        depth_frame_times=obs['t'][used_ids].tolist(), hands_measured=False,
        corrected_frames=(np.linalg.norm(candidate['correction'], axis=1)>1e-6).tolist() if passed else [],
        constraints='stereo_body_depth_and_two_view_body_feet_fingertips',
        limitations='Sparse noisy depth, estimated landmarks, no independent 3D ground truth.')
    return (candidate if passed else unchanged), details


def main():
    import argparse
    import os
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if hasattr(os, 'sched_getaffinity') and {4, 5, 6, 7} <= os.sched_getaffinity(0):
        os.sched_setaffinity(0, {4, 5, 6, 7})
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    baseline, obs = dict(np.load(args.input)), dict(np.load(args.observations))
    calibration = json.loads(args.calibration.read_text())
    candidate, details = refine(args.root, baseline, obs, calibration)
    np.savez(args.output, **candidate, metadata_json=np.array(json.dumps(details)))
    print(json.dumps(details), flush=True)


if __name__ == '__main__':
    main()
