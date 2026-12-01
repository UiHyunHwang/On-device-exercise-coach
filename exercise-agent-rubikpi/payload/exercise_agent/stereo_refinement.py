"""Uncertainty-aware bilateral feet, contact and root refinement."""
import time
import numpy as np
from .instanthmr_stereo import COCO, FEET, FINGERS, FINGER_OBS, interpolate, spline_basis


def observed_feet(obs, calibration):
    """Triangulate undistorted foot landmarks without an OpenCV dependency."""
    k0, k1, rotation = [np.asarray(calibration[key], float) for key in ('K0', 'K1', 'R')]
    translation = np.asarray(calibration['T'], float).reshape(3)
    p0, p1 = k0@np.c_[np.eye(3), np.zeros(3)], k1@np.c_[rotation, translation]
    uv = np.asarray(obs['undistorted'][:, :, 17:23], float)
    finite = np.isfinite(uv).all((1, 3))
    uv = np.nan_to_num(uv, nan=0., posinf=0., neginf=0.)
    a = np.stack((uv[:, 0, :, 0, None]*p0[2]-p0[0], uv[:, 0, :, 1, None]*p0[2]-p0[1],
                  uv[:, 1, :, 0, None]*p1[2]-p1[0], uv[:, 1, :, 1, None]*p1[2]-p1[1]), -2)
    _, _, vh = np.linalg.svd(a)
    h = vh[..., -1, :]
    xyz = h[..., :3]/np.where(abs(h[..., 3:]) > 1e-9, h[..., 3:], np.nan)
    other = xyz@rotation.T+translation
    q0, q1 = xyz@k0.T, other@k1.T
    error = np.maximum(np.linalg.norm(q0[..., :2]/q0[..., 2:]-uv[:, 0], axis=-1),
                       np.linalg.norm(q1[..., :2]/q1[..., 2:]-uv[:, 1], axis=-1))
    ray0 = xyz/np.maximum(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-6)
    ray1 = other@rotation
    ray1 /= np.maximum(np.linalg.norm(ray1, axis=-1, keepdims=True), 1e-6)
    angle = np.degrees(np.arccos(np.clip((ray0*ray1).sum(-1), -1, 1)))
    valid = ((obs['scores'][:, :, 17:23].min(1) > .7) & (error < 2) & (angle > .5)
             & (xyz[..., 2] > .5) & (xyz[..., 2] < 6) & (other[..., 2] > .5)
             & (abs(obs['delta_ms']) <= 10)[:, None] & finite & np.isfinite(xyz).all(-1))
    width, height = calibration['image_size']
    for side in (0, 1):
        p = obs['points'][:, side, 17:23]
        valid &= (p[..., 0] > 8) & (p[..., 0] < width-8) & (p[..., 1] > 8) & (p[..., 1] < height-8)
    return np.where(valid[..., None], xyz, 0).astype(np.float32).reshape(-1, 2, 3, 3), valid.reshape(-1, 2, 3)


def robust_line(t, values):
    x = np.c_[np.ones(len(t)), t-np.mean(t)]
    weights = np.ones(len(t))
    for _ in range(4):
        fit = np.linalg.lstsq(x*weights[:, None]**.5, values*weights[:, None]**.5, rcond=None)[0]
        residual = values-x@fit
        sigma = np.maximum(1.4826*np.median(abs(residual-np.median(residual, axis=0)), axis=0), .008)
        length = np.linalg.norm(residual/sigma, axis=1)
        weights = np.minimum(1, 2/np.maximum(length, 1e-6))
    spread = max(float(((t-np.mean(t))**2*weights).sum()), .05)
    return fit[0], fit[1], sigma/np.sqrt(spread), sigma/np.sqrt(max(weights.sum(), 1))


def contact_evidence(times, segments, obs, xyz, valid, train, floor, sole_offsets):
    """Only decisive 3D evidence changes an existing contact decision."""
    normal, offset = np.asarray(floor['normal']), float(floor['offset_m'])
    state = np.zeros((len(times), 2), np.int8)
    speed = np.full((len(times), 2), np.nan)
    heights = np.full_like(speed, np.nan)
    ids = np.asarray(train)
    for segment in np.unique(segments):
        frames = np.flatnonzero(segments == segment)
        selected = ids[(obs['t'][ids] >= times[frames[0]]) & (obs['t'][ids] <= times[frames[-1]])]
        for frame in frames:
            neighbors = selected[abs(obs['t'][selected]-times[frame]) <= 1.8]
            if len(neighbors) < 3:
                continue
            for side in (0, 1):
                estimates = []
                for marker in range(3):
                    keep = neighbors[valid[neighbors, side, marker]]
                    if len(keep) < 3 or np.ptp(obs['t'][keep]) < .9:
                        continue
                    center, velocity, error, position_error = robust_line(obs['t'][keep], xyz[keep, side, marker])
                    height = float(center@normal+offset-sole_offsets[side, marker])
                    height_error = np.linalg.norm(normal*position_error)+.025
                    estimates.append((np.linalg.norm(velocity), np.linalg.norm(error), height, height_error))
                if len(estimates) < 2:
                    continue
                v, dv, h, dh = np.median(estimates, axis=0)
                speed[frame, side], heights[frame, side] = v, h
                if v-2*dv > .14 or h-2*dh > .08:
                    state[frame, side] = -1
                elif v+2*dv < .18 and abs(h)+2*dh < .11:
                    state[frame, side] = 1
    return state, dict(confirmed=int((state == 1).sum()), released=int((state == -1).sum()),
        unknown=int((state == 0).sum()), evaluated=int(np.isfinite(speed).sum()),
        floor_measured=bool(floor.get('measured')), uncertainty_height_margin_m=.025)


def update_contacts(times, segments, old, state):
    from .instanthmr_contact import runs
    weights = old.copy()
    for segment in np.unique(segments):
        ids = np.flatnonzero(segments == segment)
        t = times[ids]
        for side in (0, 1):
            for decision in (-1, 1):
                for a, b in runs(state[ids, side] == decision):
                    if t[b-1]-t[a] < .4:
                        continue
                    ramp = np.clip(np.minimum(t[a:b]-t[a], t[b-1]-t[a:b])/.2, 0, 1)
                    ramp = ramp*ramp*(3-2*ramp)
                    if decision == 1:
                        weights[ids[a:b], side] = np.maximum(weights[ids[a:b], side], ramp)
                    else:
                        weights[ids[a:b], side] *= 1-ramp
    return weights


def contact_anchors(times, segments, weights, feet):
    from .instanthmr_contact import runs
    target, labels = feet.copy(), np.full(weights.shape, -1, int)
    index = 0
    for segment in np.unique(segments):
        ids = np.flatnonzero(segments == segment)
        for side in (0, 1):
            for a, b in runs(weights[ids, side] > .5):
                group = ids[a:b]
                if times[group[-1]]-times[group[0]] < .6:
                    continue
                target[group, side] = np.median(feet[group, side], axis=0)
                labels[group, side] = index
                index += 1
    return target, labels


def relative_targets(obs, xyz, valid, selected):
    target = xyz[selected, 0]-xyz[selected, 1]
    mask = valid[selected].all(1)
    # Estimate ordering only from temporally supported, matching foot landmarks.
    sign = np.zeros(mask.shape, np.float32)
    for i, sample in enumerate(selected):
        near = selected[(abs(obs['t'][selected]-obs['t'][sample]) <= 1.2) &
                        (obs['set'][selected] == obs['set'][sample]) &
                        (obs['epoch'][selected] == obs['epoch'][sample])]
        for marker in range(3):
            ids = near[valid[near, :, marker].all(1)]
            if len(ids) < 4:
                continue
            values = xyz[ids, 0, marker, 2]-xyz[ids, 1, marker, 2]
            median = np.median(values)
            deviation = 1.4826*np.median(abs(values-median))
            if abs(median) > max(.08, 2*deviation/np.sqrt(min(len(ids), 3))):
                sign[i, marker] = np.sign(median)
    return target, mask, sign


def evaluate_body(body, data):
    import torch
    j, soles = [], []
    with torch.inference_mode():
        for start in range(0, len(data['times']), 48):
            joints, vertices = body(torch.tensor(data['mhr_params'][start:start+48]), torch.tensor(data['shape_params']))
            trans = data['cam_trans'][start:start+48]
            j.append(joints.numpy()*float(data['body_scale'])+trans[:, None])
            soles.append(vertices[:, body.sole_indices].numpy()*float(data['body_scale'])+trans[:, None, None])
    return np.concatenate(j), np.concatenate(soles)


def fit_stage(body, baseline, obs, calibration, xyz, valid, train, floor, stage, iterations=45, depth_enabled=True):
    import torch
    tensor = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    started = time.monotonic()
    joints, soles = evaluate_body(body, baseline)
    times, segments = baseline['times'], baseline['segments']
    normal, offset = np.asarray(floor['normal']), float(floor['offset_m'])
    feet = joints[:, 15:21].reshape(-1, 2, 3, 3)
    contact = baseline['contact_weights'].copy()
    evidence = None
    initial_params = baseline['mhr_params'].copy()
    initial_trans = baseline['cam_trans'].copy()
    if stage == 2 and depth_enabled:
        heights = feet@normal+offset
        sole_offsets = np.median(heights[contact.min(1) > .8], axis=0) if (contact.min(1) > .8).any() else np.median(heights, axis=0)
        state, evidence = contact_evidence(times, segments, obs, xyz, valid, train, floor, sole_offsets)
        contact = update_contacts(times, segments, contact, state)
        released = np.clip(baseline['contact_weights']-contact, 0, 1)
        delta = baseline.get('old_contact_delta')
        if delta is not None:
            initial_params[:, 50:59] -= delta[:, 50:59]*released[:, 1, None]
            initial_params[:, 59:68] -= delta[:, 59:68]*released[:, 0, None]
            initial_trans -= baseline.get('old_contact_translation', 0)*released.min(1)[:, None]
    anchor, labels = contact_anchors(times, segments, contact, feet)
    basis = spline_basis(times, segments, spacing=1.2 if stage < 3 else 4.)
    matrix = tensor(interpolate(times, basis, obs['t'][train]))
    base = tensor(interpolate(times, initial_params, obs['t'][train]))
    translation = tensor(interpolate(times, initial_trans, obs['t'][train]))
    shape = tensor(baseline['shape_params']);scale = float(baseline['body_scale'])
    weights = tensor(interpolate(times, contact, obs['t'][train]))
    planted = tensor(interpolate(times, anchor.reshape(len(times), 6, 3), obs['t'][train]))
    original_soles = tensor(interpolate(times, soles, obs['t'][train]))
    k0, k1, r = [tensor(calibration[k]) for k in ('K0', 'K1', 'R')]
    tr = tensor(calibration['T']).reshape(3);n = tensor(normal)
    selected_model = list(COCO[5:])+list(range(15, 21))+FINGERS
    selected_obs = list(range(5, 23))+FINGER_OBS
    target = tensor(np.nan_to_num(obs['undistorted'][train][:, :, selected_obs]))
    confidence = obs['scores'][train][:, :, selected_obs]
    mask = (confidence > .7)*confidence
    mask *= (abs(obs['delta_ms'][train]) <= 10)[:, None, None]
    mask = tensor(mask)
    relative, pair_mask, sign = relative_targets(obs, xyz, valid, train)
    relative, pair_mask, sign = tensor(relative), tensor(pair_mask), tensor(sign)
    z = np.maximum(xyz[train, :, :, 2], 1)
    f = float(calibration['K0'][0][0]);b = np.linalg.norm(calibration['T'])
    sigma_pair = np.maximum(.10, np.sqrt(((1.5*z*z/(f*b))**2).sum(1)))
    pair_sigma = tensor(np.stack((sigma_pair*.5, sigma_pair*.5, sigma_pair), -1))
    torso_ids = [5, 6, 11, 12];torso_model = COCO[torso_ids]
    torso_target = tensor(obs['xyz'][train][:, torso_ids])
    torso_mask = tensor(obs['stereo'][train][:, torso_ids])
    z = np.maximum(obs['xyz'][train][:, torso_ids, 2], 1)
    sigma = np.maximum(.08, 1.5*z*z/(f*b))
    torso_sigma = tensor(np.stack((sigma*.4, sigma*.4, sigma), -1))
    chosen = np.r_[np.arange(54, 59), np.arange(63, 68)] if stage == 1 else np.r_[np.arange(50, 68)] if stage == 2 else np.r_[np.arange(3, 6), np.arange(50, 68)]
    limits = np.array([.12]*len(chosen)+([.035, .035, .09] if stage == 3 else []), np.float32)
    if stage == 3:limits[:3] = .05
    control = torch.zeros((basis.shape[1], len(limits)), requires_grad=True)
    optimizer = torch.optim.Adam([control], lr=.025)
    def robust(error, weight):
        loss = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error), reduction='none').mean(-1)
        return (loss*weight).sum()/weight.sum().clamp_min(1)
    for iteration in range(iterations):
        optimizer.zero_grad()
        change = matrix@(torch.tanh(control)*tensor(limits))
        p = base.clone();p[:, chosen] = p[:, chosen]+change[:, :len(chosen)]
        trans = translation+(change[:, -3:] if stage == 3 else 0)
        j, v = body(p, shape);q = j*scale+trans[:, None]
        sole = v[:, body.sole_indices]*scale+trans[:, None, None]
        q0 = q[:, selected_model]@k0.T;q1 = (q[:, selected_model]@r.T+tr)@k1.T
        uv = torch.stack((q0[..., :2]/q0[..., 2:].clamp_min(.2), q1[..., :2]/q1[..., 2:].clamp_min(.2)), 1)
        image = (uv-target)/5
        loss = 4*robust(image[:, :, :12], mask[:, :, :12])+2*robust(image[:, :, 12:18], mask[:, :, 12:18])
        loss = loss+.5*robust(image[:, :, 18:], mask[:, :, 18:])
        foot = q[:, 15:21].reshape(-1, 2, 3, 3)
        difference = foot[:, 0]-foot[:, 1]
        loss = loss+(1.8 if stage == 1 else .4)*float(depth_enabled)*robust((difference-relative)/pair_sigma, pair_mask)
        ordering = torch.relu(.05-sign*difference[..., 2])/.05
        loss = loss+.5*float(depth_enabled)*((ordering**2)*(sign != 0)).sum()/(sign != 0).sum().clamp_min(1)
        if stage == 1:
            loss = loss+.4*robust((q[:, 15:21]-planted)/.015, weights.repeat_interleave(3, 1))
        elif stage == 2:
            loss = loss+2.5*robust((q[:, 15:21]-planted)/.012, weights.repeat_interleave(3, 1))
        elif stage == 3:
            loss = loss+2*robust((q[:, 15:21]-planted)/.008, weights.repeat_interleave(3, 1))
            loss = loss+3*float(depth_enabled)*robust((q[:, torso_model]-torso_target)/torso_sigma, torso_mask)
        plane = ((sole-original_soles)@n)/.006
        loss = loss+2*(plane.square().mean(2)*weights).sum()/weights.sum().clamp_min(1)
        loss = loss+.08*(change[:, :len(chosen)]/.08).square().mean()
        if stage == 3:loss = loss+.05*(change[:, -3:]/tensor([.03,.03,.06])).square().mean()
        smooth = control[1:]-control[:-1]
        loss = loss+.025*smooth.square().mean()
        loss.backward();optimizer.step()
    dense = basis@(torch.tanh(control).detach().numpy()*limits)
    params = initial_params.copy();params[:, chosen] += dense[:, :len(chosen)]
    trans = initial_trans+(dense[:, -3:] if stage == 3 else 0)
    candidate = {**baseline, 'mhr_params':params, 'cam_trans':trans, 'contact_weights':contact}
    cj, cs = evaluate_body(body, candidate)
    candidate['camera_joints'] = cj;candidate['soles'] = cs
    return candidate, dict(stage=stage,seconds=time.monotonic()-started,
        max_angle_change_degrees=float(abs(params-baseline['mhr_params']).max()*180/np.pi),
        max_root_change_mm=float(np.linalg.norm(trans-baseline['cam_trans'], axis=1).max()*1000),
        relative_depth_pairs=int(pair_mask.sum()),ordinal_constraints=int((sign != 0).sum()),
        contact_evidence=evidence), labels


def measure(data, reference, obs, calibration, xyz, valid, ids, floor, labels):
    from .instanthmr_stereo import metrics
    result = metrics(data['camera_joints'], reference, obs, calibration, ids)
    feet = interpolate(data['times'], data['camera_joints'][:, 15:21].reshape(-1,2,3,3), obs['t'][ids])
    target, mask, sign = relative_targets(obs, xyz, valid, ids)
    difference = feet[:,0]-feet[:,1]
    result['relative_depth_mae_mm'] = float(abs(difference[...,2]-target[...,2])[mask].mean()*1000) if mask.any() else None
    result['relative_vector_mae_mm'] = float(np.linalg.norm(difference-target,axis=-1)[mask].mean()*1000) if mask.any() else None
    result['ordinal_constraints'] = int((sign != 0).sum())
    result['ordinal_violations'] = int(((sign*difference[...,2]<0)&(sign != 0)).sum())
    torso = interpolate(data['times'],data['camera_joints'][:,COCO[[5,6,11,12]]],obs['t'][ids])
    tm = obs['stereo'][ids][:,[5,6,11,12]]
    result['torso_depth_mae_mm'] = float(abs(torso[...,2]-obs['xyz'][ids][:,[5,6,11,12],2])[tm].mean()*1000) if tm.any() else None
    normal=np.asarray(floor['normal']);height=data['soles']@normal+floor['offset_m']
    trusted=data['contact_weights']>.95
    h=height.min(2)
    result['sole_abs_mm'] = float(abs(h)[trusted].mean()*1000) if trusted.any() else None
    result['penetration_p95_mm'] = float(np.quantile(np.maximum(-h[trusted],0),.95)*1000) if trusted.any() else None
    drift=[];speed=[]
    centers=data['camera_joints'][:,15:21].reshape(-1,2,3,3).mean(2)
    for side in (0,1):
        for label in np.unique(labels[:,side]):
            if label<0:continue
            group=np.flatnonzero((labels[:,side]==label)&trusted[:,side])
            if len(group)<3:continue
            p=centers[group,side];drift.extend(np.linalg.norm(p-np.median(p,axis=0),axis=1))
            dt=np.diff(data['times'][group]);connected=dt<.1
            speed.extend((np.linalg.norm(np.diff(p,axis=0),axis=1)/dt)[connected])
    result['contact_drift_mm']=float(np.mean(drift)*1000) if drift else None
    result['contact_speed_mm_s']=float(np.mean(speed)*1000) if speed else None
    return result


def accept(before, after, stage):
    if any(value is None or not np.isfinite(value) for value in (*before.values(), *after.values())):
        return False, ['insufficient_evaluation_data']
    reasons=[]
    for group, tolerance in (('body',.15),('feet',.15),('fingers',.5)):
        for side in (0,1):
            key=f'{group}_{side}_px'
            if before[key] is not None and (after[key] is None or after[key]>before[key]+tolerance):reasons.append(key)
    for key, allowance in (('sole_abs_mm',.7),('penetration_p95_mm',1.),('contact_drift_mm',1.)):
        if before[key] is not None and (after[key] is None or after[key]>before[key]+allowance):reasons.append(key)
    if after['acceleration_mean']>before['acceleration_mean']*1.04+.005:reasons.append('motion_acceleration')
    if stage==1:
        improved=after['relative_depth_mae_mm']<before['relative_depth_mae_mm']*.99
    elif stage==2:
        improved=(after['contact_drift_mm']<before['contact_drift_mm']*.95 or after['contact_speed_mm_s']<before['contact_speed_mm_s']*.95)
    else:
        improved=(after['torso_depth_mae_mm']<before['torso_depth_mae_mm']*.99 and
            sum(after[f'body_{s}_px'] for s in (0,1))<sum(before[f'body_{s}_px'] for s in (0,1)))
    if not improved:reasons.append('insufficient_target_improvement')
    return not reasons,reasons
