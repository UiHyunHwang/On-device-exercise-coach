"""Fit lower-body angles to supported contact intervals on the board."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

FEET = np.array([[15, 16, 17], [18, 19, 20]])


def runs(mask):
    cuts = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(cuts[::2], cuts[1::2]))


def smooth(values, times, seconds):
    return np.array([np.median(values[abs(times-t) <= seconds], axis=0) for t in times])


def contact_intervals(times, segments, pixels, scores, heights, boundary_contact=False):
    weights = np.zeros((len(times), 2), np.float32)
    labels = np.full((len(times), 2), -1, int)
    label = 0
    for segment in np.unique(segments):
        ids = np.flatnonzero(segments == segment)
        t = times[ids]
        if len(t) < 3 or t[-1]-t[0] < (.16 if boundary_contact else .8):
            continue
        for side in range(2):
            confidence = np.median(scores[ids, side], axis=0)
            marker = int(confidence[:3].argmax()) if confidence[:3].max() > .55 else int(confidence.argmax())
            observed = scores[ids, side, marker] > .55
            center = pixels[ids, side, marker]
            center = smooth(center, t, .22)
            speed = np.linalg.norm(np.gradient(center, t, axis=0), axis=1)
            speed = smooth(speed[:, None], t, .22)[:, 0]
            stationary = observed & (speed < 16) & (heights[ids, side] < .10)
            # Keep turns and steps outside a fixed contact interval.
            for left, right in runs(stationary):
                edge = boundary_contact and (left == 0 or right == len(t))
                minimum = .16 if edge else .65
                if t[right-1]-t[left] < minimum:
                    continue
                start = left
                while start < right:
                    anchor = np.median(center[start:min(right, start+8)], axis=0)
                    moved = np.flatnonzero(np.linalg.norm(center[start:right]-anchor, axis=1) > 9)
                    stop = start+int(moved[0]) if len(moved) else right
                    if stop > start and t[stop-1]-t[start] >= minimum:
                        enter = np.ones(stop-start) if boundary_contact and start == 0 else (t[start:stop]-t[start])/.22
                        leave = np.ones(stop-start) if boundary_contact and stop == len(t) else (t[stop-1]-t[start:stop])/.22
                        phase = np.minimum(enter, leave)
                        w = np.clip(phase, 0, 1)
                        weights[ids[start:stop], side] = w*w*(3-2*w)
                        labels[ids[start:stop], side] = label
                        label += 1
                    start = max(stop, start+1)
    return weights, labels


def load_body(root, shape=None, contact_only=False):
    import torch
    sys.path.insert(0, str(root/'vendor/InstantHMR/training'))
    from mhr_body import MHRBody, _fk_levels, _compose, _normalize, _rotate
    with np.load(root/'models/instanthmr/contact-landmarks.npz') as data:
        constants = dict(data)
    with np.load(root/'models/mhr/assets/rig.npz') as rig:
        for key in ('joint_offsets', 'joint_prerotations', 'inverse_bind_pose'):
            constants[key] = rig[key].copy()
        constants['fk_partner'], constants['fk_active'] = _fk_levels(rig['joint_parents'])
    if contact_only:
        # Only shoulders, lower-body keypoints and soles are read by the contact fit.
        required = np.r_[5, 6, np.arange(9, 21)]
        landmark = np.flatnonzero(constants['W_vert'][required].any(0))
        selected = np.unique(np.r_[constants['landmark_vertices'][landmark], constants['sole_indices'].ravel()])
        inverse = np.full(len(constants['base_shape']), -1, int)
        inverse[selected] = np.arange(len(selected))
        for key in ('base_shape', 'skin_joint', 'skin_weight'):
            constants[key] = constants[key][selected]
        constants['shape_vectors'] = np.ascontiguousarray(constants['shape_vectors'][:, selected])
        constants['sole_indices'] = inverse[constants['sole_indices']]
        constants['landmark_vertices'] = inverse[constants['landmark_vertices'][landmark]]
        constants['W_vert'] = np.ascontiguousarray(constants['W_vert'][:, landmark])
    if shape is None:
        return MHRBody(constants).eval().requires_grad_(False)

    class FixedShapeBody(MHRBody):
        def skin(self, state, shape_params):
            if shape_params.requires_grad or not torch.equal(shape_params, self.fixed_shape):
                raise ValueError('Fixed-shape fitting requires an unchanged identity')
            count, influences = self.skin_joint.shape
            bone = _compose(state, self.inverse_bind_pose)
            bone = bone.index_select(-2, self.skin_joint.flatten()).unflatten(-2, (count, influences))
            t, q, s = bone[..., :3], _normalize(bone[..., 3:7]), bone[..., 7:]
            return ((t+_rotate(q, s*self.fixed_rest.unsqueeze(-2)))*self.skin_weight[..., None]).sum(-2)

    if shape.requires_grad:
        raise ValueError('Cannot cache an identity being optimized')
    body = FixedShapeBody(constants).eval().requires_grad_(False)
    with torch.no_grad():
        body.register_buffer('fixed_shape', shape.detach().clone(), persistent=False)
        body.register_buffer('fixed_rest', body.base_shape+(shape@body.shape_vectors.flatten(1)).unflatten(
            -1, (len(body.base_shape), 3)), persistent=False)
    return body


def observed_anchor(anchor, normal, data, context, selected, side):
    """Fit a rigid foot on the floor using paired views and robust depth."""
    required = ('obs_stereo_points', 'obs_stereo_scores', 'obs_delta_ms', 'foot_xyz', 'foot_valid')
    if not all(key in data for key in required) or not all(key in context for key in ('K0', 'K1', 'R', 'T')):
        return anchor, None
    selected = np.asarray(selected)
    foot_ids = np.arange(side*3, side*3+3)
    paired = selected[abs(data['obs_delta_ms'][selected]) <= 10]
    uv = data['obs_stereo_points'][paired][:, :, foot_ids]
    score = data['obs_stereo_scores'][paired][:, :, foot_ids]
    good = (score > .7) & np.isfinite(uv).all(-1)
    depth = data['foot_xyz'][paired][:, foot_ids]
    valid = data['foot_valid'][paired][:, foot_ids] & np.isfinite(depth).all(-1)
    if len(paired) < 6 or valid.sum() < 8 or (valid.sum(0) >= 2).sum() < 2:
        return anchor, None
    train = np.arange(len(paired)) % 3 != 2
    test = ~train
    if good[test].sum() < 6:
        return anchor, None
    k = np.array([context['K0'], context['K1']])
    r, t = np.array(context['R']), np.array(context['T']).reshape(3)
    across = np.array([1., 0, 0])-normal*normal[0]
    across /= np.linalg.norm(across)
    forward = np.cross(across, normal)
    center = anchor.mean(0)
    local = anchor-center

    def transformed(p):
        c, s = np.cos(p[2]), np.sin(p[2])
        turned = local*c+np.cross(normal, local)*s+np.outer(local@normal, normal)*(1-c)
        return center+turned+p[0]*across+p[1]*forward

    def project(x):
        q = np.stack((x, x@r.T+t))@k.transpose(0, 2, 1)
        return q[..., :2]/np.maximum(q[..., 2:], .1)

    def residual(p):
        x = transformed(p)
        image = (project(x)[None]-uv[train])/3
        image = image[good[train]]*np.sqrt(score[train][good[train]])[:, None]
        metric = ((x[None]-depth[train])/.12)[valid[train]]
        return np.r_[image.ravel(), metric.ravel(), p/np.array([.15, .15, .6])]

    p = np.zeros(3)
    for _ in range(20):
        error = residual(p)
        jac = np.stack([(residual(p+np.eye(3)[i]*1e-4)-error)/1e-4 for i in range(3)], 1)
        weight = np.minimum(1, 1.5/np.maximum(abs(error), 1e-6))
        step = np.linalg.solve(jac.T@(weight[:, None]*jac)+np.eye(3)*.01, jac.T@(weight*error))
        p = np.clip(p-step, [-.18, -.18, -.65], [.18, .18, .65])
        if np.linalg.norm(step) < 1e-5:
            break
    result = transformed(p)
    before = np.linalg.norm(project(anchor)[None]-uv[test], axis=-1)[good[test]]
    after = np.linalg.norm(project(result)[None]-uv[test], axis=-1)[good[test]]
    accepted = bool(np.median(after)+.2 < np.median(before) and np.linalg.norm(result-anchor, axis=1).max() < .22)
    report = dict(side=side, paired_samples=len(paired), depth_points=int(valid.sum()),
        validation_points=len(before), before_px=float(np.median(before)), after_px=float(np.median(after)),
        translation_m=p[:2].tolist(), yaw_radians=float(p[2]), accepted=accepted)
    return (result if accepted else anchor), report


def run(root, data, threads=2):
    import torch
    torch.set_num_threads(threads)
    started = time.monotonic()
    tensor = lambda x: torch.tensor(x, dtype=torch.float32)
    times, params, trans = (data[k] for k in ('times', 'params', 'trans'))
    scale = float(data['scale'])
    shape = tensor(data['shape'])
    body = load_body(root, shape, contact_only=True)
    context = json.loads(str(data['context_json']))
    final_ground = bool(context.get('final_ground_contact'))
    fast_fit = bool(context.get('fast_fit'))
    joints, soles = [], []
    with torch.inference_mode():
        for start in range(0, len(times), 32):
            j, v = body(tensor(params[start:start+32]), shape)
            joints.extend(j.numpy()*scale+trans[start:start+32, None])
            soles.extend(v[:, body.sole_indices].numpy()*scale+trans[start:start+32, None, None])
        neutral = params[:1].copy(); neutral[:, :130] = 0
        nj, nv = body(tensor(neutral), shape)
        neutral_bottom = float(data['neutral_bottom_y'])
        foot_heights = (neutral_bottom-nj[0, FEET, 1].numpy())*scale
        sole_heights = (neutral_bottom-nv[0, body.sole_indices, 1].numpy())*scale
    joints, soles = np.array(joints), np.array(soles)
    floor = context.get('floor')
    if floor:
        n = np.array(floor['normal'])
        offset = floor['offset_m']
    else:
        up = joints[:, [5, 6]].mean(1)-joints[:, [13, 14]].mean(1)
        n = np.median(up[np.linalg.norm(up, axis=1) >= np.quantile(np.linalg.norm(up, axis=1), .8)], axis=0)
        n /= np.linalg.norm(n)
        offset = -float(np.median(np.min(soles@n, axis=(1, 2))))
        floor = dict(normal=n.tolist(), offset_m=offset, mode='estimated', id=None)
    heights = np.min(soles@n+offset, axis=2)
    # Historical planes supply orientation, not an unverified current height.
    background_floor = (floor['mode'] == 'stereo_background_plane' and floor.get('quality_passed')
                        and floor.get('calibration_id') == context.get('calibration_id'))
    if floor['mode'] != 'measured' and not background_floor:
        old_offset = offset
        if 'foot_xyz' in data and np.count_nonzero(data['foot_valid']) >= 60:
            valid = data['foot_valid']
            residual = (data['foot_xyz']@n-foot_heights.reshape(1, 6))[valid]
            offset = -float(np.median(residual))
            floor['height_source'] = 'stereo_foot_observations'
            floor['depth_observations'] = int(valid.sum())
        else:
            offset = -float(np.median(np.min(soles@n, axis=(1, 2))))
            floor['height_source'] = 'model_feet'
        if not .2 < offset < 2.5 or abs(offset-old_offset) > .25:
            raise ValueError('The estimated floor and observed foot height differ too much.')
        floor.update(offset_m=offset, height_adjustment_m=offset-old_offset)
        heights = np.min(soles@n+offset, axis=2)
    elif abs(float(np.median(heights))) > .15:
        up = joints[:, [5, 6]].mean(1)-joints[:, [13, 14]].mean(1)
        n = np.median(up[np.linalg.norm(up, axis=1) >= np.quantile(np.linalg.norm(up, axis=1), .8)], axis=0)
        n /= np.linalg.norm(n)
        offset = -float(np.median(np.min(soles@n, axis=(1, 2))))
        floor = dict(normal=n.tolist(), offset_m=offset, mode='estimated', id=None,
            rejected_floor_id=floor.get('id'), height_source='model_feet', reason='saved_floor_conflicts_with_current_feet')
        heights = np.min(soles@n+offset, axis=2)
    foot = joints[:, FEET]
    k = np.array(context.get('K0', [[1000, 0, 640], [0, 1000, 360], [0, 0, 1]]))
    q = foot@k.T
    pixels = q[..., :2]/q[..., 2:]
    ankle = joints[:, [13, 14]]@k.T
    pixels = np.concatenate((pixels, (ankle[..., :2]/ankle[..., 2:])[:, :, None]), axis=2)
    scores = np.ones((len(times), 2, 4))*.6
    observation_source = 'model_projection'
    if 'obs_times' in data:
        observation_source = 'recorded_image_features'
        scores[:] = 0
        for i,t in enumerate(times):
            near = np.flatnonzero((abs(data['obs_times']-t) <= .3) & (data['obs_sets'] == data['sets'][i]))
            if len(near):
                at = near[abs(data['obs_times'][near]-t).argmin()]
                pixels[i, :, :3] = data['obs_points'][at].reshape(2, 3, 2)
                scores[i, :, :3] = data['obs_scores'][at].reshape(2, 3)
                if 'obs_ankles' in data:
                    pixels[i, :, 3] = data['obs_ankles'][at]
                    scores[i, :, 3] = data['obs_ankle_scores'][at]
    boundary_contact = final_ground or (observation_source == 'recorded_image_features' and
        floor.get('height_source') == 'stereo_foot_observations')
    weights, labels = contact_intervals(times, data['segments'], pixels, scores, heights, boundary_contact)
    penetration = np.clip(-heights/.008, 0, 1) if final_ground else np.zeros_like(weights)
    targets = foot.copy()
    anchor_reports = []
    for side in range(2):
        for label in np.unique(labels[:, side]):
            if label < 0:
                continue
            ids = np.flatnonzero(labels[:, side] == label)
            anchor = np.median(foot[ids, side], axis=0)
            anchor += (foot_heights[side]-anchor@n-offset)[:, None]*n
            if 'obs_times' in data:
                selected = np.flatnonzero((data['obs_times'] >= times[ids[0]]) &
                    (data['obs_times'] <= times[ids[-1]]) & (data['obs_sets'] == data['sets'][ids[0]]))
                anchor, report = observed_anchor(anchor, n, data, context, selected, side)
                if report:
                    report.update(start=float(times[ids[0]]), end=float(times[ids[-1]]))
                    anchor_reports.append(report)
            targets[ids, side] = anchor
    active = np.flatnonzero(np.maximum(weights, penetration).max(1) > 0)
    corrected, translated = params.copy(), trans.copy()
    fit_seconds = 0.
    fit_iterations,early_stopped = 0,False
    if len(active):
        # A compact full-sequence fit avoids independent frame snapping.
        ids = np.unique(np.r_[np.arange(0, len(times), 3 if final_ground else 5), len(times)-1,
            np.flatnonzero(np.diff(labels, axis=0).any(1))])
        base, base_t = tensor(params[ids]), tensor(trans[ids])
        delta = torch.zeros((len(ids), 21), requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=.009)
        w = tensor(weights[ids]); target = tensor(targets[ids]); normal = tensor(n)
        lower_target = lower_weight = None
        foot_target = foot_weight = None
        if 'obs_lower_points' in data and all(key in context for key in ('K0', 'K1', 'R', 'T')):
            observed = np.zeros((len(ids), 2, 6, 2))
            confidence = np.zeros((len(ids), 2, 6))
            foot_observed = np.zeros_like(observed)
            foot_confidence = np.zeros_like(confidence)
            for at, frame in enumerate(ids):
                near = np.flatnonzero((abs(data['obs_times']-times[frame]) <= .15) &
                    (data['obs_sets'] == data['sets'][frame]) & (abs(data['obs_delta_ms']) <= 10))
                if len(near):
                    j = near[abs(data['obs_times'][near]-times[frame]).argmin()]
                    observed[at] = data['obs_lower_points'][j]
                    confidence[at] = data['obs_lower_scores'][j]
                    if final_ground and 'obs_stereo_points' in data:
                        foot_observed[at] = data['obs_stereo_points'][j]
                        foot_confidence[at] = data['obs_stereo_scores'][j]
            lower_target = tensor(np.nan_to_num(observed))
            lower_weight = tensor((confidence > .7)*np.isfinite(observed).all(-1)*np.nan_to_num(confidence))
            foot_target = tensor(np.nan_to_num(foot_observed))
            foot_weight = tensor((foot_confidence > .7)*np.isfinite(foot_observed).all(-1)*np.nan_to_num(foot_confidence))
            intrinsic = tensor([context['K0'], context['K1']])
            rotation, translation = tensor(context['R']), tensor(context['T']).reshape(3)
        links = tensor((np.diff(data['segments'][ids]) == 0) & (np.diff(times[ids]) < .25))
        limits = tensor([.25]*18+([0.]*3 if final_ground else [.045]*3))
        fit_started = time.monotonic()
        from .replay_speed import FitBudget
        budget = FitBudget(18 if final_ground else 20,25 if final_ground else 30) if fast_fit else None
        best_delta = None
        for iteration in range(budget.maximum if budget else 25 if final_ground else 45):
            optimizer.zero_grad()
            p = torch.cat((base[:, :50], base[:, 50:68]+delta[:, :18], base[:, 68:]), 1)
            j, v = body(p, shape)
            xyz = j*scale+(base_t+delta[:, 18:])[:, None]
            sole = v[:, body.sole_indices]*scale+(base_t+delta[:, 18:])[:, None, None]
            residual = (xyz[:, FEET]-target)/.012
            fit = torch.nn.functional.smooth_l1_loss(residual, torch.zeros_like(residual), reduction='none').mean((2,3))
            loss = (2 if final_ground else 1)*(fit*w).sum()/w.sum().clamp_min(1)
            plane = (sole@normal+offset-tensor(sole_heights))/.008
            loss = loss+2*(plane.square().mean(2)*w).sum()/w.sum().clamp_min(1)
            if final_ground:
                loss = loss+6*torch.relu(-(sole@normal+offset)/.004).square().mean()
                dt = tensor(np.diff(times[ids])).clamp_min(.001)
                speed = (xyz[1:, FEET]-xyz[:-1, FEET])/dt[:, None, None, None]
                static = w[1:]*w[:-1]*links[:, None]
                loss = loss+.5*((speed/.05).square().mean((2, 3))*static).sum()/static.sum().clamp_min(1)
            if lower_target is not None:
                lower = xyz[:, 9:15]
                views = torch.stack((lower, lower@rotation.T+translation), 1)
                projected = views@intrinsic.transpose(1, 2)
                uv = projected[..., :2]/projected[..., 2:].clamp_min(.1)
                image_loss = torch.nn.functional.smooth_l1_loss((uv-lower_target)/6,
                    torch.zeros_like(uv), reduction='none').mean(-1)
                loss = loss+2*(image_loss*lower_weight).sum()/lower_weight.sum().clamp_min(1)
                if final_ground:
                    feet = xyz[:, FEET.reshape(-1)]
                    views = torch.stack((feet, feet@rotation.T+translation), 1)
                    projected = views@intrinsic.transpose(1, 2)
                    uv = projected[..., :2]/projected[..., 2:].clamp_min(.1)
                    image_loss = torch.nn.functional.smooth_l1_loss((uv-foot_target)/4,
                        torch.zeros_like(uv), reduction='none').mean(-1)
                    loss = loss+3*(image_loss*foot_weight).sum()/foot_weight.sum().clamp_min(1)
            loss = loss+.04*(delta[:, :18]/.2).square().mean()+.12*(delta[:, 18:]/.025).square().mean()
            loss = loss+(.3 if final_ground else .1)*((delta[1:]-delta[:-1])/.05).square().mean(1).mul(links).mean()
            loss = loss+((delta[:, :18]/.08).square().mean(1)*(1-w.max(1).values)).mean()
            fit_iterations=iteration+1
            if budget:
                improved,early_stopped=budget.update(float(loss.detach()))
                if improved:best_delta=delta.detach().clone()
                if early_stopped:break
            loss.backward(); optimizer.step()
            with torch.no_grad():
                delta.clamp_(-limits, limits)
        if best_delta is not None:
            with torch.no_grad():delta.copy_(best_delta)
        fit_seconds = time.monotonic()-fit_started
        change = delta.detach().numpy()
        dense = np.zeros((len(times), 21), np.float32)
        for segment in np.unique(data['segments']):
            source = np.flatnonzero(data['segments'][ids] == segment)
            target_ids = np.flatnonzero(data['segments'] == segment)
            if len(source):
                dense[target_ids] = np.stack([np.interp(times[target_ids], times[ids[source]], col) for col in change[source].T], 1)
        # Release each leg independently when its foot moves.
        release = np.maximum(weights, penetration)
        dense[:, :9] *= release[:, 1, None]
        dense[:, 9:18] *= release[:, 0, None]
        dense[:, 18:] *= release.max(1)[:, None]
        corrected[:, 50:68] += dense[:, :18]
        translated += dense[:, 18:]
    after_soles = []
    with torch.inference_mode():
        for start in range(0, len(times), 32):
            _, v = body(tensor(corrected[start:start+32]), shape)
            after_soles.extend(v[:, body.sole_indices].numpy()*scale+translated[start:start+32, None, None])
    after_soles = np.array(after_soles)
    trusted = weights > .95
    before_min, after_min = soles@n+offset, after_soles@n+offset
    metrics = dict(all_frames_penetration_before_p95_m=float(np.quantile(np.maximum(-np.min(before_min, axis=2),0),.95)),
        all_frames_penetration_after_p95_m=float(np.quantile(np.maximum(-np.min(after_min, axis=2),0),.95)),
        all_frames_penetration_after_max_m=float(np.maximum(-np.min(after_min, axis=2),0).max()),
        boundary_contact=boundary_contact, contact_frames=int(trusted.any(1).sum()), total_frames=len(times), contact_intervals=int(labels.max()+1),
        sole_height_abs_before_m=float(np.abs(np.min(before_min, axis=2))[trusted].mean()) if trusted.any() else None,
        sole_height_abs_after_m=float(np.abs(np.min(after_min, axis=2))[trusted].mean()) if trusted.any() else None,
        fit_seconds=fit_seconds, total_seconds=time.monotonic()-started,
        iterations=fit_iterations,early_stopped=early_stopped,adaptive_fitting=fast_fit)
    floor['measured'] = floor['mode'] == 'measured' or bool(background_floor)
    metadata = dict(floor=floor, observation_source=observation_source, metrics=metrics, version=2,
        stereo_feet_used=any(r['accepted'] for r in anchor_reports), foot_anchor_validation=anchor_reports,
        feet_measured=False, note='Contact is estimated from stationary visible feet. Moving feet are released.')
    print(json.dumps(metadata), flush=True)
    return dict(params=corrected, trans=translated, weights=weights, metadata_json=np.array(json.dumps(metadata)))


def main():
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if hasattr(os, 'sched_getaffinity') and {4,5,6,7} <= os.sched_getaffinity(0):
        os.sched_setaffinity(0, {4,5,6,7})
    torch.set_num_interop_threads(1)
    with np.load(args.input) as data:
        result = run(args.root, dict(data))
    np.savez(args.output, **result)


if __name__ == '__main__':
    main()
