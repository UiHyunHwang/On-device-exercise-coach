"""Generate SMPL-X motion on the board from its archived camera frames."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from .avatar import replay_folder, replay_set
import cv2
import numpy as np
from .avatar import atomic_json, identifier

BODY = np.arange(5, 17)
SMPL = np.array([16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])
H36 = np.array([11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3])
# Standard SMPL-X surface landmarks in COCO whole-body order.
MARKERS = [9120, 9448, 9929, 6, 616, 5770, 5780, 8846, 8463, 8474, 8635,
           5361, 4933, 5058, 5169, 5286, 8079, 7669, 7794, 7905, 8022]
MARKER_OBS = [0, 1, 2, 3, 4, 17, 18, 19, 20, 21, 22, 95, 99, 103, 107, 111, 116, 120, 124, 128, 132]


def rotation_between(a, b):
    a = a/max(np.linalg.norm(a), 1e-8)
    b = b/max(np.linalg.norm(b), 1e-8)
    v, cosine = np.cross(a, b), float(np.clip(a@b, -1, 1))
    if cosine < -.99999:
        axis = np.eye(3)[np.argmin(abs(a))]
        axis = np.cross(a, axis)
        return cv2.Rodrigues(axis/max(np.linalg.norm(axis), 1e-8)*np.pi)[0]
    skew = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3)+skew+skew@skew/max(1+cosine, 1e-8)


def seed_pose(rest, target, parents):
    poses = np.zeros((len(target), 55, 3), np.float32)
    index = {int(j): i for i, j in enumerate(SMPL)}
    for i, goal in enumerate(target):
        anchors = [1, 2, 16, 17]
        a = rest[anchors]-rest[anchors].mean(0)
        b = goal[[index[j] for j in anchors]]
        b = b-b.mean(0)
        u, _, vt = np.linalg.svd(a.T@b)
        r = vt.T@u.T
        if np.linalg.det(r) < 0:
            vt[-1] *= -1
            r = vt.T@u.T
        poses[i, 0] = cv2.Rodrigues(r)[0].ravel()
        global_r = [r]
        for j in range(1, 55):
            parent_r = global_r[parents[j]]
            child = {1: 4, 2: 5, 4: 7, 5: 8, 16: 18, 17: 19, 18: 20, 19: 21}.get(j)
            if child is not None:
                desired = goal[index[child]]-goal[index[j]]
                current = parent_r@(rest[child]-rest[j])
                absolute = rotation_between(current, desired)@parent_r
                poses[i, j] = cv2.Rodrigues(parent_r.T@absolute)[0].ravel()
            else:
                absolute = parent_r
            global_r.append(absolute)
    return poses


def group_indices(data):
    groups = []
    start = 0
    for i in range(1, len(data['t'])+1):
        if i == len(data['t']) or (data['t'][i]-data['t'][i-1] > .7
                or data['t'][i] <= data['t'][i-1] or data['set'][i] != data['set'][i-1]
                or data['epoch'][i] != data['epoch'][i-1]
                or not np.array_equal(data['size'][i], data['size'][i-1])):
            if i-start >= 3:
                groups.append(np.arange(start, i))
            start = i
    return groups


def resample_rotations(poses, source_t, output_t):
    from .replay_quality import curve_samples
    # Unwrap axis-angle branches before interpolation, within a single segment.
    values = poses.copy()
    for i in range(1, len(values)):
        for j in range(55):
            norm = np.linalg.norm(values[i, j])
            if norm < 1e-5:
                continue
            alternatives = np.stack([values[i, j], values[i, j]*(1-2*np.pi/norm), values[i, j]*(1+2*np.pi/norm)])
            values[i, j] = alternatives[np.argmin(np.linalg.norm(alternatives-values[i-1, j], axis=1))]
    right = np.clip(np.searchsorted(source_t, output_t), 1, len(source_t)-1)
    left = right-1
    weight = (output_t-source_t[left])/(source_t[right]-source_t[left])
    return curve_samples(values.reshape(len(values), -1), source_t, np.zeros(len(values)),
                         np.zeros(len(values)), left, right, weight).reshape(-1, 55, 3)


def fit_segment(body, lift, data, ids, calibration, scale, torch):
    from .avatar_worker import coco_to_h36m
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32)
    t = data['t'][ids]
    points, scores = data['undistorted'][ids, 0], data['scores'][ids, 0]
    width, height = data['size'][ids[0]]
    motion = coco_to_h36m(points[:, :17], scores[:, :17])
    motion[:, :, :2] = (motion[:, :, :2]-[width/2, height/2])/(min(width, height)/2)
    regular_t = np.linspace(t[0], t[-1], max(3, int(round((t[-1]-t[0])*10))+1))
    regular = np.stack([np.interp(regular_t, t, motion[:, j, k]) for j in range(17) for k in range(3)], -1).reshape(-1, 17, 3)
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(regular), 120):
            end = min(start+120, len(regular))
            lo, hi = max(0, start-40), min(len(regular), end+40)
            predictions.append(lift(tensor(regular[None, lo:hi]))[0, start-lo:end-lo].numpy())
        prediction = np.concatenate(predictions)
        prediction = np.stack([np.interp(t, regular_t, prediction[:, j, k]) for j in range(17) for k in range(3)], -1).reshape(-1, 17, 3)
        neutral = body(pose_rotvecs=torch.zeros(1, 55, 3), shape_betas=torch.zeros(1, 10), return_vertices=False)['joints'][0].numpy()*scale
    prediction -= prediction[:, :1]
    lengths = np.linalg.norm(prediction[:, H36[[6, 7]]]-prediction[:, H36[[10, 11]]], axis=-1)
    body_length = np.linalg.norm(neutral[[1, 2]]-neutral[[7, 8]], axis=-1).mean()
    factor = body_length/max(float(np.median(lengths)), .1)
    target = prediction[:, H36]*factor
    initial = seed_pose(neutral, target, body.kintree_parents)
    # Keep finger initialization neutral instead of inventing a gesture.
    initial[:, 22:] = 0
    parameters = tensor(initial).requires_grad_()
    root = np.zeros((len(ids), 3), np.float32)
    if calibration:
        k0, k1 = [np.asarray(calibration[f'K{s}'], np.float32) for s in (0, 1)]
    else:
        k0 = k1 = np.array([[max(width, height), 0, width/2], [0, max(width, height), height/2], [0, 0, 1]], np.float32)
    body_y = np.ptp(points[:, [5, 6, 15, 16], 1], axis=1)
    root[:, 2] = np.clip(k0[1, 1]*(body_length+float(np.linalg.norm(neutral[12]-neutral[0])))/np.maximum(body_y, 50), 1, 6)
    hip = points[:, [11, 12]].mean(1)
    root[:, :2] = (hip-k0[:2, 2])/np.diag(k0)[:2]*root[:, 2:]
    with torch.no_grad():
        local = body(pose_rotvecs=tensor(initial), shape_betas=torch.zeros(len(ids), 10), return_vertices=False)['joints'].numpy()*scale
    root -= local[:, 0]
    valid = data['stereo'][ids][:, BODY].copy()
    for i in range(len(ids)):
        if valid[i].sum() >= 3:
            root[i] = np.median(data['xyz'][ids[i], BODY][valid[i]]-local[i, SMPL][valid[i]], axis=0)
    # A fixed-depth initializer avoids disparity jitter becoming root motion.
    root[:, 2] = np.median(root[:, 2])
    root[:, :2] = (hip-k0[:2, 2])/np.diag(k0)[:2]*(root[:, 2:]+local[:, 0, 2:])-local[:, 0, :2]
    translation = tensor(root).requires_grad_()
    target_t, initial_t = tensor(target), tensor(initial)
    weight = tensor(np.clip(scores[:, BODY], 0, 1)*(scores[:, BODY] > .45))
    observed = tensor(points[:, BODY])
    ks = [tensor(k0), tensor(k1)]
    sw = tensor(valid)
    right = tensor(data['undistorted'][ids, 1][:, BODY])
    rotation = tensor(calibration['R'] if calibration else np.eye(3))
    shift = tensor(np.asarray(calibration['T']).reshape(3) if calibration else np.zeros(3))
    dt = tensor(np.diff(t)).clamp(min=.04)
    hand_j, hand_obs, hand_root = [], [], []
    for smpl_start, image_start, wrist in [(25, 91, 20), (40, 112, 21)]:
        for block, base in enumerate([5, 9, 17, 13, 1]):
            for part in range(3):
                hand_j.append(smpl_start+block*3+part)
                hand_obs.append(image_start+base+part)
                hand_root.append(wrist)
    hand_target = tensor(points[:, hand_obs]-points[:, np.where(np.array(hand_root) == 20, 91, 112)])
    hand_weight = tensor(np.clip(scores[:, hand_obs], 0, 1)*(scores[:, hand_obs] > .6))
    hand_weight *= tensor((scores[:, np.where(np.array(hand_root) == 20, 91, 112)] > .6))
    marker_weight = tensor(scores[:, MARKER_OBS]*(scores[:, MARKER_OBS] > .6))
    marker_target = tensor(points[:, MARKER_OBS])
    from .motion_continuity import stationary_feet
    contact = stationary_feet([dict(points=p[:17], scores=s[:17], size=[width, height])
                               for p, s in zip(points, scores)], t)
    contact_t = tensor(contact)
    extension = np.linalg.norm(local[:, 12]-local[:, [7, 8]].mean(1), axis=1)
    standing = extension >= np.quantile(extension, .8)
    up = np.median((local[:, 12]-local[:, [7, 8]].mean(1))[standing], axis=0)
    up = tensor(up/max(np.linalg.norm(up), 1e-6))
    anchor = np.zeros((len(ids), 2, 3), np.float32)
    anchored = np.zeros((len(ids), 2), bool)
    for side, coco in enumerate((15, 16)):
        for i in range(len(ids)):
            neighbors = np.flatnonzero((abs(t-t[i]) < 1.2) & contact[:, side] & data['stereo'][ids, coco])
            if contact[i, side] and len(neighbors) >= 3:
                anchor[i, side] = np.median(data['xyz'][ids[neighbors], coco], axis=0)
                anchored[i, side] = True
    anchor_t, anchored_t = tensor(anchor), tensor(anchored)
    with torch.no_grad():
        start_markers = body(pose_rotvecs=tensor(initial), shape_betas=torch.zeros(len(ids), 10))['vertices']*scale+tensor(root)[:, None]
        template = body(pose_rotvecs=torch.zeros(1, 55, 3), shape_betas=torch.zeros(1, 10))['vertices'][0]*scale
    sole_offsets = template[5:11, 1]-template[5:11, 1].min()
    floor_level = ((start_markers[:, 5:11]*up).sum(-1)-sole_offsets).median().detach().requires_grad_()
    def project(x, k):
        q = x@k.T
        return q[..., :2]/q[..., 2:].clamp(min=.2)
    optimizer = torch.optim.Adam([parameters, translation, floor_level], lr=.025)
    for step in range(190):
        body_result = body(pose_rotvecs=parameters, shape_betas=torch.zeros(len(ids), 10))
        joint = body_result['joints']*scale
        camera = joint+translation[:, None]
        selected = camera[:, SMPL]
        uv = project(camera, ks[0])
        image_error = (uv[:, SMPL]-observed)/8
        loss = (torch.nn.functional.smooth_l1_loss(image_error, torch.zeros_like(image_error), reduction='none').sum(-1)*weight).sum()/weight.sum().clamp(min=1)
        relative = joint[:, SMPL]-joint[:, :1]
        loss += (4. if step < 60 else .8)*((relative-target_t).square().sum(-1)*weight).mean()
        if sw.any():
            error = (project(selected@rotation.T+shift, ks[1])-right)/8
            loss += (torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error), reduction='none').sum(-1)*sw).sum()/sw.sum().clamp(min=1)
        hand_error = (uv[:, hand_j]-uv[:, hand_root]-hand_target)/5
        loss += .12*(torch.nn.functional.smooth_l1_loss(hand_error, torch.zeros_like(hand_error), reduction='none').sum(-1)*hand_weight).sum()/hand_weight.sum().clamp(min=1)
        marker_uv = project(body_result['vertices']*scale+translation[:, None], ks[0])
        marker_error = (marker_uv-marker_target)/6
        loss += .35*(torch.nn.functional.smooth_l1_loss(marker_error, torch.zeros_like(marker_error), reduction='none').sum(-1)*marker_weight).sum()/marker_weight.sum().clamp(min=1)
        sole_up = body_result['orientations'][:, [7, 8], :, 1]
        loss += 2.*((1-(sole_up*up).sum(-1))*(.1+contact_t)).mean()
        sole_height = ((body_result['vertices'][:, 5:11]*scale+translation[:, None])*up).sum(-1)-sole_offsets
        foot_contact = contact_t.repeat_interleave(3, dim=1)
        loss += 50.*((sole_height-floor_level).square()*foot_contact).sum()/foot_contact.sum().clamp(min=1)
        loss += 4.*((camera[:, [7, 8]]-anchor_t).square().sum(-1)*anchored_t).sum()/anchored_t.sum().clamp(min=1)
        hip_axis = camera[:, 1]-camera[:, 2]
        hip_axis = hip_axis/hip_axis.norm(dim=-1, keepdim=True).clamp(min=.05)
        stance = ((camera[:, 7]-camera[:, 8])*hip_axis).sum(-1)
        loss += 12.*(torch.relu(.10-stance).square()*contact_t.prod(-1)).mean()
        loss += .015*(parameters[:, 1:22]-initial_t[:, 1:22]).square().mean()
        loss += .02*parameters[:, 22:].square().mean()+.04*parameters[:, [10, 11, 12, 15]].square().mean()
        loss += .3*parameters[:, [4, 5], 1:].square().mean()
        if len(ids) > 2:
            velocity = (selected[1:]-selected[:-1])/dt[:, None, None]
            loss += .04*(velocity[1:]-velocity[:-1]).square().mean()
            loss += .03*(parameters[1:]-parameters[:-1]).square().mean()
            loss += .025*(parameters[2:]-2*parameters[1:-1]+parameters[:-2]).square().mean()
            foot_velocity = (camera[1:, [7, 8]]-camera[:-1, [7, 8]])/dt[:, None, None]
            loss += .3*(foot_velocity.square().sum(-1)*contact_t[1:]*contact_t[:-1]).mean()
        optimizer.zero_grad()
        if not torch.isfinite(loss):
            raise ValueError('The pose fit was unstable, so the result was not saved.')
        loss.backward()
        if not torch.isfinite(parameters.grad).all() or not torch.isfinite(translation.grad).all():
            raise ValueError('Check the joint rotation calculation.')
        torch.nn.utils.clip_grad_norm_([parameters, translation, floor_level], 4.)
        optimizer.step()
        with torch.no_grad():
            parameters[:, 1:22].clamp_(-3.0, 3.0)
            parameters[:, 22:].clamp_(-1.3, 1.3)
            parameters[:, [10, 11, 12, 15]] = parameters[:, [10, 11, 12, 15]].clamp(-.7, .7)
            parameters[:, [10, 11]] = parameters[:, [10, 11]].clamp(-.12, .12)
            translation[:, 2].clamp_(.5, 6)
        if step == 80:
            optimizer.param_groups[0]['lr'] = .009
    with torch.no_grad():
        joints = body(pose_rotvecs=parameters, shape_betas=torch.zeros(len(ids), 10), return_vertices=False)['joints']*scale+translation[:, None]
        error = np.linalg.norm(project(joints[:, SMPL], ks[0]).numpy()-points[:, BODY], axis=-1)
    return parameters.detach().numpy(), translation.detach().numpy(), error, valid


def material(body):
    labels = body.weights.numpy().argmax(1)
    colors = np.tile([.29, .34, .38, .85], (len(labels), 1))
    colors[np.isin(labels, [0, 1, 2, 4, 5, 7, 8, 10, 11])] = [.19, .22, .25, .85]
    colors[np.isin(labels, [12, 15, 20, 21, 22, 23, 24]) | (labels >= 25)] = [.65, .52, .43, .6]
    return colors.astype(np.float32)


def run(root, sid, output=None, reuse_observations=False):
    import torch
    root = Path(root).resolve()
    output = Path(output) if output else replay_folder(root, sid)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    stages = {}
    def status(progress, message):
        atomic_json(output/'status.json', dict(state='processing', progress=progress, message=message,
                    elapsed_seconds=round(time.monotonic()-started)))
    if hasattr(os, 'sched_setaffinity') and len(os.sched_getaffinity(0)) >= 8:
        os.sched_setaffinity(0, {4, 5, 6, 7})
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(2)
    status(1, 'Analyzing both recorded views on the board…')
    if not reuse_observations:
        with (output/'observations.log').open('w') as log:
            subprocess.run([str(root/'.venv/bin/python'), '-m', 'exercise_agent.smplx_observations',
                '--root', str(root), '--session', sid, '--output', str(output)], cwd=root,
                stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800,
                env={**os.environ, 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'})
    stages['observations'] = time.monotonic()-started
    data = dict(np.load(output/'observations.npz', allow_pickle=False))
    selected = data['set'] == replay_set()
    if not np.any(selected):
        raise ValueError(f'No joint observations are available for set {replay_set()}.')
    data = {key: values[selected] for key, values in data.items()}
    observations = json.loads((output/'observations.json').read_text())
    cal = json.loads((output/'calibration.json').read_text())
    calibration = cal['data']
    profile_path = replay_folder(root, sid)/'profile.json'
    if not profile_path.exists():
        profile_path = root/'data/avatars/profile.json'
    profile = json.loads(profile_path.read_text()) if profile_path.exists() else {'height_cm': 170}
    sys.path.insert(0, str(root/'vendor'))
    sys.path.insert(0, str(root/'vendor/MotionBERT'))
    os.environ['SMPLFITTER_ADULT_ONLY'] = '1'
    from smplfitter.pt import BodyModel
    from lib.model.DSTformer import DSTformer
    mark = time.monotonic()
    body = BodyModel('smplx', 'neutral', model_root=str(root/'models/smplx'), num_betas=10).eval()
    body.requires_grad_(False)
    marker_body = BodyModel('smplx', 'neutral', model_root=str(root/'models/smplx'), num_betas=10,
                            vertex_subset=np.array(MARKERS)).eval()
    marker_body.requires_grad_(False)
    slimming = float(np.clip(profile.get('appearance', {}).get('waist_slimming', 0), 0, .15))
    if slimming:
        with torch.no_grad():
            center = body.J_template[3]
            weight = torch.exp(-((body.v_template[:, 1]-center[1])/.17).square())
            weight *= body.weights[:, [0, 3, 6, 9]].sum(1)
            for axis in (0, 2):
                body.v_template[:, axis] -= (body.v_template[:, axis]-center[axis])*weight*slimming
    lift = DSTformer(dim_in=3, dim_out=3, dim_feat=256, dim_rep=512, depth=5, num_heads=8, maxlen=243).eval()
    ckpt = torch.load(root/'models/motionbert/pose3d_lite.bin', map_location='cpu', weights_only=True)
    lift.load_state_dict({k.removeprefix('module.'): v for k, v in ckpt['model_pos'].items()}, strict=True)
    lift.requires_grad_(False)
    with torch.inference_mode():
        neutral = body(pose_rotvecs=torch.zeros(1, 55, 3), shape_betas=torch.zeros(1, 10))['vertices'][0].numpy()
    scale = profile.get('height_cm', 170)/100/np.ptp(neutral[:, 1])
    stages['models'] = time.monotonic()-mark
    groups = group_indices(data)
    if not groups:
        raise ValueError('Too few consecutive workout observations.')
    all_poses, all_trans, all_times, all_sets, all_groups, all_source, all_masks, fit_errors = [], [], [], [], [], [], [], []
    mark = time.monotonic()
    for group, ids in enumerate(groups):
        status(45+int(35*group/len(groups)), f'Fitting the body to joint and stereo observations: {group+1}/{len(groups)}')
        poses, trans, errors, stereo = fit_segment(marker_body, lift, data, ids, calibration, scale, torch)
        t = data['t'][ids]
        display = np.linspace(t[0], t[-1], int(round((t[-1]-t[0])*25))+1)
        near = abs(display[:, None]-t).argmin(1)
        direct = abs(display-t[near]) <= 1/50
        all_poses.append(resample_rotations(poses, t, display))
        all_trans.append(np.stack([np.interp(display, t, trans[:, k]) for k in range(3)], 1))
        all_times.append(display)
        all_sets.extend([int(data['set'][ids[0]])]*len(display))
        all_groups.extend([group]*len(display))
        all_source.extend(ids[near])
        all_masks.append(stereo[near]&direct[:, None])
        fit_errors.append(errors[near])
    stages['motion_and_fit'] = time.monotonic()-mark
    poses, trans, times = np.concatenate(all_poses), np.concatenate(all_trans), np.concatenate(all_times)
    source = np.asarray(all_source)
    masks = np.concatenate(all_masks)
    errors = np.concatenate(fit_errors)
    status(86, 'Building the body model and linking movements…')
    mark = time.monotonic()
    vertices, joints = [], []
    with torch.inference_mode():
        for start in range(0, len(times), 24):
            result = body(pose_rotvecs=torch.tensor(poses[start:start+24], dtype=torch.float32), shape_betas=torch.zeros(len(poses[start:start+24]), 10))
            vertices.append(result['vertices'].numpy()*scale+trans[start:start+24, None])
            joints.append(result['joints'].numpy()*scale+trans[start:start+24, None])
    vertices, joints = np.concatenate(vertices), np.concatenate(joints)
    if not all(np.isfinite(x).all() for x in (vertices, joints, poses, trans, errors)):
        raise ValueError('The replay contained invalid data and was not saved.')
    floor = None
    if cal['identifier'] and observations.get('floor_id'):
        from .ground import load_floor
        path = root/'data/poses/floors'/f"{identifier(observations['floor_id'])}.json"
        floor = load_floor(path, cal['identifier'])
    ground = np.zeros(len(times), bool)
    if floor:
        basis = np.array(floor['camera_to_world']).T
        offset = np.median(joints[:, 0]@basis, axis=0)
        offset[1] = -floor['offset_m']
        # Reject a plane that conflicts with the reconstructed feet.
        height = np.quantile((vertices@basis)[:, :, 1], .002, axis=1)+floor['offset_m']
        if abs(np.median(height)) > .10:
            floor = None
        else:
            ground = masks.sum(1) >= 3
    if not floor:
        axis = joints[:, 12]-joints[:, [7, 8]].mean(1)
        extension = np.linalg.norm(axis, axis=1)
        up = np.median(axis[extension >= np.quantile(extension, .8)], axis=0)
        up /= np.linalg.norm(up)
        right = np.array([1., 0, 0])-up[0]*up
        right /= np.linalg.norm(right)
        basis = np.stack([right, up, np.cross(right, up)], 1)
        offset = np.median(joints[:, 0]@basis, axis=0)
        offset[1] = np.median(np.quantile((vertices@basis)[:, :, 1], .002, axis=1))
    displayed = (vertices@basis-offset).astype(np.float32)
    if calibration:
        k, d = np.array(calibration['K0']), np.array(calibration['D0'])
    else:
        width, height = data['size'][0]
        k, d = np.array([[max(width, height), 0, width/2], [0, max(width, height), height/2], [0, 0, 1.]]), np.zeros(5)
    image_vertices = np.empty((*vertices.shape[:2], 2), np.float32)
    for start in range(0, len(vertices), 24):
        chunk = vertices[start:start+24]
        image_vertices[start:start+24] = cv2.projectPoints(chunk.reshape(-1, 3), np.zeros(3), np.zeros(3), k, d)[0].reshape(len(chunk), -1, 2)
    projected = np.zeros((len(times), 17, 2), np.float32)
    projected[:, BODY] = cv2.projectPoints(joints[:, SMPL].reshape(-1, 3), np.zeros(3), np.zeros(3), k, d)[0].reshape(-1, 12, 2)
    reliable = ((data['scores'][source, 0, 5:17] > .55).sum(1) >= 8)&(np.median(errors, axis=1) < 25)
    stages['mesh_and_projection'] = time.monotonic()-mark
    summary = json.loads((root/'data/sessions'/f'{sid}.json').read_text())
    events = [event for event in summary.get('events', []) if event.get('set', 1) == replay_set()]
    metadata = dict(state='ready', message='The SMPL-X replay is ready.', backend='board_smplx_stereo',
        model='SMPL-X', inference_device='Rubik Pi', pc_inference_used=False, frames=len(times), times=times.tolist(),
        sets=all_sets, segments=all_groups, reliable=reliable.tolist(), events=events, source_session=sid,
        source_frames=len(data['t']), display_fps=25, replay_file='replay-board-smplx.npz',
        stereo_fit_landmarks=masks.sum(1).tolist(), ground_supported=ground.tolist(),
        stereo_summary=dict(direct_source_frames=observations['direct_stereo_frames'],
            direct_joint_constraints=observations['direct_joint_constraints'], hands_measured=False),
        profile=dict(height_cm=profile.get('height_cm', 170), personalized=False),
        visual_tracking=observations, image_comparison=True, image_projection='calibrated_perspective' if calibration else 'estimated_perspective',
        calibration_id=cal['identifier'], floor_id=floor['id'] if floor else None,
        note='The board analyzed joints and movement in both views. Only joints that passed stereo checks were used for depth correction. Hidden joints, fingers and body shape are estimated. Facial appearance and clothing are not reconstructed.',
        style_note='The replay uses the measured floor.' if floor else 'Floor height and orientation were estimated from the pose.',
        mean_observed_error_px=float(errors.mean()), stage_seconds=stages)
    status(97, 'Saving the finished replay…')
    mark = time.monotonic()
    np.savez(output/'replay-board-smplx.tmp.npz', vertices=displayed.astype(np.float16), faces=body.faces.astype(np.int32),
        times=times, reliable=reliable, vertex_material=material(body), pose_rotvecs=poses.astype(np.float32),
        trans=trans.astype(np.float32), body_scale=np.array(scale), camera_joints=joints.astype(np.float32),
        stereo_fit_mask=masks, ground_supported=ground, image_vertices=image_vertices.astype(np.float16),
        image_coco_joints=projected, image_observed=data['points'][source, 0, :17],
        image_scores=data['scores'][source, 0, :17], image_errors=np.linalg.norm(projected-data['points'][source, 0, :17], axis=-1),
        image_observation_times=data['t'][source], presentation_rotation=basis, presentation_offset=offset)
    (output/'replay-board-smplx.tmp.npz').replace(output/'replay-board-smplx.npz')
    stages['save'] = time.monotonic()-mark
    metadata['processing_seconds'] = round(time.monotonic()-started, 2)
    metadata['observations_reused'] = reuse_observations
    atomic_json(output/'status.json', metadata)
    print(json.dumps(dict(processing_seconds=metadata['processing_seconds'], stage_seconds=stages,
        observed_error_px=metadata['mean_observed_error_px'], stereo=metadata['stereo_summary'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--session', required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--reuse-observations', action='store_true')
    args = parser.parse_args()
    run(args.root, identifier(args.session), args.output, args.reuse_observations)
