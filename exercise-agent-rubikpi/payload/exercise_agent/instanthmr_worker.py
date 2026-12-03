"""Generate a board-only MHR replay from the saved camera frames."""
import argparse
import json
import os
import resource
import time
from pathlib import Path
from .avatar import replay_folder, replay_set
import cv2
import numpy as np
from .avatar import atomic_json, identifier, load_pose_rows
from .replay_capture import ImageArchive
from .smplx_observations import calibration_for_session

COCO = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14])
MODEL_FILES = ('medium-backbone-w8a16.bin', 'medium-fit-head-selective-int8.onnx', 'mhr-body.onnx',
               'contact-landmarks.npz', 'appearance-masks.npz')
BACKEND = 'board_instanthmr'
VERSION = 7


def smooth(values):
    padded = np.pad(values, ((1, 1), (0, 0)), mode='edge')
    return (.25*padded[:-2]+.5*padded[1:-1]+.25*padded[2:]).astype(np.float32)


def resample(data, fps=25):
    params, shape, trans = (data[k].copy() for k in ('mhr_params', 'shape_params', 'cam_trans'))
    t = data['t']
    discontinuity = np.diff(data.get('sample_index',data['archive_index'])) != 1
    if 'source_group' in data:
        discontinuity |= np.diff(data['source_group']) != 0
    cuts = np.r_[0, np.flatnonzero((np.diff(data['set']) != 0) | (np.diff(data['epoch']) != 0)
        | (np.diff(t) <= 0) | (np.diff(t) > .2) | discontinuity)+1, len(t)]
    shape[:] = np.median(shape, axis=0)
    params[:, 130:] = np.median(params[:, 130:], axis=0)
    times, poses, translations, near, segments = [], [], [], [], []
    for group, (left, right) in enumerate(zip(cuts[:-1], cuts[1:])):
        source = t[left:right]
        params[left:right, 3:130] = smooth(np.unwrap(params[left:right, 3:130], axis=0))
        trans[left:right] = smooth(trans[left:right])
        target = np.linspace(source[0], source[-1], max(1, round((source[-1]-source[0])*fps)+1))
        times.extend(target)
        poses.extend(np.stack([np.interp(target, source, col) for col in params[left:right].T], 1))
        translations.extend(np.stack([np.interp(target, source, col) for col in trans[left:right].T], 1))
        near.extend(left+abs(target[:, None]-source).argmin(1))
        segments.extend([group]*len(target))
    return (np.array(times), np.array(poses, np.float32), shape[:1],
            np.array(translations, np.float32), np.array(near), segments)


def camera_setup(calibration, size):
    width, height = size
    if calibration:
        if list(size) != calibration['image_size']:
            raise ValueError('The recorded frame size does not match the camera calibration.')
        k, d = np.asarray(calibration['K0'], float), np.asarray(calibration['D0'], float)
        focal = float((k[0, 0]+k[1, 1])/2)
    else:
        focal = float(1.05*np.hypot(width, height))
        k, d = np.array([[focal, 0, width/2], [0, focal, height/2], [0, 0, 1.]]), np.zeros(5)
    virtual = np.array([[focal, 0, width/2], [0, focal, height/2], [0, 0, 1.]])
    maps = cv2.initUndistortRectifyMap(k, d, None, virtual, (width, height), cv2.CV_32FC1)
    # Convert once, using the same interpolation table as the float-map path.
    maps = cv2.convertMaps(*maps, cv2.CV_16SC2)
    return k, d, focal, maps


def presentation(joints, vertices):
    axis = joints[:, [5, 6]].mean(1)-joints[:, [13, 14]].mean(1)
    length = np.linalg.norm(axis, axis=1)
    up = np.median(axis[length >= np.quantile(length, .8)], axis=0)
    up /= max(float(np.linalg.norm(up)), 1e-6)
    if -up[1] < .7:
        up = np.array([0., -1., 0.])
    right = np.array([1., 0, 0])-up[0]*up
    right /= np.linalg.norm(right)
    basis = np.stack([right, up, np.cross(right, up)], 1)
    offset = np.median(joints[:, [9, 10]].mean(1)@basis, axis=0)
    floor = []
    for part in np.array_split(vertices, max(1, len(vertices)//24)):
        floor.extend(np.quantile((part.astype(np.float32)@basis)[:, :, 1], .002, axis=1))
    offset[1] = np.median(floor)
    return basis, offset


def mesh_sequence(root, body, params, trans, shape, scale, profile, contact, k, d, status, accelerated=True):
    from .instanthmr_geometry import appearance_weights, slim_torso
    neutral = params[:1].copy()
    neutral[:, :130] = 0
    nj, nv = body.run(['joints_3d', 'vertices'], {'mhr_params': neutral, 'shape_params': shape})
    amount = float(np.clip(profile.get('appearance', {}).get('waist_slimming', 0), 0, .15))
    with np.load(Path(root)/'models/instanthmr/appearance-masks.npz') as masks:
        weights = appearance_weights(nv[0], nj[0], masks['torso_mass'])
    vertices = np.empty((len(params), nv.shape[1], 3), np.float16)
    joints = np.empty((len(params), 70, 3), np.float32)
    projected = np.empty((*vertices.shape[:2], 2), np.float16)
    accelerator=None
    body.mesh_backend='ORT CPU FP32'
    if accelerated and (Path(root)/'models/instanthmr/mesh-constants.npz').exists():
        try:
            from .mesh_acceleration import CachedMesh
            accelerator=CachedMesh(root)
            check_j,check_v=accelerator.evaluate(neutral,shape)
            if max(abs(check_j-nj).max(),abs(check_v-nv).max())>1e-4:
                raise ValueError('GPU mesh differs from the reference body')
            body.mesh_backend=accelerator.gpu.name+' OpenCL FP32'
        except Exception as error:
            import logging
            logging.getLogger(__name__).warning('GPU mesh unavailable: %s',error)
            if accelerator:accelerator.close()
            accelerator=None
    try:
        batch=16 if accelerator else 1
        for start in range(0,len(params),batch):
            end=min(len(params),start+batch)
            j,v=accelerator.evaluate(params[start:end],shape) if accelerator else body.run(
                ['joints_3d','vertices'],{'mhr_params':params[start:end],'shape_params':shape})
            for local,i in enumerate(range(start,end)):
                joints[i]=j[local]*scale+trans[i]
                camera_v=slim_torso(v[local]*scale+trans[i],joints[i],weights,amount)
                vertices[i]=camera_v
                projected[i]=project_vertices(camera_v,k,d) if accelerated else cv2.projectPoints(
                    camera_v,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)
            if start% (batch*4)==0:
                status(round(84+10*end/len(params)),'Applying body measurements and foot contact corrections…')
    finally:
        if accelerator:accelerator.close()
    if contact:
        floor = contact['floor']
        n = np.array(floor['normal'])
        right = np.array([1., 0, 0])-n*n[0]
        right /= np.linalg.norm(right)
        basis = np.stack((right, n, np.cross(right, n)), 1)
        offset = np.median(joints[:, [9, 10]].mean(1)@basis, axis=0)
        offset[1] = -floor['offset_m']
    else:
        basis, offset = presentation(joints, vertices)
    for start in range(0, len(params), 24):
        vertices[start:start+24] = vertices[start:start+24].astype(np.float32)@basis-offset
    return vertices, joints, projected, basis, offset


def project_vertices(vertices,k,d):
    distortion=np.asarray(d).reshape(-1)
    if len(distortion) not in (4,5,8):
        return cv2.projectPoints(vertices,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)
    coeff=np.zeros(8);coeff[:len(distortion)]=distortion
    x,y=(vertices[:,:2].astype(np.float64)/vertices[:,2:]).T
    r2=x*x+y*y;r4=r2*r2;r6=r4*r2
    radial=(1+coeff[0]*r2+coeff[1]*r4+coeff[4]*r6)/(1+coeff[5]*r2+coeff[6]*r4+coeff[7]*r6)
    u=x*radial+2*coeff[2]*x*y+coeff[3]*(r2+2*x*x)
    v=y*radial+coeff[2]*(r2+2*y*y)+2*coeff[3]*x*y
    return np.stack((k[0,0]*u+k[0,2],k[1,1]*v+k[1,2]),-1)


def contact_metadata(metadata, contact, profile):
    count = metadata['frames']
    amount = float(np.clip(profile.get('appearance', {}).get('waist_slimming', 0), 0, .15))
    metadata['appearance'] = dict(waist_slimming=amount, mode='cosmetic_torso_only', joint_angles_unchanged=True)
    metadata['contact_version'] = VERSION
    if contact:
        floor = contact['floor']
        background = floor['mode'] == 'stereo_background_plane' and floor.get('quality_passed')
        floor_depth = background or floor.get('height_source') == 'stereo_foot_observations'
        metadata.update(floor_id=floor.get('id'), floor_mode=floor['mode'],
            ground_supported=[bool(floor['measured'])]*count,
            contact_supported=(contact['weights'] > .5).tolist(),
            contact_summary={k: v for k, v in contact.items() if k != 'weights'})
        metadata['stereo_floor_used'] = floor_depth
        metadata['stereo_depth_used'] = bool(floor_depth or contact.get('stereo_feet_used'))
        feet_depth = bool(contact.get('stereo_feet_used'))
        metadata['stereo_feet_used'] = feet_depth
        metadata['stereo_depth_scope'] = 'stationary_feet' if feet_depth else 'floor_only' if floor_depth else 'none'
        metadata['note'] = 'This replay estimates body and hand poses from the footage. '+('Stereo observations refine the position and direction of stationary feet. ' if feet_depth else
            'Stereo foot observations were used to estimate floor height. ' if floor_depth else '')+'Hidden joints and fingers may differ from their actual positions.'
        metadata['style_note'] = ('The floor was estimated from stereo floor points in this workout.' if background else
            'The replay uses the measured floor.' if floor['measured'] else
            'The floor was estimated from an earlier floor reference and foot observations from this workout.' if floor['mode'] == 'historical_prior_refined' else
            'The floor was estimated from foot positions in this workout.')+' Foot contact was adjusted while the feet were stationary. The displayed body shape was slightly slimmed.'
    return metadata


def stereo_metadata(metadata, stereo):
    metadata['stereo_body_summary'] = stereo
    if stereo.get('used'):
        metadata.update(stereo_depth_used=True, stereo_body_used=True,
            stereo_body_supported=stereo.get('corrected_frames', []),
            stereo_depth_scope='observed_body_and_stationary_feet' if metadata.get('stereo_feet_used') else 'observed_body',
            stereo_summary=dict(direct_source_frames=stereo['fit_frames'],
                direct_joint_constraints=stereo['depth_observations'], hands_measured=False))
        metadata['note'] = ('The pose was refined using both views and reliable stereo depth observations of body joints. '
            'Hands are fitted to features in both views. Hidden joints and fingers may differ from their actual positions.')
    else:
        metadata['stereo_body_used'] = False
    return metadata


def run(root, sid, output_override=None, optimized=True, fresh_inputs=False, speed_profile='balanced'):
    root = Path(root).resolve()
    output = Path(output_override) if output_override is not None else replay_folder(root, sid)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    fast_observations = speed_profile in ('balanced','observations')
    fast_inference = speed_profile in ('balanced','inference')
    fast_fit = speed_profile in ('balanced','fitting')
    def status(progress, message):
        atomic_json(output/'status.json', dict(state='processing', progress=progress, message=message,
            backend=BACKEND, elapsed_seconds=round(time.monotonic()-started)))
    if hasattr(os, 'sched_getaffinity') and {4, 5, 6, 7} <= os.sched_getaffinity(0):
        os.sched_setaffinity(0, {4, 5, 6, 7})
    cv2.setNumThreads(1 if optimized else 2)
    status(1, 'Preparing the footage and replay model on the board…')
    archive = ImageArchive(root, sid, set_number=replay_set())
    entries = archive.entries[0]
    if not entries:
        raise ValueError(f'No original footage was saved for set {replay_set()}.')
    from .replay_memory import required_mib, wait_for_room
    memory = wait_for_room(required_mib(entries))
    from .instanthmr_runtime import BoardModel
    from .npu import NPUDetector
    rows = load_pose_rows(root, sid)
    cal, cid = calibration_for_session(root, sid, rows)
    size = entries[0]['size']
    k, d, focal, maps = camera_setup(cal, size)
    profile_path = output/'profile.json'
    if not profile_path.exists():
        profile_path = root/'data/avatars/profile.json'
    profile = json.loads(profile_path.read_text()) if profile_path.exists() else {'height_cm': 170}
    height = float(profile.get('height_cm', 170))/100
    if not 1 <= height <= 2.2:
        raise ValueError('Check the saved height.')
    from .instanthmr_geometry import ensure_stereo_observations
    status(3, 'Preparing joint and depth data from both recorded views…')
    observation_stage = ensure_stereo_observations(root, sid, cal, cid, archive,
        force=fresh_inputs,fast=fast_observations)
    initialization_started = time.monotonic()
    detector = NPUDetector(root)
    model = None
    records = []
    detector_calls, skipped = 0, 0
    stages = {'resource_wait': memory['seconds'], 'stereo_observations': observation_stage['seconds']}
    try:
        if optimized and hasattr(os,'sched_setaffinity'):
            os.sched_setaffinity(0,{5,6,7})
        model = BoardModel(root, focal,threads=3 if optimized else 4)
        stages['initialization'] = time.monotonic()-initialization_started
        mark = time.monotonic()
        from .replay_pipeline import predictions, serial_predictions
        stats=dict(detector_calls=0,skipped=0)
        iterator=predictions if optimized else serial_predictions
        from .replay_speed import inference_entries
        selected_entries=inference_entries(entries,10 if fast_inference else None)
        for index,entry,prediction in iterator(archive,selected_entries,maps,detector,model,focal,size,stats):
            values = {name: prediction[name][0] for name in ('mhr_params', 'shape_params', 'cam_trans')}
            if not all(np.isfinite(value).all() for value in values.values()):
                raise ValueError('The model returned an invalid pose.')
            records.append(dict(t=entry['t'], set=entry['set'], epoch=entry['epoch'],
                sequence=entry['sequence'], at=entry['at'], archive_index=entry['source_index'],
                sample_index=index,source_group=entry['source_group'],**values))
            if index % 20 == 0:
                status(round(5+60*(index+1)/len(selected_entries)), f'Reconstructing poses with the new model: {index+1}/{len(selected_entries)} frames')
        if len(records) < 2:
            raise ValueError('Too little continuous footage of a single person.')
        stages['image_inference'] = time.monotonic()-mark
        model.release_image_network()
        detector.close()
        detector = None
        del maps
        if optimized and hasattr(os,'sched_setaffinity'):
            os.sched_setaffinity(0,{4,5,6,7})
        detector_calls,skipped=stats['detector_calls'],stats['skipped']
        data = {name: np.array([record[name] for record in records]) for name in records[0]}
        np.savez(output/'inference.npz',**data)
        status(68, 'Fitting a consistent body shape and linking movements…')
        mark = time.monotonic()
        times, params, shape, trans, near, groups = resample(data)
        neutral = params[:1].copy()
        neutral[:, :130] = 0
        _, neutral_v = model.body.run(['joints_3d', 'vertices'], {'mhr_params': neutral, 'shape_params': shape})
        scale = height/float(np.ptp(neutral_v[0, :, 1]))
        from .instanthmr_geometry import refine_motion
        summary = json.loads((root/'data/sessions'/f'{sid}.json').read_text())
        enabled = summary.get('counter', {}).get('rules', {}).get('exercise') == 'squat'
        status(70, 'Refining the pose against the floor and depth from both views…')
        params, camera_trans, contact, stereo = refine_motion(root, sid, params, trans*scale, shape, scale,
            times, groups, data['set'][near], rows, cal, cid, enabled, float(neutral_v[0, :, 1].max()),output,fast_fit)
        stages['contact_fit'] = contact['processing_seconds'] if contact else 0.
        stages['stereo_body_fit'] = stereo.get('processing_seconds', 0.)
        status(83, 'Checking the floor and foot contact in this recording…')
        from .instanthmr_geometry import refine_ground_motion
        params, camera_trans, contact, ground = refine_ground_motion(root,sid,params,camera_trans,shape,scale,
            times,groups,data['set'][near],rows,cal,cid,contact,float(neutral_v[0,:,1].max()),output,
            reuse=not fresh_inputs,fast=fast_fit)
        trans = camera_trans/scale
        stages['floor_estimation'] = ground['seconds']
        stages['final_ground_fit'] = ground['fit_seconds']
        mark = time.monotonic()
        vertices, joints, projected, basis, offset = mesh_sequence(root, model.body, params, camera_trans,
            shape, scale, profile, contact, k, d, status,accelerated=optimized)
        image_joints = cv2.projectPoints(joints[:, COCO].reshape(-1, 3), np.zeros(3), np.zeros(3), k, d)[0].reshape(-1, 17, 2)
        observed, scores, observation_times = np.zeros_like(image_joints), np.zeros((len(times), 17)), np.zeros(len(times))
        lookup = {(r.get('at'), r.get('camera_sequence')): r for r in rows}
        for i, source in enumerate(near):
            row = lookup.get((float(data['at'][source]), int(data['sequence'][source])))
            if row and row.get('set') == int(data['set'][source]):
                observed[i], scores[i], observation_times[i] = row['points'], row['scores'], row['t']
        errors = np.linalg.norm(image_joints-observed, axis=-1)
        supported = (scores[:, 5:] > .55) & (errors[:, 5:] < 25)
        reliable = supported.sum(1) >= 6
        stages['temporal_mesh_projection'] = time.monotonic()-mark
        if not all(np.isfinite(x).all() for x in (vertices, projected, joints, params)):
            raise ValueError('The replay contains invalid coordinates.')
        summary = json.loads((root/'data/sessions'/f'{sid}.json').read_text())
        status(95, 'Saving the finished replay…')
        mark = time.monotonic()
        filename = f'replay-instanthmr-v{VERSION}.npz'
        temporary = output/f'replay-instanthmr-v{VERSION}.tmp.npz'
        np.savez(temporary, vertices=vertices, faces=model.faces, times=times,
            reliable=reliable, camera_joints=joints, mhr_params=params, shape_params=shape,
            cam_trans=trans*scale, body_scale=np.array(scale), image_vertices=projected,
            image_coco_joints=image_joints, image_observed=observed, image_scores=scores,
            image_errors=errors, image_observation_times=observation_times,
            presentation_rotation=basis, presentation_offset=offset)
        temporary.replace(output/filename)
        stages['save'] = time.monotonic()-mark
        metadata = dict(state='ready', message='The new model has finished generating your replay.', backend=BACKEND,
            backend_version=VERSION, model='InstantHMR medium + MHR', inference_device='Rubik Pi',
            pc_inference_used=False, frames=len(times), times=times.tolist(), sets=data['set'][near].tolist(),
            segments=groups, reliable=reliable.tolist(), events=[event for event in summary.get('events', []) if event.get('set', 1) == replay_set()], source_session=sid,
            source_frames=len(records), skipped_source_frames=skipped, display_fps=25, replay_file=filename,
            stereo_depth_used=False, stereo_summary=dict(direct_source_frames=0, direct_joint_constraints=0,
                hands_measured=False), ground_supported=[False]*len(times), floor_id=None, calibration_id=cid,
            image_comparison=True, image_projection='calibrated_perspective' if cal else 'estimated_perspective',
            profile=dict(height_cm=profile.get('height_cm', 170), personalized=False),
            visual_tracking=dict(archive_frames=[len(x) for x in archive.entries]),
            provider='QNN HTP v68 backbone + ORT CPU selective INT8 head + '+model.body.mesh_backend, detector_calls=detector_calls,
            note='The replay estimates body and hand poses from the footage without stereo depth correction. Hidden joints and fingers may differ from their actual positions.',
            style_note='The avatar uses your saved height and a body shape estimated from the footage. Floor height and orientation are also estimates.',
            stage_seconds=stages, processing_seconds=round(time.monotonic()-started, 2),
            max_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        metadata = contact_metadata(metadata, contact, profile)
        metadata = stereo_metadata(metadata, stereo)
        metadata['stereo_observations'] = observation_stage
        metadata['ground_refinement'] = ground
        metadata['memory_preparation'] = memory
        metadata['processing_scope'] = 'complete_replay_from_recorded_images'
        metadata['speed_profile'] = dict(name=speed_profile,adaptive_observations=fast_observations,
            inference_fps=10 if fast_inference else None,adaptive_fitting=fast_fit,
            original_frames=len(entries),inferred_frames=len(records))
        metadata['acceleration']=dict(pipelined_npu_cpu=optimized,mesh=model.body.mesh_backend,
            inference_cpu_cores=[5,6,7] if optimized else [4,5,6,7],input_cpu_core=4 if optimized else None,
            additional_quantization=True,head_precision='selective_dynamic_int8',
            head_float_outputs=True,backbone_precision='w8a16')
        metadata['acceleration'].update(fixed_shape_reuse=True, contact_vertex_subset=True,
            fitting_cpu_threads=2, shared_fit_worker=bool(stereo.get('shared_worker')), refinement_version=2)
        atomic_json(output/'status.json', metadata)
        print(json.dumps(dict(processing_seconds=metadata['processing_seconds'], stages=stages,
            frames=len(times), source_frames=len(records), reliable_frames=int(reliable.sum()))), flush=True)
    finally:
        if detector is not None:
            detector.close()
        if model is not None:
            model.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--session', required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--reference', action='store_true')
    parser.add_argument('--fresh-inputs', action='store_true')
    parser.add_argument('--speed-profile',choices=('balanced','reference','observations','inference','fitting'),default='balanced')
    args = parser.parse_args()
    run(args.root, identifier(args.session),args.output,not args.reference,args.fresh_inputs,args.speed_profile)
