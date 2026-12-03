"""Offline CPU reconstruction. Run only with .avatar-venv on Rubik Pi."""
import argparse, json, os, resource, sys, time
from pathlib import Path
from .avatar import replay_folder, replay_set
import numpy as np
from .avatar import atomic_json

H_NAMES=['root','r_upleg','r_lowleg','r_foot','l_upleg','l_lowleg','l_foot',
         'c_spine1','c_neck','c_head','c_head_null','l_uparm','l_lowarm','l_wrist','r_uparm','r_lowarm','r_wrist']
PARENTS=[-1,0,1,2,0,4,5,0,7,8,9,8,11,12,8,14,15]


def coco_to_h36m(p,s):
    x=np.concatenate((p,s[...,None]),axis=-1)
    y=np.zeros((*x.shape[:-2],17,3),dtype=np.float32)
    for a,b in {1:12,2:14,3:16,4:11,5:13,6:15,9:0,11:5,12:7,13:9,14:6,15:8,16:10}.items():y[...,a,:]=x[...,b,:]
    y[...,0,:]=(x[...,11,:]+x[...,12,:])/2
    y[...,8,:]=(x[...,5,:]+x[...,6,:])/2
    y[...,7,:]=(y[...,0,:]+y[...,8,:])/2
    y[...,10,:]=(x[...,3,:]+x[...,4,:])/2
    # COCO has no crown marker: use an explicit low-confidence head estimate.
    y[...,10,:2]=y[...,9,:2]+.5*(y[...,9,:2]-y[...,8,:2]);y[...,10,2]=.2
    return y


def segments(rows):
    """Do not bridge tracking loss, rest intervals, set boundaries or camera resize."""
    groups=[];current=[]
    for r in rows:
        p=np.asarray(r['points']);s=np.asarray(r['scores'])
        if p.shape!=(17,2) or s.shape!=(17,) or not np.isfinite(p).all() or not np.isfinite(s).all():continue
        if np.mean(s[5:])<.35:
            if current:groups.append(current);current=[]
            continue
        if current and (r['t']-current[-1]['t']>.7 or r['t']<=current[-1]['t'] or r['set']!=current[-1]['set'] or r['size']!=current[-1]['size']):
            groups.append(current);current=[]
        current.append(r)
    if current:groups.append(current)
    return [g for g in groups if len(g)>=3 and g[-1]['t']-g[0]['t']>=.2]


def normalized_segment(rows):
    t=np.array([r['t'] for r in rows])
    # Legacy files keep their sampling; new files preserve every measured timestamp.
    grid=t.copy() if all(r.get('schema_version',1)>=2 for r in rows) else np.arange(t[0],t[-1]+.001,.2)
    p=np.array([r['points'] for r in rows]);s=np.array([r['scores'] for r in rows])
    width,height=rows[0]['size']
    clipped=((p[:,: ,0]<width*.015)|(p[:,:,0]>width*.985)|(p[:,:,1]<height*.015)|(p[:,:,1]>height*.985))
    s=np.where(clipped,0,s)
    h=coco_to_h36m(p,s);out=np.empty((len(grid),17,3),np.float32)
    for j in range(17):
        for c in range(3):out[:,j,c]=np.interp(grid,t,h[:,j,c])
    w,ht=rows[0]['size'];out[:,:,:2]=(out[:,:,:2]-[w/2,ht/2])/(min(w,ht)/2)
    return grid,out


def skeleton(model,params):
    import torch
    c=model.character_torch
    return c.joint_parameters_to_skeleton_state(c.model_parameters_to_joint_parameters(
        torch.cat((params,torch.zeros((len(params),117),dtype=params.dtype)),1)))[:,:,:3]


def body_profile(model,profile):
    from .body_fit import fit_body
    return fit_body(model,profile)


def retarget(model,pred,motion,base,exercise,identity=None,stereo=None,stereo_weight=None):
    import torch
    ids=[model.character_torch.skeleton.joint_names.index(n) for n in H_NAMES]
    with torch.no_grad():rest=skeleton(model,base)[0,ids].numpy()
    pred=pred.copy()*np.array([1,-1,-1],np.float32)
    target=np.zeros_like(pred)
    for j,parent in enumerate(PARENTS):
        if parent<0:continue
        vec=pred[:,j]-pred[:,parent];length=np.linalg.norm(rest[j]-rest[parent])
        target[:,j]=target[:,parent]+vec/np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-6)*length
    stereo_mask=np.zeros(target.shape[:2],bool)
    if stereo is not None:
        from .stereo_retarget import fuse_target
        target,stereo_mask=fuse_target(target,stereo,stereo_weight)
    # Initialize world orientation from torso; avoids a front-facing local minimum for side views/push-ups.
    init=np.zeros((len(pred),3),np.float32)
    selected=[1,4,11,14]
    a=rest[selected]-rest[selected].mean(0)
    for i in range(len(pred)):
        b=target[i,selected]-target[i,selected].mean(0)
        u,_,vt=np.linalg.svd(a.T@b);r=vt.T@u.T
        if np.linalg.det(r)<0:vt[-1]*=-1;r=vt.T@u.T
        init[i]=[np.arctan2(r[2,1],r[2,2]),np.arcsin(np.clip(-r[2,0],-1,1)),np.arctan2(r[1,0],r[0,0])]
    active=[3,4,5,7,9,11,13,15,17]+list(range(30,54))+list(range(59,63))
    q=base.repeat(len(pred),1);q[:,3:6]=torch.from_numpy(init)
    # Slight positive bend provides a usable derivative at straight knees/elbows.
    for i in (36,46,53,62):q[:,i]=.15
    values=q[:,active].clone().requires_grad_();opt=torch.optim.Adam([values],lr=.055)
    goal=torch.from_numpy(target)/100
    weights=torch.from_numpy(np.clip(motion[:,:,2],.1,1));weights[:,7]=.05;weights[:,8:11]=0
    stereo_mask=torch.from_numpy(stereo_mask)
    if stereo_weight is not None:
        weights=torch.where(stereo_mask,torch.as_tensor(stereo_weight)*3,weights)
    image_weights=torch.where(stereo_mask,weights*.08,weights)
    observed=torch.from_numpy(motion[:,:,:2]-motion[:,0:1,:2])
    limits=model.character_torch.parameter_limits
    lower=torch.full((204,),-float('inf'));upper=-lower
    for i,lo,hi in zip(limits.minmax_parameter_index.tolist(),limits.minmax_min.tolist(),limits.minmax_max.tolist()):
        if i<204:lower[i]=max(float(lower[i]),lo);upper[i]=min(float(upper[i]),hi)
    for _ in range(110):
        params=q.clone();params[:,active]=values
        all_joints=skeleton(model,params)/100
        joints=all_joints[:,ids];joints=joints-joints[:,:1]
        loss=((joints-goal).square().sum(-1)*weights).mean()+.00005*values[:,3:].square().mean()
        projected=joints[:,:,:2]*torch.tensor([1.,-1.])
        scale=(projected*observed*weights[:,:,None]).sum((1,2))/((projected.square()*weights[:,:,None]).sum((1,2))+.000001)
        loss+=.6*((projected*scale[:,None,None]-observed).square().sum(-1)*image_weights).mean()
        # Straight legs do not constrain axial hip rotation from joint positions.
        for hip,knee in [(50,53),(59,62)]:
            straight=(1-params[:,knee].detach().abs()/.4).clamp(0,1)
            loss+=.005*(straight*(params[:,hip]-base[0,hip]).square()).mean()
        if len(values)>1:loss+=.0005*(values[1:]-values[:-1]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():values.copy_(torch.maximum(torch.minimum(values,upper[active]),lower[active]))
    params=q.clone();params[:,active]=values.detach()
    with torch.no_grad():
        verts,j=model(identity if identity is not None else torch.zeros(1,45),params,None)
        joints=j[:,ids,:3];error=torch.linalg.vector_norm((joints-joints[:,:1])/100-goal,dim=-1)[:,[1,2,3,4,5,6,11,12,13,14,15,16]].mean(1).numpy()
        projected=(joints-joints[:,:1])[:,:,:2]/100*torch.tensor([1.,-1.])
        scale=(projected*observed*weights[:,:,None]).sum((1,2))/((projected.square()*weights[:,:,None]).sum((1,2))+.000001)
        reprojection=torch.linalg.vector_norm(projected*scale[:,None,None]-observed,dim=-1)
        reprojection=((reprojection*weights).sum(1)/weights.sum(1)/torch.clamp(torch.linalg.vector_norm(observed,dim=-1).max(1).values,min=.1)).numpy()
        # Root-relative replay: center horizontal position and put the lowest foot on the floor.
        verts=verts.numpy()/100;joints=joints.numpy()/100
        verts[:,:,0]-=joints[:,0:1,0];verts[:,:,2]-=joints[:,0:1,2]
        verts[:,:,1]-=verts[:,:,1].min(1,keepdims=True)
    return verts,params.numpy(),error,reprojection


def run(root,sid):
    import torch
    from mhr import MHR
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    import cv2
    cv2.setNumThreads(2)
    os.nice(10)
    folder=replay_folder(root, sid);started=time.monotonic()
    timings={};stage_started=started
    def mark(name):
        nonlocal stage_started
        now=time.monotonic();timings[name]=round(now-stage_started,3);stage_started=now
    def status(progress,message):atomic_json(folder/'status.json',{'state':'processing','progress':progress,'message':message,'elapsed_seconds':round(time.monotonic()-started)})
    profile=json.loads((folder/'profile.json').read_text())
    model=MHR.from_files(root/'models/mhr/assets',device='cpu',lod=3,wants_pose_correctives=False)
    model.requires_grad_(False)
    base,identity,fit=body_profile(model,profile)
    atomic_json(folder/'body_fit.json',fit)
    with torch.no_grad():v,_=model(identity,base,None)
    stature=float((v[:,:,1].max()-v[:,:,1].min())/100)
    mark('model_and_body')
    if sid=='profile-preview':
        vv=v.numpy()/100;vv[:,:,1]-=vv[:,:,1].min();vv*=profile.get('height_cm',170)/100/stature
        preview=dict(vertices=vv.astype(np.float16),faces=model.faces.numpy(),times=np.array([0.]),reliable=np.array([True]),identity=identity.numpy(),parameters=base.numpy(),body_scale=np.array(profile.get('height_cm',170)/100/stature))
        from .avatar_appearance import apply_appearance
        preview,_=apply_appearance(model,preview,{},profile.get('appearance',{}))
        from .avatar_style import add_style
        preview,style=add_style(model,preview,{})
        np.savez_compressed(folder/'replay.tmp.npz',**preview)
        (folder/'replay.tmp.npz').replace(folder/'replay.npz')
        atomic_json(folder/'status.json',{'state':'ready','message':'Your avatar is ready.','frames':1,'times':[0.],
            'sets':[0],'segments':[0],'reliable':[True],'events':[],'style_note':style['style_note'],'render_style':style['render_style'],
            'profile':{'height_cm':profile.get('height_cm',170),'personalized':fit['personalized'],'fit':fit},
            'note':('Body shape is estimated from the front and side measurements. Clothing and perspective can affect the fit. The face and hair are generic. ' if fit['personalized'] else 'The default body shape is scaled to your height. ')+' '.join(fit['warnings']),
            'processing_seconds':round(time.monotonic()-started,2)})
        return
    from .avatar import load_pose_rows
    rows=load_pose_rows(root,sid)
    from .visual_tracks import enrich_rows
    rows,visual_tracking=enrich_rows(root,sid,rows,status)
    mark('image_analysis')
    groups=segments(rows)
    if not groups:raise ValueError('Too few consecutive joint observations.')
    summary=json.loads((root/'data/sessions'/f'{sid}.json').read_text())
    sys.path.insert(0,str(root/'vendor/MotionBERT'))
    from lib.model.DSTformer import DSTformer
    lift=DSTformer(dim_in=3,dim_out=3,dim_feat=256,dim_rep=512,depth=5,num_heads=8,maxlen=243)
    ckpt=torch.load(root/'models/motionbert/pose3d_lite.bin',map_location='cpu',weights_only=True)
    lift.load_state_dict({k.removeprefix('module.'):v for k,v in ckpt['model_pos'].items()},strict=True);lift.eval()
    vertices=[];times=[];reliable=[];errors=[];poses=[];sets=[];segment_ids=[];projection_errors=[];stereo_counts=[]
    camera_roots=[];ground_support=[];joint_errors=[];partial_counts=[];world_origin=None;calibration=None;floor=None;calibration_id=None
    from .stereo_fit import refine,ground_vertices
    from .ground import load_floor
    import hashlib
    calibration_ids={r.get('camera_calibration') for r in rows if r.get('camera_calibration')}
    floor_ids={r.get('stereo',{}).get('floor_id') for r in rows if r.get('stereo',{}).get('floor_id')}
    if len(calibration_ids)==1:
        calibration_id=next(iter(calibration_ids));path=root/'data/poses/calibrations'/f'{calibration_id}.json'
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()[:16]==calibration_id:
            calibration=json.loads(path.read_text())
            if len(floor_ids)==1:floor=load_floor(root/'data/poses/floors'/f'{next(iter(floor_ids))}.json',calibration_id)
    physical_scale=profile.get('height_cm',170)/100/stature
    from .stereo_retarget import constraints
    from .wholebody import detail_observations,contact_prior
    from .rig_details import DetailRig
    detail_rig=DetailRig(model,base,identity);detail_support=[]
    ids=[model.character_torch.skeleton.joint_names.index(n) for n in H_NAMES]
    total=sum(len(normalized_segment(g)[0]) for g in groups)
    mark('motion_model_setup')
    for gi,g in enumerate(groups):
        grid,motion=normalized_segment(g);detail_points,detail_scores=detail_observations(g,grid);contact=contact_prior(g,grid);previous=None
        stereo_body,stereo_weight,stereo_detail,stereo_detail_weight=constraints(g,grid,profile.get('height_cm',170)/100/stature)
        # Context on either side of every output chunk; do not cross tracking gaps.
        for start in range(0,len(grid),32):
            end=min(len(grid),start+32);lo=max(0,start-24);hi=min(len(grid),end+24)
            with torch.inference_mode():pred=lift(torch.from_numpy(motion[None,lo:hi]))[0,start-lo:end-lo].numpy()
            vv,pp,ee,pe=retarget(model,pred,motion[start:end],base,summary['counter']['rules']['exercise'],identity,
                               stereo_body[start:end],stereo_weight[start:end])
            stereo_counts.extend((stereo_weight[start:end]>.55).sum(1).tolist())
            with torch.no_grad():
                jj=skeleton(model,torch.from_numpy(pp))[:,ids]/100;jj=jj-jj[:,:1]
                projected=jj[:,:,:2]*torch.tensor([1.,-1.])
                observed=torch.from_numpy(motion[start:end,:,:2]-motion[start:end,0:1,:2])
                weight=torch.from_numpy(np.clip(motion[start:end,:,2],0,1));weight[:,7:11]=0
                scale=(projected*observed*weight[:,:,None]).sum((1,2))/((projected.square()*weight[:,:,None]).sum((1,2))+1e-6)
            params,support=detail_rig.fit(pp,detail_points[start:end],detail_scores[start:end],scale,grid[start:end],
                summary['counter']['rules']['exercise'],previous,contact=contact[start:end],
                stereo=stereo_detail[start:end],stereo_weight=stereo_detail_weight[start:end])
            pp=params.numpy();root_positions=np.zeros((len(pp),3),np.float32);ground_mask=np.zeros(len(pp),bool)
            if calibration:
                pp,observed,refinement=refine(detail_rig,pp,g,grid[start:end],calibration,calibration_id,physical_scale,floor)
                root_positions=observed['roots'];ground_mask=observed['ground']
                accepted=np.asarray(refinement.get('accepted',[False]*len(pp)))
                joint_errors.extend([value if ok else None for value,ok in zip(refinement.get('after_px',[None]*len(pp)),accepted)])
                partial_counts.extend(np.where(accepted,(observed['scores']>.55).sum(1),0).tolist())
                if floor and ground_mask.any() and world_origin is None:
                    world_origin=root_positions[np.flatnonzero(ground_mask)[0]]@np.asarray(floor['camera_to_world']).T
                    world_origin[1]=0
            else:
                joint_errors.extend([None]*len(pp));partial_counts.extend([0]*len(pp))
            params=torch.from_numpy(pp);previous=pp[-1];detail_support.extend(support.tolist())
            with torch.no_grad():
                mesh,joints=model(identity,params,None);vv=mesh.numpy()/100;jj=joints.numpy()/100
                root_id=detail_rig.root
                ground_mesh=ground_vertices(vv,jj,root_id,physical_scale,root_positions,floor,world_origin) if ground_mask.any() else None
                vv[:,:,0]-=jj[:,root_id:root_id+1,0];vv[:,:,2]-=jj[:,root_id:root_id+1,2]
                vv[:,:,1]-=vv[:,:,1].min(1,keepdims=True)
            vv*=physical_scale
            if ground_mesh is not None:vv[ground_mask]=ground_mesh[ground_mask]
            camera_roots.extend(root_positions);ground_support.extend(ground_mask.tolist())
            confidence=motion[start:end,:,2]
            reliable.extend(((confidence[:,[1,2,3,4,5,6,11,12,13,14,15,16]]>.35).all(1)&(ee<.09)&(pe<.08)).tolist())
            vertices.extend(vv.astype(np.float16));poses.extend(pp);times.extend(grid[start:end]);errors.extend(ee)
            sets.extend([g[0]['set']]*(end-start));segment_ids.extend([gi]*(end-start))
            projection_errors.extend(pe)
            status(10+round(65*len(times)/total),f'{len(times)} / {total} frames: fitting the pose…')
    mark('pose_fitting')
    if not np.isfinite(vertices).all():raise ValueError('The 3D calculation produced an invalid value.')
    root_stereo_fraction=float(np.mean(np.asarray(stereo_counts)>=6))
    stereo_counts=np.maximum(stereo_counts,partial_counts).tolist()
    data=dict(vertices=np.array(vertices),faces=model.faces.numpy(),times=np.array(times),
              reliable=np.array(reliable),identity=identity.numpy(),parameters=np.array(poses),detail_supported=np.array(detail_support),errors=np.array(errors),projection_errors=np.array(projection_errors),stereo_landmarks=np.array(stereo_counts))
    data.update(body_scale=np.array(physical_scale),camera_roots_m=np.array(camera_roots),ground_supported=np.array(ground_support))
    if floor:
        data.update(floor_rotation=np.asarray(floor['camera_to_world']),floor_offset_m=np.array(floor['offset_m']),world_origin=np.asarray(world_origin if world_origin is not None else [0.,0.,0.]))
    metadata={'state':'ready','message':'Your 3D replay is ready.','frames':len(times),'times':times,'sets':sets,
              'segments':segment_ids,'reliable':reliable,'events':[event for event in summary.get('events', []) if event.get('set', 1) == replay_set()],
              'processing_seconds':round(time.monotonic()-started,2),'fit_error_cm':round(float(np.mean(errors))*100,2),
              'peak_rss_mb':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),
              'projection_error_ratio':round(float(np.mean(projection_errors)),4),
              'reconstruction_version':5,'detail_supported':detail_support,
              'calibrated_joint_error_px':joint_errors,'calibrated_fit_source_landmarks':partial_counts,'root_relative_stereo_source_frame_fraction':root_stereo_fraction,
              'calibrated_fit_source_frame_fraction':float(np.mean(np.asarray(partial_counts)>0)),'ground_source_frame_fraction':float(np.mean(ground_support)),
              'floor_id':floor['id'] if floor else None,
              'stereo_landmarks':stereo_counts,
              'stereo_source_frame_fraction':float(np.mean(np.asarray(stereo_counts)>=6)),
              'calibration_ids':sorted({r.get('camera_calibration') for r in rows if r.get('camera_calibration')}),
              'detail_observed_fraction':dict(zip(['head','left_foot','right_foot'],np.mean(detail_support,axis=0).round(3).tolist())),
              'contact_prior':'stationary initial feet, released on heel movement; uncalibrated ground',
              'input_sampling':'original timestamps for schema v2; 5 Hz for legacy',
              'model':'MHR LOD3','profile':{'height_cm':profile.get('height_cm',170),'personalized':fit['personalized'],'fit':fit},
              'note':'This single-camera 3D estimate is centered on the pelvis. Where face or foot tracking is weak, the replay infers orientation from a default pose and nearby frames. Status messages mark these intervals. Facial appearance, clothing, finger movements and the actual path through the room are not reconstructed.'}
    if any(stereo_counts):
        metadata['note']='This pelvis-centered replay uses joint depths verified by both calibrated cameras. Single-view estimates fill gaps in stereo matches. Floor position and capture timing still need verification. Facial appearance, clothing, finger movements and the actual path through the room are not reconstructed.'
    if any(partial_counts):
        metadata['note']='The replay uses joint depths confirmed in both views. The model estimates hidden joints, the pelvis and body shape. Frames without a floor reference are centered on the pelvis. Facial appearance and clothing are not reconstructed.'
    if any(ground_support):
        metadata['contact_prior']='measured floor; contact only when observed heel/toes are low and stationary'
        metadata['note']='The body, neck and feet are fitted to both views. Where observations allow, the replay uses the measured floor and pelvis position. Hidden joints and gaps are estimated and still need accuracy checks. Facial appearance and clothing are not reconstructed.'
    from .replay_quality import enhance
    metadata['visual_tracking']=visual_tracking
    if summary['counter']['rules']['exercise']=='squat':
        status(78,'Refining foot contact and body movement…')
        from .motion_continuity import naturalize
        data,metadata=naturalize(model,data,metadata,rows,calibration)
        mark('contact_refinement')
        status(84,'Fitting shoulders and hand joints to the footage…')
        from .upperbody_fit import refine_upperbody
        # Small FK operations are faster without intra-op synchronization.
        torch.set_num_threads(1)
        try:data,metadata=refine_upperbody(model,data,metadata,rows,calibration)
        finally:torch.set_num_threads(2)
        mark('upperbody_refinement')
    if 'presentation_rotation' in data:
        status(90,'Checking body outlines and hand alignment…')
        from .image_refine import refine_images
        torch.set_num_threads(1)
        try:data,metadata=refine_images(root,sid,model,data,metadata,rows,calibration)
        finally:torch.set_num_threads(2)
        mark('image_refinement')
    status(94,'Smoothing movement between joint observations…')
    data,metadata=enhance(model,data,metadata)
    mark('interpolation')
    status(97,'Applying body measurements and preparing the replay file…')
    from .avatar_style import add_pose_surface
    data,metadata=add_pose_surface(root,model,data,metadata)
    from .avatar_appearance import apply_appearance
    data,metadata=apply_appearance(model,data,metadata,profile.get('appearance',{}))
    from .avatar_style import add_style
    data,metadata=add_style(model,data,metadata)
    if sum(visual_tracking['archive_frames']):
        from .image_refine import add_diagnostics
        data,metadata=add_diagnostics(model,data,metadata,rows)
    mark('appearance')
    if sum(visual_tracking['tracked_frames']):
        metadata['note']+=' Hand joints and nearby body features were tracked backward and forward through the saved footage. Hidden regions are still estimated.'
    status(99,'Saving the finished replay…')
    np.savez_compressed(folder/'replay.tmp.npz',**data)
    (folder/'replay.tmp.npz').replace(folder/'replay.npz')
    mark('save');metadata['stage_seconds']=timings
    metadata['processing_seconds']=round(time.monotonic()-started,2)
    atomic_json(folder/'status.json',metadata)
    print(json.dumps({k:v for k,v in metadata.items() if k not in ('times','sets','segments','reliable','events','detail_supported')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--session',required=True)
    args=parser.parse_args()
    from .avatar import identifier
    run(args.root,identifier(args.session))
