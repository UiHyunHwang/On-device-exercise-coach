"""Confidence-weighted joint-angle continuity and a consistent replay frame."""
import numpy as np


def runs(times,groups,sets):
    start=0
    for i in range(1,len(times)+1):
        if i==len(times) or groups[i]!=groups[i-1] or sets[i]!=sets[i-1] or not 0<times[i]-times[i-1]<=.7:
            yield slice(start,i)
            start=i


def smooth_angles(values,times,weights,strength):
    values=np.asarray(values,float);times=np.asarray(times,float)
    if len(times)<3:return values.copy()
    dt=np.diff(times)
    if not np.all(dt>0):raise ValueError('Joint timestamps must increase')
    d=np.zeros((len(times)-2,len(times)))
    for i in range(len(d)):
        interval=(dt[i]+dt[i+1])/2
        d[i,i:i+3]=[1/dt[i],-1/dt[i]-1/dt[i+1],1/dt[i+1]]
        d[i]/=np.sqrt(interval)
    duration=np.r_[dt[0]/2,(dt[:-1]+dt[1:])/2,dt[-1]/2]
    result=np.empty_like(values)
    for j in range(values.shape[1]):
        w=np.maximum(weights[:,j],.05)*duration
        result[:,j]=np.linalg.solve(np.diag(w)+strength[j]*(d.T@d),w*values[:,j])
    return result


def continuity_groups(rows,times,groups,sets):
    result=np.zeros(len(times),int)
    for i in range(1,len(times)):
        boundary=groups[i]!=groups[i-1]
        short=0<times[i]-times[i-1]<=.4 and sets[i]==sets[i-1] and rows[i]['size']==rows[i-1]['size']
        if boundary and short:
            p=np.asarray(rows[i]['points']);old=np.asarray(rows[i-1]['points'])
            scores=np.minimum(rows[i]['scores'],rows[i-1]['scores']);ids=np.array([5,6,11,12])
            visible=ids[scores[ids]>.4]
            short=len(visible)>=2 and np.linalg.norm(np.median(p[visible]-old[visible],axis=0))<.15*min(rows[i]['size'])
        result[i]=result[i-1]+int(sets[i]!=sets[i-1] or times[i]-times[i-1]>.7 or (boundary and not short))
    return result


def stationary_feet(rows,times):
    """An image-space contact prior; never a measured ground contact."""
    points=np.asarray([r['points'] for r in rows],float)[:,[15,16]]
    scores=np.asarray([r['scores'] for r in rows],float)[:,[15,16]]
    result=np.zeros((len(rows),2),bool)
    for i,t in enumerate(times):
        neighbors=np.flatnonzero(abs(times-t)<=.45)
        for side in range(2):
            good=neighbors[scores[neighbors,side]>.55]
            if len(good)<2 or scores[i,side]<=.55:continue
            span=times[good[-1]]-times[good[0]]
            if span<.1:continue
            drift=np.linalg.norm(np.ptp(points[good,side],axis=0))
            result[i,side]=drift/(min(rows[i]['size'])/2)<.025
    return result


def naturalize(model,data,metadata,rows,calibration=None):
    import torch
    from .rig_details import DetailRig
    times=np.asarray(data['times'],float);groups=metadata['segments'];sets=metadata['sets']
    source=np.asarray(data['parameters'],np.float32);params=source.copy()
    source_times=np.array([r['t'] for r in rows]);matched=[rows[int(np.argmin(abs(source_times-t)))] for t in times]
    original_groups=np.asarray(groups).copy();groups=continuity_groups(matched,times,groups,sets)
    scores=np.asarray([r['scores'] for r in matched],float)
    weights=np.full_like(params,.4);strength=np.full(params.shape[1],.0007)
    active=np.r_[3:6,[7,9,11,13,15,17],24:68]
    weights[:,3:6]=np.maximum(scores[:,[5,6,11,12]].mean(1,keepdims=True),.2)
    strength[3:6]=.003;strength[24:30]=.0015
    for side,indices in enumerate((range(50,59),range(59,68))):
        confidence=scores[:,[11+side,13+side,15+side]].min(1)
        weights[:,list(indices)]=np.maximum(confidence[:,None],.15)
    for knee in (53,62):strength[knee]=.00015;weights[:,knee]=np.maximum(weights[:,knee],.5)
    for i,r in enumerate(matched):
        if r.get('observation_source')=='optical_flow':weights[i]*=.65
    stereo_obs=None;stereo_rejected=np.zeros(len(times),bool)
    if calibration is not None and len(metadata.get('calibration_ids',[]))==1:
        from .stereo_fit import observations
        stereo_obs=observations(rows,times,metadata['calibration_ids'][0])
        measured=np.asarray(metadata.get('calibrated_fit_source_landmarks',np.zeros(len(times))))>0
        residual=np.array([np.nan if e is None else e for e in metadata.get('calibrated_joint_error_px',[None]*len(times))])
        good=residual[np.isfinite(residual)&measured]
        cutoff=max(8.,float(np.median(good)+3*np.median(abs(good-np.median(good))))) if len(good) else 8.
        stereo_rejected=measured&np.isfinite(residual)&(residual>cutoff)
        weights[measured&~stereo_rejected]*=8
        # Poor stereo fits must not become rigid anchors for the whole sequence.
        weights[stereo_rejected]*=.05
    pieces=list(runs(times,groups,sets));contact=np.zeros((len(times),2),bool)
    for part in pieces:
        q=source[part].astype(float);q[:,3:6]=np.unwrap(q[:,3:6],axis=0)
        params[part,active]=smooth_angles(q[:,active],times[part],weights[part][:,active],strength[active])
        contact[part]=stationary_feet(matched[part],times[part])
    identity=torch.as_tensor(data['identity'],dtype=torch.float32)
    from .body_fit import SCALE_IDS
    neutral=torch.zeros((1,source.shape[1]),dtype=torch.float32)
    neutral[:,SCALE_IDS]=torch.as_tensor(source[:1,SCALE_IDS])
    rig=DetailRig(model,neutral,identity)
    params=np.clip(params,rig.lower.numpy(),rig.upper.numpy())
    scale=float(data['body_scale']);rotation=np.eye(3)
    if 'floor_rotation' in data:rotation=np.diag([1.,-1.,-1.])@np.asarray(data['floor_rotation']).T
    # Correct sole tilt only with a stationary-foot prior, preserving each knee.
    foot_params=[54,55,56,58,63,64,65,67]
    q=torch.as_tensor(params,dtype=torch.float32);values=q[:,foot_params].clone().requires_grad_()
    opt=torch.optim.Adam([values],lr=.018);rot=torch.as_tensor(rotation,dtype=torch.float32)
    target=values.detach().clone();contact_tensor=torch.as_tensor(contact,dtype=torch.float32)
    if stereo_obs is not None:
        for side in range(2):
            measured_foot=(stereo_obs['scores'][:,17+side*3:20+side*3]>.55).sum(1)>=2
            contact_tensor[torch.as_tensor(measured_foot),side]=0
    for _ in range(55):
        pose=q.clone();pose[:,foot_params]=values
        markers,joints,up=rig.markers(pose,with_up=True)
        upright=(up@rot)[:,:,1]
        loss=((1-upright)*contact_tensor).sum()/contact_tensor.sum().clamp(min=1)
        loss+=.35*(values-target).square().mean()
        for part in pieces:
            if part.stop-part.start<2:continue
            velocity=(values[part][1:]-values[part][:-1])/torch.as_tensor(np.diff(times[part]),dtype=torch.float32)[:,None]
            loss+=.0008*velocity.square().mean()
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            values.copy_(torch.maximum(torch.minimum(values,rig.upper[foot_params]),rig.lower[foot_params]))
            values.copy_(torch.maximum(torch.minimum(values,target+.3),target-.3))
    params[:,foot_params]=values.detach().numpy()
    stereo_error=None;guarded=0;camera_roots=np.asarray(data['camera_roots_m']).copy()
    if stereo_obs is not None:
        from .stereo_fit import project_points,BODY_NAMES
        ids=[model.character_torch.skeleton.joint_names.index(name) for name in BODY_NAMES]
        obs=stereo_obs;weight=obs['scores'][:,None,:]
        supported=(np.asarray(metadata['calibrated_fit_source_landmarks'])>0)&obs['supported']&~stereo_rejected
        def local_points(pose):
            markers,joints=rig.markers(torch.as_tensor(pose))
            return (torch.cat((joints[:,ids],markers),1)-joints[:,rig.root:rig.root+1])*scale*torch.tensor([1.,-1.,-1.])
        with torch.inference_mode():
            old_local=local_points(source);w=torch.as_tensor(obs['scores'])[:,:,None]
            def evaluate(pose):
                local=local_points(pose)
                shift=((old_local-local)*w).sum(1)/w.sum(1).clamp(min=1)
                shift[torch.as_tensor(obs['root_observed'])]=0;shift.clamp_(-.08,.08)
                roots=torch.as_tensor(data['camera_roots_m'])+shift
                projection=project_points(local+roots[:,None,:],calibration).numpy()
                error=(np.linalg.norm(projection-obs['pixels'],axis=-1)*weight).sum((1,2))/np.maximum(2*obs['scores'].sum(1),1)
                return error,roots.numpy()
            before,_=evaluate(source);candidate=params.copy();alpha=np.ones(len(times),np.float32)
            # Back off smoothing if it contradicts an accepted stereo observation.
            for attempt in range(8):
                stereo_error,camera_roots=evaluate(params)
                bad=supported&(~np.isfinite(stereo_error)|(stereo_error>before+3))
                if not bad.any():break
                alpha[bad]=alpha[bad]*.5 if attempt<6 else 0
                params=source+alpha[:,None]*(candidate-source)
            guarded=int((alpha<1).sum())
    with torch.inference_mode():
        v,j=model(identity,torch.as_tensor(params),None)
        vertices=v.numpy()/100*scale;joints=j.numpy()[:,:,:3]/100*scale
    root=joints[:,rig.root:rig.root+1]
    vertices=(vertices-root)@rotation
    feet=(joints[:,rig.ankles]-root)@rotation
    translation=np.zeros((len(times),3));translation[:,1]=-vertices[:,:,1].min(1)
    # Use one display frame throughout; isolated measured roots cannot teleport it.
    for part in pieces:
        anchors={};offset=np.zeros(2)
        for i in range(part.start,part.stop):
            targets=[]
            for side in range(2):
                p=feet[i,side,[0,2]]
                if contact[i,side]:
                    if side not in anchors:anchors[side]=p+offset
                    targets.append(anchors[side]-p)
                else:anchors.pop(side,None)
            if targets:
                desired=np.mean(targets,axis=0)
                dt=times[i]-times[i-1] if i>part.start else 0
                offset+=np.clip(desired-offset,-.35*dt,.35*dt)
            translation[i,[0,2]]=offset
    vertices+=translation[:,None,:]
    data=dict(data);data.update(parameters=params,vertices=vertices.astype(np.float16),
        presentation_rotation=rotation,presentation_translation=translation,
        contact_inferred=contact,unfiltered_parameters=source,source_tracking_segments=original_groups,
        ground_observed=np.asarray(data.get('ground_supported',np.zeros(len(times),bool))),
        ground_supported=np.zeros(len(times),bool),camera_roots_m=camera_roots)
    result=dict(metadata)
    result.update(segments=groups.tolist(),ground_observation_source_frame_fraction=metadata.get('ground_source_frame_fraction',0),
        ground_source_frame_fraction=0.,floor_orientation_source_frame_fraction=float('floor_rotation' in data),
        ground_supported=[False]*len(times))
    result.update(motion_continuity_version=1,reconstruction_version=6,
        placement='continuous floor-oriented display; root translation and foot contact inferred',
        contact_prior='stationary image ankles; sole tilt and stance regularized, never forced bilateral symmetry',
        note='This replay uses observed joints and changes in joint angles over time. Hidden joints, foot contact and pelvis movement are estimated. The floor orientation is fixed throughout. Facial appearance and clothing are not reconstructed.')
    result['motion_continuity']={'source_frames':len(params),'contact_prior_frames':int(contact.any(1).sum()),
        'mean_angle_change_deg':float(np.rad2deg(abs(params[:,active]-source[:,active])).mean()),
        'measured_root_placement_used':False,'stereo_guarded_frames':guarded,
        'stereo_outlier_frames':np.flatnonzero(stereo_rejected).tolist()}
    if stereo_rejected.any():
        counts=np.asarray(metadata['calibrated_fit_source_landmarks']).copy();counts[stereo_rejected]=0
        result['calibrated_fit_source_landmarks']=counts.tolist()
        result['calibrated_fit_source_frame_fraction']=float((counts>0).mean())
        data['stereo_landmarks']=np.asarray(data['stereo_landmarks']).copy();data['stereo_landmarks'][stereo_rejected]=0
        result['stereo_source_frame_fraction']=float((data['stereo_landmarks']>=6).mean())
    result['pre_continuity_calibrated_joint_error_px']=result.pop('calibrated_joint_error_px',None)
    if stereo_error is not None:
        result['calibrated_joint_error_px']=[float(e) if ok else None for e,ok in zip(stereo_error,supported)]
        result['motion_continuity']['stereo_reprojection_mean_px']=float(stereo_error[supported].mean()) if supported.any() else None
    return data,result
