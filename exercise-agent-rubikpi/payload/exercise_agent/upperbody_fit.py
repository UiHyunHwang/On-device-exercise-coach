"""Fit shoulders and hands to recorded landmarks with bounded temporal priors."""
import numpy as np


def hand_observations(rows, times):
    points=np.zeros((len(times),2,21,2),np.float32)
    scores=np.zeros((len(times),2,21),np.float32)
    rt=np.array([r['t'] for r in rows])
    for i,t in enumerate(times):
        k=int(np.argmin(abs(rt-t)));row=rows[k]
        if abs(rt[k]-t)>.025:continue
        whole=row.get('wholebody',{});p=np.asarray(whole.get('points',[]));s=np.asarray(whole.get('scores',[]))
        if p.shape!=(133,2) or s.shape!=(133,) or not np.isfinite(p).all() or not np.isfinite(s).all():continue
        width,height=row['size']
        for side,start in enumerate((91,112)):
            hand=p[start:start+21];w=s[start:start+21].copy()
            clipped=(hand[:,0]<.015*width)|(hand[:,0]>.985*width)|(hand[:,1]<.015*height)|(hand[:,1]>.985*height)
            w[(w<.55)|clipped]=0
            span=np.linalg.norm(np.ptp(hand[w>0],axis=0)) if (w>0).any() else 0
            # Reject collapsed detections and hands disconnected from their wrist.
            if w[0]==0 or (w>0).sum()<12 or not 8<span<.3*min(width,height):continue
            if np.linalg.norm(hand[0]-np.asarray(row['points'])[9+side])>max(30,span*.8):continue
            points[i,side]=(hand-hand[:1])/(min(width,height)/2)
            scores[i,side]=w
    return points,scores


def fill_hand_angles(values, observed, times, groups, sets, fallback, max_gap=3.5):
    """Interpolate bounded gaps; long gaps revert smoothly to the prior."""
    from .motion_continuity import runs
    result=np.asarray(fallback).copy();inferred=np.zeros(len(times),bool)
    for part in runs(times,groups,sets):
        ids=np.arange(part.start,part.stop);anchors=ids[observed[part]]
        if not len(anchors):continue
        for i in ids:
            if observed[i]:result[i]=values[i];continue
            left=anchors[anchors<i];right=anchors[anchors>i]
            if len(left) and len(right) and times[right[0]]-times[left[-1]]<=max_gap:
                a,b=left[-1],right[0];u=(times[i]-times[a])/(times[b]-times[a])
                u=u*u*(3-2*u);result[i]=values[a]*(1-u)+values[b]*u;inferred[i]=True
            else:
                nearest=anchors[np.argmin(abs(times[anchors]-times[i]))];dt=abs(times[nearest]-times[i])
                if dt<.75:
                    u=dt/.75;blend=1-u*u*(3-2*u)
                    result[i]=fallback[i]+blend*(values[nearest]-fallback[i]);inferred[i]=True
    return result,inferred


def refine_upperbody(model,data,metadata,rows,calibration=None):
    import torch
    import torch.nn.functional as F
    from .rig_details import DetailRig,states
    from .motion_continuity import runs
    from .avatar_worker import normalized_segment,H_NAMES
    from .stereo_fit import observations,project_points,BODY_NAMES
    from .body_fit import SCALE_IDS
    if metadata.get('upperbody_fit_version')==1:return data,metadata
    times=np.asarray(data['times']);source=torch.as_tensor(data['parameters'],dtype=torch.float32)
    groups=metadata['segments'];sets=metadata['sets'];pieces=list(runs(times,groups,sets))
    rt=np.array([r['t'] for r in rows]);matched=[rows[int(np.argmin(abs(rt-t)))] for t in times]
    _,motion=normalized_segment(matched)
    if len(motion)!=len(times):return data,metadata
    names=model.character_torch.skeleton.joint_names
    ids=[names.index(n) for n in H_NAMES];root=names.index('root')
    identity=torch.as_tensor(data['identity'],dtype=torch.float32)
    neutral=torch.zeros_like(source[:1]);neutral[:,SCALE_IDS]=source[:1,SCALE_IDS]
    rig=DetailRig(model,neutral,identity);scale=float(data['body_scale'])
    observed=torch.as_tensor(motion[:,:,:2]-motion[:,:1,:2]);w=torch.as_tensor(motion[:,:,2]).clamp(0,1);w[:,7:11]=0
    with torch.no_grad():
        initial_state=states(model,source);initial=initial_state[:,:,:3]/100
        p=(initial[:,ids]-initial[:,root:root+1])[:,:,:2]*torch.tensor([1.,-1.])
        image_scale=(p*observed*w[:,:,None]).sum((1,2))/(p.square()*w[:,:,None]).sum((1,2)).clamp(min=1e-6)
        origin=initial[:,root]
        up=F.normalize(initial[:,names.index('c_neck')]-origin,dim=-1)
        across=initial[:,names.index('l_uparm')]-initial[:,names.index('r_uparm')]
        across=F.normalize(across-(across*up).sum(-1,keepdim=True)*up,dim=-1)
        basis=torch.stack((across,up,torch.linalg.cross(across,up)),dim=-1)
        skin=model.character_torch.linear_blend_skinning
        torso_ids=[names.index(n) for n in ('root','c_spine0','c_spine1','c_spine2','c_spine3')]
        mass=sum(torch.where(skin.skin_indices==j,skin.skin_weights,0).sum(-1) for j in torso_ids)
        mesh,_=model(identity,source,None)
        torso=(mesh[:,mass>.6]/100-origin[:,None])@basis
        lo=torso.min(1).values;hi=torso.max(1).values
        torso_center=(lo+hi)/2;torso_radius=(hi-lo)/2
        torso_radius[:,[0,2]]*=.85
    factor=image_scale[:,None,None]*torch.tensor([1.,-1.])
    selected=[11,12,13,14,15,16];obs=observed[:,selected];weight=w[:,selected]
    stereo=None;stereo_weight=None;before_stereo=None
    if calibration is not None and len(metadata.get('calibration_ids',[]))==1:
        stereo=observations(rows,times,metadata['calibration_ids'][0])
        accepted=np.asarray(metadata['calibrated_fit_source_landmarks'])>0
        stereo_weight=torch.as_tensor(stereo['scores']*accepted[:,None])
        body_ids=[names.index(n) for n in BODY_NAMES]
    def stereo_pixels(q,state=None):
        markers,joints=rig.markers(q,state=state)
        local=(torch.cat((joints[:,body_ids],markers),1)-joints[:,root:root+1])*scale*torch.tensor([1.,-1.,-1.])
        return project_points(local+torch.as_tensor(data['camera_roots_m'])[:,None,:],calibration)
    def stereo_errors(q):
        error=torch.linalg.vector_norm(stereo_pixels(q)-torch.as_tensor(stereo['pixels']),dim=-1)
        return (error*stereo_weight[:,None,:]).sum((1,2))/(2*stereo_weight.sum(1)).clamp(min=1)
    with torch.no_grad():
        if stereo is not None:before_stereo=stereo_errors(source)
    active=list(range(30,37))+list(range(40,47))
    values=source[:,active].clone().requires_grad_();opt=torch.optim.Adam([values],lr=.022)
    def upper_error(q,j=None):
        if j is None:j=states(model,q)[:,:,:3]/100
        projected=(j[:,ids]-j[:,root:root+1])[:,:,:2]*factor
        return torch.linalg.vector_norm(projected[:,selected]-obs,dim=-1)
    def interior(points,indices=None):
        center=torso_center if indices is None else torso_center[indices]
        radius=torso_radius if indices is None else torso_radius[indices]
        origin_used=origin if indices is None else origin[indices]
        basis_used=basis if indices is None else basis[indices]
        relative=((points-origin_used[:,None])@basis_used-center[:,None])/radius[:,None].clamp(min=.03)
        inside_y=(1-relative[:,:,1].abs()).clamp(0,1)
        radial=(relative[:,:,[0,2]].square().sum(-1)+1e-6).sqrt()
        return (torch.relu(1-radial).square()*inside_y).mean()
    def collision_loss(q,joints=None):
        if joints is None:joints=states(model,q)[:,:,:3]/100
        arm=joints[:,[names.index(n) for n in ('l_uparm','l_lowarm','l_wrist','r_uparm','r_lowarm','r_wrist')]]
        samples=torch.cat([arm[:,[a]]*(1-u)+arm[:,[b]]*u for a,b in ((0,1),(1,2),(3,4),(4,5)) for u in (.3,.6,1.)],1)
        # Conservative torso interior; surface contact remains unconstrained.
        return interior(samples)
    temporal_parts=[(part,torch.as_tensor(np.diff(times[part]),dtype=torch.float32)[:,None])
                    for part in pieces if part.stop-part.start>=2]
    stereo_target=torch.as_tensor(stereo['pixels']) if stereo is not None else None
    for _ in range(180):
        q=source.clone();q[:,active]=values
        state=states(model,q);joints=state[:,:,:3]/100
        error=upper_error(q,joints)/.028
        loss=(F.smooth_l1_loss(error,torch.zeros_like(error),reduction='none')*weight).sum()/weight.sum().clamp(min=1)
        # Soft clavicle priors leave observed asymmetry free to override them.
        loss+=2*q[:,[31,32,41,42]].square().mean()
        loss+=4*(q[:,31:33]-q[:,41:43]).square().mean()
        loss+=.035*(values-source[:,active]).square().mean()
        loss+=3*collision_loss(q,joints)
        if stereo is not None:
            delta=(stereo_pixels(q,state)-stereo_target)/5
            loss+=.4*(F.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none').sum(-1)*stereo_weight[:,None,:]).sum()/stereo_weight.sum().clamp(min=1)
        for part,dt in temporal_parts:
            velocity=(values[part][1:]-values[part][:-1])/dt
            loss+=.003*velocity.square().mean()
            if len(velocity)>1:
                loss+=.01*((velocity[1:]-velocity[:-1])/((dt[1:]+dt[:-1])/2)).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            values.copy_(torch.maximum(torch.minimum(values,rig.upper[active]),rig.lower[active]))
            for elbow in (36,46):values[:,active.index(elbow)].clamp_(min=-.08)
    fitted=source.clone();fitted[:,active]=values.detach()
    with torch.no_grad():
        before_upper=(upper_error(source)*weight).sum(1)/weight.sum(1).clamp(min=1)
        candidate=fitted.clone();alpha=torch.ones(len(times))
        for _ in range(9):
            after_upper=(upper_error(fitted)*weight).sum(1)/weight.sum(1).clamp(min=1)
            bad=after_upper>before_upper+.0028
            if stereo is not None:bad|=(stereo_weight.sum(1)>0)&(stereo_errors(fitted)>before_stereo+1)
            if not bad.any():break
            alpha[bad]*=.5;fitted=source+alpha[:,None]*(candidate-source)
        shoulder_guarded=int((alpha<1).sum())
    hp,hs=hand_observations(rows,times);hand_supported=(hs>0).sum(-1)>=12
    hand_observed=np.zeros((len(times),2),bool);hand_inferred=np.zeros_like(hand_observed)
    tracked=np.array([r.get('wholebody',{}).get('source')=='optical_flow' for r in matched])
    hand_tracked=np.zeros_like(hand_observed)
    hand_metrics=[]
    for side,prefix in enumerate(('l','r')):
        hand_names=[prefix+'_wrist']+[prefix+'_'+finger+suffix for finger in ('thumb','index','middle','ring','pinky') for suffix in ('1','2','3','_null')]
        hand_ids=[names.index(n) for n in hand_names]
        indices=np.flatnonzero(hand_supported[:,side])
        if not len(indices):hand_metrics.append({'observations':0});continue
        wrist=[47,48,49] if side==0 else [37,38,39]
        fingers=list(range(95,122)) if side==0 else list(range(68,95))
        hand_active=wrist+fingers;fixed=fitted[indices].clone()
        target=torch.as_tensor(hp[indices,side]);hw=torch.as_tensor(hs[indices,side]);hw[:,0]=0
        hf=factor[indices];target_values=fixed[:,hand_active].clone()
        values=target_values.clone();values[:,3:]+=.06;values.requires_grad_()
        optimizer=torch.optim.Adam([values],lr=.035)
        def hand_error(pose,joints=None):
            if joints is None:joints=states(model,pose)[:,hand_ids,:3]/100
            return (joints-joints[:,:1])[:,:,:2]*hf-target
        with torch.no_grad():before=(torch.linalg.vector_norm(hand_error(fixed),dim=-1)*hw).sum(1)/hw.sum(1)
        links=np.array([j for j in range(1,len(indices)) if groups[indices[j-1]]==groups[indices[j]]
                        and sets[indices[j-1]]==sets[indices[j]] and times[indices[j]]-times[indices[j-1]]<=3.5],int)
        link_dt=torch.as_tensor(times[indices[links]]-times[indices[links-1]],dtype=torch.float32)[:,None]
        for _ in range(260):
            pose=fixed.clone();pose[:,hand_active]=values
            hand_joints=states(model,pose)[:,hand_ids,:3]/100
            delta=hand_error(pose,hand_joints)/.014
            loss=(F.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none').sum(-1)*hw).sum()/hw.sum().clamp(min=1)
            loss+=.004*values[:,3:].square().mean()+.008*(values[:,:3]-target_values[:,:3]).square().mean()
            loss+=2*interior(hand_joints,indices)
            offset=27 if side==0 else 0
            for first in (79,82,85,88):
                loss+=.015*(pose[:,first+2+offset]-.65*pose[:,first+1+offset]).square().mean()
            if len(links):loss+=.002*((values[links]-values[links-1])/link_dt).square().mean(1).sum()
            optimizer.zero_grad();loss.backward();optimizer.step()
            with torch.no_grad():values.copy_(torch.maximum(torch.minimum(values,rig.upper[hand_active]),rig.lower[hand_active]))
        candidate=fixed.clone();candidate[:,hand_active]=values.detach()
        with torch.no_grad():after=(torch.linalg.vector_norm(hand_error(candidate),dim=-1)*hw).sum(1)/hw.sum(1)
        accepted=torch.isfinite(after)&(after<before)&(after<.035)
        anchors=fitted[:,hand_active].numpy().copy();good=indices[accepted.numpy()]
        anchors[good]=values.detach().numpy()[accepted.numpy()]
        hand_observed[good,side]=~tracked[good];hand_tracked[good,side]=tracked[good]
        filled,inferred=fill_hand_angles(anchors,hand_observed[:,side]|hand_tracked[:,side],times,groups,sets,fitted[:,hand_active].numpy())
        fitted[:,hand_active]=torch.as_tensor(filled);hand_inferred[:,side]=inferred
        pixels=np.array([min(matched[i]['size'])/2 for i in indices])
        hand_metrics.append({'observations':len(indices),'accepted':len(good),
            'before_wrist_relative_px':float(np.mean(before.numpy()*pixels)),
            'after_wrist_relative_px':float(np.mean(np.where(accepted.numpy(),after.numpy(),before.numpy())*pixels))})
    with torch.inference_mode():
        vertices,joints=model(identity,fitted,None)
        vertices=(vertices.numpy()-joints[:,root:root+1,:3].numpy())/100*scale
        vertices=vertices@np.asarray(data['presentation_rotation'])+np.asarray(data['presentation_translation'])[:,None,:]
        after_upper=(upper_error(fitted)*weight).sum(1)/weight.sum(1).clamp(min=1)
        final_stereo=stereo_errors(fitted).numpy() if stereo is not None else None
    result=dict(metadata);output=dict(data)
    output.update(parameters=fitted.numpy(),vertices=vertices.astype(np.float16),
                  hand_observed=hand_observed,hand_inferred=hand_inferred,hand_tracked=hand_tracked)
    px=np.array([min(r['size'])/2 for r in matched])
    result.update(upperbody_fit_version=1,reconstruction_version=7)
    result['upperbody_fit']={'source_frames':len(times),'shoulder_guarded_frames':shoulder_guarded,
        'upper_body_before_px':float(np.mean(before_upper.numpy()*px)),
        'upper_body_after_px':float(np.mean(after_upper.numpy()*px)),
        'hands':hand_metrics,'hand_observed_frames':hand_observed.sum(0).tolist(),
        'hand_tracked_frames':hand_tracked.sum(0).tolist(),
        'hand_inferred_frames':hand_inferred.sum(0).tolist(),
        'hand_depth_measured':False,'lower_body_unchanged':bool(torch.equal(source[:,50:68],fitted[:,50:68]))}
    if final_stereo is not None:
        result['pre_upperbody_calibrated_joint_error_px']=metadata['calibrated_joint_error_px']
        result['calibrated_joint_error_px']=[float(e) if ok else None for e,ok in zip(final_stereo,stereo_weight.sum(1).numpy()>0)]
    result['note']=metadata.get('note','')+' Hand poses were fitted to saved 2D joints and estimated between observations. Hand depth and hidden fingers were not directly measured.'
    return output,result
