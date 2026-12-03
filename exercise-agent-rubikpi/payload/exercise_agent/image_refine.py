"""Bounded image-outline correction and source-camera diagnostics."""
import json
from pathlib import Path
from .avatar import replay_set
import cv2
import numpy as np
from .replay_capture import ImageArchive


def camera_fit(joints,rows):
    # The caller supplies H36M joints in metres, with image Y still pointing up.
    from .avatar_worker import coco_to_h36m
    pixels=coco_to_h36m(np.array([r['points'] for r in rows]),np.array([r['scores'] for r in rows]))
    target=pixels[:,:,:2];weight=np.clip(pixels[:,:,2],0,1);weight[:,7:11]=0;weight[:,0]=0
    xy=np.asarray(joints)[:,:,:2]*[1,-1]
    total=np.maximum(weight.sum(1,keepdims=True),1e-6)
    a=(xy*weight[:,:,None]).sum(1)/total;b=(target*weight[:,:,None]).sum(1)/total
    centered=xy-a[:,None];goal=target-b[:,None]
    scale=(centered*goal*weight[:,:,None]).sum((1,2))/np.maximum((centered**2*weight[:,:,None]).sum((1,2)),1e-6)
    shift=b-scale[:,None]*a
    return scale.astype(np.float32),shift.astype(np.float32),target.astype(np.float32),weight.astype(np.float32)


def contact_evidence(rows):
    found=[]
    for row in rows:
        whole=row.get('wholebody',{});p=np.asarray(whole.get('points',[]));s=np.asarray(whole.get('scores',[]))
        good=False
        if p.shape==(133,2) and s.shape==(133,):
            a,b=p[91:112],p[112:133];sa,sb=s[91:112],s[112:133]
            if min(sa[0],sb[0])>.7 and (sa>.65).sum()>=16 and (sb>.65).sum()>=16:
                span=max(np.linalg.norm(np.ptp(a,axis=0)),np.linalg.norm(np.ptp(b,axis=0)))
                good=span>12 and np.linalg.norm(a.mean(0)-b.mean(0))<.7*span
        found.append(good)
    times=np.array([r['t'] for r in rows]);out=np.zeros(len(rows),bool)
    for i in range(1,len(rows)-1):
        out[i]=all(found[i-1:i+2]) and times[i+1]-times[i-1]<.8 and len({r['set'] for r in rows[i-1:i+2]})==1
    return out


def refine_images(root,sid,model,data,metadata,rows,calibration=None):
    import torch
    import torch.nn.functional as F
    from .rig_details import states,rotate,DetailRig
    from .avatar_worker import H_NAMES
    from .visual_tracks import Foreground
    from .motion_continuity import runs
    times=np.asarray(data['times']);rt=np.array([r['t'] for r in rows]);matched=[rows[int(np.argmin(abs(rt-t)))] for t in times]
    archive=ImageArchive(root,sid, set_number=replay_set())
    report=dict(version=1,outline_frames=0,contact_prior_frames=0,accepted_frames=0,contact_is_measured=False)
    if not archive.entries[0]:report['reason']='no_saved_images';return data,dict(metadata,image_refinement=report)
    source=torch.as_tensor(data['parameters'],dtype=torch.float32);identity=torch.as_tensor(data['identity'],dtype=torch.float32)
    names=model.character_torch.skeleton.joint_names;ids=[names.index(n) for n in H_NAMES];root_id=names.index('root')
    with torch.no_grad():
        initial=states(model,source);mesh,j=model(identity,source,None)
        scale,shift,observed,weight=camera_fit(j[:,ids,:3].numpy()/100,matched)
    camera_scale=torch.as_tensor(scale);camera_shift=torch.as_tensor(shift);target=torch.as_tensor(observed);w=torch.as_tensor(weight)
    project=lambda p:p[:,:,:2]*torch.tensor([1.,-1.])*camera_scale[:,None,None]+camera_shift[:,None]
    selected=[];fields=[];segmenter=Foreground(root);last={}
    for i,row in enumerate(matched):
        group=(row['set'],metadata['segments'][i])
        if row['t']-last.get(group,-1e9)<1.0 or len(selected)>=36:continue
        e=min(archive.entries[0],key=lambda e:abs(e['t']-row['t']))
        if abs(e['t']-row['t'])>.035 or e['set']!=row['set']:continue
        image=archive.image(e);mask=cv2.resize(segmenter(image),(320,180),interpolation=cv2.INTER_NEAREST)
        if not .01<float(mask.mean())<.7:continue
        # Only penalize points outside the visible foreground.
        outside=cv2.distanceTransform(1-mask,cv2.DIST_L2,3)
        fields.append(outside);selected.append(i);last[group]=row['t']
    if not selected:return data,dict(metadata,image_refinement=report)
    chosen=np.asarray(selected);field=torch.as_tensor(np.array(fields))[:,None]
    sizes=torch.as_tensor(np.array([r['size'] for r in matched]),dtype=torch.float32)
    skin=model.character_torch.linear_blend_skinning
    strongest=skin.skin_weights.argmax(-1);owner=skin.skin_indices.gather(1,strongest[:,None])[:,0]
    mass=skin.skin_weights.max(-1).values
    bone_names=['l_uparm','l_lowarm','r_uparm','r_lowarm','c_neck','c_head','l_foot','l_ball','r_foot','r_ball']
    sample=[]
    for name in bone_names:
        available=torch.where((owner==names.index(name))&(mass>.8))[0].numpy()
        if len(available):sample.extend(available[np.linspace(0,len(available)-1,min(18,len(available))).astype(int)])
    sample=np.asarray(sample);attachments=owner[sample];base_state=initial[:,attachments]
    inverse=base_state[:,:,3:7].clone();inverse[:,:,:3]*=-1
    local=rotate(inverse,mesh[:,sample]-base_state[:,:,:3])/base_state[:,:,7:8]
    contact=torch.as_tensor(contact_evidence(matched));wrists=[names.index('l_wrist'),names.index('r_wrist')]
    neutral=torch.zeros_like(source[:1]);neutral[:,139:]=source[:1,139:];rig=DetailRig(model,neutral,identity)
    detail_points=np.zeros((len(matched),11,2),np.float32);detail_scores=np.zeros((len(matched),11),np.float32)
    for i,row in enumerate(matched):
        whole=row.get('wholebody',{});p=np.asarray(whole.get('points',[]));s=np.asarray(whole.get('scores',[]))
        if p.shape==(133,2) and s.shape==(133,):
            detail_points[i]=p[[0,1,2,3,4,17,18,19,20,21,22]];detail_scores[i]=s[[0,1,2,3,4,17,18,19,20,21,22]]
    detail_scores[detail_scores<.55]=0;detail_target=torch.as_tensor(detail_points);dw=torch.as_tensor(detail_scores)
    def details(q,state):
        markers,_=rig.markers(q,state=state);delta=project(markers)-detail_target
        errors=torch.linalg.vector_norm(delta,dim=-1)
        regions=torch.stack([(errors[:,a:b]*dw[:,a:b]).sum(1)/dw[:,a:b].sum(1).clamp(min=1) for a,b in ((0,5),(5,8),(8,11))],1)
        return delta,regions
    with torch.no_grad():_,before_detail=details(source,initial)
    active=list(range(24,50))+list(range(54,59))+list(range(63,68))
    delta=torch.zeros((len(source),len(active)),requires_grad=True);opt=torch.optim.Adam([delta],lr=.008)
    pieces=[p for p in runs(times,metadata['segments'],metadata['sets']) if p.stop-p.start>1]
    def outline(state):
        b=state[:,attachments];points=(b[:,:,:3]+rotate(b[:,:,3:7],local*b[:,:,7:8]))/100
        pixels=project(points)[chosen];grid=pixels/sizes[chosen,None]*2-1
        return F.grid_sample(field,grid[:,:,None],align_corners=False,padding_mode='border')[:,0,:,0]
    with torch.no_grad():before=outline(initial).mean(1);before_error=((project(initial[:,ids,:3]/100)-target).square().sum(-1).sqrt()*w).sum(1)/w.sum(1).clamp(min=1)
    stereo_check=None
    if calibration is not None and len(metadata.get('calibration_ids',[]))==1:
        from .stereo_fit import observations,project_points,BODY_NAMES
        obs=observations(rows,times,metadata['calibration_ids'][0]);sw=torch.as_tensor(obs['scores'])*(torch.as_tensor(metadata['calibrated_fit_source_landmarks'])>0)[:,None]
        body_ids=[names.index(n) for n in BODY_NAMES]
        def stereo_check(q,state):
            markers,joints=rig.markers(q,state=state)
            xyz=(torch.cat((joints[:,body_ids],markers),1)-joints[:,root_id:root_id+1])*float(data['body_scale'])*torch.tensor([1.,-1.,-1.])
            p=project_points(xyz+torch.as_tensor(data['camera_roots_m'])[:,None],calibration)
            return ((p-torch.as_tensor(obs['pixels'])).square().sum(-1).sqrt()*sw[:,None]).sum((1,2))/(2*sw.sum(1)).clamp(min=1)
        with torch.no_grad():before_stereo=stereo_check(source,initial)
    for _ in range(65):
        q=source.clone();q[:,active]+=delta;state=states(model,q);joints=state[:,:,:3]/100
        error=(project(joints[:,ids])-target)/5
        loss=(F.smooth_l1_loss(error,torch.zeros_like(error),reduction='none').sum(-1)*w).sum()/w.sum().clamp(min=1)
        detail_delta,_=details(q,state)
        loss+=.5*(F.smooth_l1_loss(detail_delta/5,torch.zeros_like(detail_delta),reduction='none').sum(-1)*dw).sum()/dw.sum().clamp(min=1)
        outside=outline(state);loss+=.14*torch.relu(outside-1).clamp(max=15).square().mean()
        loss+=4*delta.square().mean()
        if contact.any():
            distance=torch.linalg.vector_norm(joints[:,wrists[0]]-joints[:,wrists[1]],dim=-1)*float(data['body_scale'])
            loss+=.08*(torch.relu(distance[contact]-.18)/.1).square().mean()
        for part in pieces:loss+=.15*(delta[part][1:]-delta[part][:-1]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            delta.clamp_(-.10,.10)
            delta.copy_(torch.maximum(torch.minimum(source[:,active]+delta,rig.upper[active]),rig.lower[active])-source[:,active])
    fitted=source.clone();fitted[:,active]+=delta.detach()
    with torch.no_grad():
        for _ in range(7):
            state=states(model,fitted);error=((project(state[:,ids,:3]/100)-target).square().sum(-1).sqrt()*w).sum(1)/w.sum(1).clamp(min=1)
            _,detail_error=details(fitted,state)
            bad=(error>before_error+.35)|(detail_error>before_detail+.5).any(1)
            current=outline(state).mean(1);bad[chosen]|=current>before+.1
            if stereo_check is not None:bad|=stereo_check(fitted,state)>before_stereo+.5
            if not bad.any():break
            fitted[bad]=(fitted[bad]+source[bad])/2
        state=states(model,fitted);after=outline(state).mean(1)
        error=((project(state[:,ids,:3]/100)-target).square().sum(-1).sqrt()*w).sum(1)/w.sum(1).clamp(min=1)
        _,detail_error=details(fitted,state)
        bad=(error>before_error+.35)|(detail_error>before_detail+.5).any(1);bad[chosen]|=after>before+.1
        if stereo_check is not None:bad|=stereo_check(fitted,state)>before_stereo+.5
        fitted[bad]=source[bad];state=states(model,fitted);after=outline(state).mean(1)
        error=((project(state[:,ids,:3]/100)-target).square().sum(-1).sqrt()*w).sum(1)/w.sum(1).clamp(min=1)
        _,after_detail=details(fitted,state)
        vertices,joints=model(identity,fitted,None)
        vertices=(vertices.numpy()-joints[:,root_id:root_id+1,:3].numpy())/100*float(data['body_scale'])
        vertices=vertices@np.asarray(data['presentation_rotation'])+np.asarray(data['presentation_translation'])[:,None]
    report.update(outline_frames=len(chosen),contact_prior_frames=int(contact.sum()),accepted_frames=int((torch.linalg.vector_norm(fitted-source,dim=1)>.001).sum()),
                  outline_before_px=float(before.mean())*matched[0]['size'][0]/320,outline_after_px=float(after.mean())*matched[0]['size'][0]/320,
                  body_before_px=float(before_error.mean()),body_after_px=float(error.mean()),
                  head_feet_before_px=before_detail.mean(0).tolist(),head_feet_after_px=after_detail.mean(0).tolist(),max_correction_degrees=float(torch.rad2deg((fitted-source).abs().max())))
    return dict(data,parameters=fitted.numpy(),vertices=vertices.astype(np.float16)),dict(metadata,image_refinement=report)


def add_diagnostics(model,data,metadata,rows):
    import torch
    from .avatar_worker import H_NAMES
    names=model.character_torch.skeleton.joint_names;ids=[names.index(n) for n in H_NAMES]
    times=np.asarray(data['times']);rt=np.array([r['t'] for r in rows]);matched=[rows[int(np.argmin(abs(rt-t)))] for t in times]
    projected=[];joints2d=[];errors=[]
    with torch.inference_mode():
        for start in range(0,len(times),24):
            mesh,j=model(torch.as_tensor(data['identity']),torch.as_tensor(data['parameters'][start:start+24]),None)
            part=matched[start:start+len(mesh)];s,shift,target,w=camera_fit(j[:,ids,:3].numpy()/100,part)
            points=j[:,ids,:2].numpy()/100*[1,-1]*s[:,None,None]+shift[:,None]
            surface=mesh.numpy()/100
            if 'presentation_rotation' in data:
                surface=(np.asarray(data['vertices'][start:start+len(mesh)],float)-data['presentation_translation'][start:start+len(mesh),None])@data['presentation_rotation'].T/float(data['body_scale'])+j[:,names.index('root'):names.index('root')+1,:3].numpy()/100
            projected.append((surface[:,:,:2]*[1,-1]*s[:,None,None]+shift[:,None]).astype(np.float16))
            joints2d.append(points.astype(np.float32));errors.extend(((np.linalg.norm(points-target,axis=-1)*w).sum(1)/np.maximum(w.sum(1),1)).tolist())
    data=dict(data,image_vertices=np.concatenate(projected),image_joints=np.concatenate(joints2d),
              image_observed=np.asarray([r['points'] for r in matched],np.float32),image_scores=np.asarray([r['scores'] for r in matched],np.float32),image_errors=np.asarray(errors,np.float32),image_observation_times=np.asarray([r['t'] for r in matched]))
    exact=np.abs(np.asarray([r['t'] for r in matched])-times)<.025
    metadata=dict(metadata,image_comparison=True,image_projection='weak_perspective_fit',image_comparison_mean_px=float(np.mean(np.asarray(errors)[exact])) if exact.any() else None)
    return data,metadata
