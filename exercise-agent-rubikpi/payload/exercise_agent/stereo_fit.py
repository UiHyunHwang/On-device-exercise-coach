"""Joint calibrated fitting of body and surface markers for offline replay."""
import numpy as np
from .temporal_stereo import timing_supported

ORDER=list(range(5,17))+[0,1,2,3,4,17,18,19,20,21,22]
BODY_NAMES=['l_uparm','r_uparm','l_lowarm','r_lowarm','l_wrist','r_wrist',
            'l_upleg','r_upleg','l_lowleg','r_lowleg','l_foot','r_foot']


def observations(rows,grid,calibration_id,floor=None):
    n=len(grid);pixels=np.zeros((n,2,23,2),np.float32);xyz=np.zeros((n,23,3),np.float32)
    scores=np.zeros((n,23),np.float32);sigma=np.full((n,23,3),.03,np.float32)
    roots=np.zeros((n,3),np.float32);supported=np.zeros(n,bool);ground=np.zeros(n,bool)
    root_observed=np.zeros(n,bool)
    times=np.array([r['t'] for r in rows]);contacts=np.zeros((n,2),bool)
    for i,t in enumerate(grid):
        j=int(np.argmin(abs(times-t)));r=rows[j].get('stereo',{})
        if abs(times[j]-t)>.025 or r.get('calibration_id')!=calibration_id or not timing_supported(r):continue
        p=np.asarray([r.get('rectified_points0',[]),r.get('rectified_points1',[])],np.float32)
        x=np.asarray(r.get('xyz_m',[]),np.float32);v=np.asarray(r.get('valid',[]),bool)
        w=np.asarray(r.get('scores',[]),np.float32);u=np.asarray(r.get('depth_error_per_px_m',[]),np.float32)
        if p.shape!=(2,23,2) or x.shape!=(23,3) or v.shape!=(23,) or w.shape!=(23,) or u.shape!=(23,):continue
        if not np.isfinite(p).all() or not np.isfinite(x).all() or not np.isfinite(w).all() or not np.isfinite(u).all():continue
        if not partial_support(v,w,x):continue
        pixels[i]=p[:,ORDER];xyz[i]=x[ORDER];scores[i]=np.where(v,w,0)[ORDER]
        sigma[i,:,2]=np.clip(u[ORDER],.03,.15);root_observed[i]=bool(v[[11,12]].all());supported[i]=True
        if root_observed[i]:roots[i]=x[[11,12]].mean(0)
        ground[i]=bool(root_observed[i] and floor and r.get('floor_id')==floor['id'])
    if floor:
        normal=np.asarray(floor['normal']);offset=floor['offset_m']
        for side,ids in enumerate(([17,18,19],[20,21,22])):
            selected=[ORDER.index(j) for j in ids];p=xyz[:,selected];height=p@normal+offset
            near=ground&(scores[:,selected]>.55).all(1)&(abs(height)<.04).all(1)
            for i in range(1,n):
                dt=grid[i]-grid[i-1]
                if 0<dt<=.35 and near[i] and near[i-1] and np.linalg.norm(p[i]-p[i-1],axis=1).max()/dt<.15:
                    contacts[i,side]=True;contacts[i-1,side]=True
    return dict(pixels=pixels,xyz=xyz,scores=scores,sigma=sigma,roots=roots,supported=supported,
                ground=ground,contacts=contacts,root_observed=root_observed)


def project_points(points,calibration):
    import torch
    rotation=torch.as_tensor(calibration['R0'],dtype=points.dtype,device=points.device)
    rect=points@rotation.T;out=[]
    for name in ('P0','P1'):
        p=torch.as_tensor(calibration[name],dtype=points.dtype,device=points.device)
        q=rect@p[:,:3].T+p[:,3];out.append(q[...,:2]/q[...,2:].clamp(min=.1))
    return torch.stack(out,1)


def refine(rig,params,rows,times,calibration,calibration_id,scale,floor=None,iterations=65):
    import torch
    import torch.nn.functional as F
    obs=observations(rows,times,calibration_id,floor);source=torch.as_tensor(params,dtype=torch.float32)
    if not obs['supported'].any():return source.numpy(),obs,{'applied':False}
    names=rig.model.character_torch.skeleton.joint_names;body_ids=[names.index(n) for n in BODY_NAMES]
    active=sorted(set([3,4,5,7,9,11,13,15,17]+list(range(24,68))))
    partial=torch.as_tensor(obs['supported']&~obs['root_observed'])
    values=source[:,active].clone().requires_grad_();shift=torch.zeros((len(params),3),requires_grad=True)
    optimizer=torch.optim.Adam([values,shift],lr=.015)
    # Unobserved pelvis translation comes from the prior and visible landmarks.
    with torch.no_grad():
        markers,joints=rig.markers(source)
        local=(torch.cat((joints[:,body_ids],markers),1)-joints[:,rig.root:rig.root+1])*scale*torch.tensor([1.,-1.,-1.])
        for i in range(len(params)):
            if obs['supported'][i] and not obs['root_observed'][i]:
                mask=obs['scores'][i]>.55
                obs['roots'][i]=np.median(obs['xyz'][i,mask]-local[i].numpy()[mask],axis=0)
    roots=torch.as_tensor(obs['roots']);weights=torch.as_tensor(obs['scores']);weight=weights[:,None,:]
    pixels=torch.as_tensor(obs['pixels']);xyz=torch.as_tensor(obs['xyz']);sigma=torch.as_tensor(obs['sigma'])
    flip=torch.tensor([1.,-1.,-1.]);contact=torch.as_tensor(obs['contacts']);ground=torch.as_tensor(obs['ground'])
    supported=torch.as_tensor(obs['supported']);interval=torch.as_tensor(np.maximum(np.diff(times),.05),dtype=torch.float32)
    def posed(q,translation):
        markers,joints=rig.markers(q)
        landmarks=torch.cat((joints[:,body_ids],markers),1)-joints[:,rig.root:rig.root+1]
        return landmarks*scale*flip+roots[:,None,:]+translation[:,None,:]
    def pixel_error(q,translation):
        err=torch.linalg.vector_norm(project_points(posed(q,translation),calibration)-pixels,dim=-1)
        return (err*weight).sum((1,2))/(2*weights.sum(1)).clamp(min=1)
    with torch.no_grad():before=pixel_error(source,shift).numpy()
    for _ in range(iterations):
        q=source.clone();q[:,active]=values;points=posed(q,shift)
        reprojection=(project_points(points,calibration)-pixels)/5
        loss=(F.smooth_l1_loss(reprojection,torch.zeros_like(reprojection),reduction='none').sum(-1)*weight).sum()/weight.sum().clamp(min=1)
        delta=(points-xyz)/sigma
        loss+=.25*(F.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none').sum(-1)*weights).sum()/weights.sum().clamp(min=1)
        loss+=.04*(values-source[:,active]).square().mean()+.05*(shift/.08).square().mean()
        if len(params)>1:
            valid_time=torch.as_tensor(np.diff(times)<=.35,dtype=torch.float32)
            velocity=(values[1:]-values[:-1])/interval[:,None]
            loss+=.0003*(velocity.square().mean(1)*valid_time).mean()
        if floor:
            heights=points@torch.as_tensor(floor['normal'],dtype=torch.float32)+float(floor['offset_m'])
            for side,ids in enumerate(([17,18,19],[20,21,22])):
                indices=[ORDER.index(j) for j in ids];h=heights[:,indices]
                loss+=2*((h/.03).square().mean(1)*contact[:,side]).mean()
                loss+=((torch.relu(-h-.01)/.03).square().mean(1)*ground).mean()
                if len(params)>1:
                    stable=contact[1:,side]&contact[:-1,side]
                    movement=(points[1:,indices]-points[:-1,indices])/.025
                    loss+=.3*(movement.square().mean((1,2))*stable).mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
        with torch.no_grad():
            values.copy_(torch.maximum(torch.minimum(values,rig.upper[active]),rig.lower[active]))
            # Partial views must not rotate the whole avatar to fit a few points.
            bounded=torch.maximum(torch.minimum(values,source[:,active]+.25),source[:,active]-.25)
            values[partial]=bounded[partial]
            for column,index in enumerate(active):
                if index in (3,4,5):values[partial,column]=source[partial,index]
            shift.clamp_(-.08,.08);shift[~supported]=0;values[~supported]=source[~supported][:,active]
    result=source.clone();result[:,active]=values.detach()
    with torch.no_grad():after=pixel_error(result,shift).numpy()
    accepted=obs['supported']&np.isfinite(after)&(after<=before+1)&(after<25)
    result[~torch.as_tensor(accepted)]=source[~torch.as_tensor(accepted)]
    roots_out=obs['roots'].copy();roots_out[accepted]+=shift.detach().numpy()[accepted]
    obs['roots']=roots_out;obs['refined']=accepted;obs['ground']&=accepted
    return result.numpy(),obs,{'applied':bool(accepted.any()),'before_px':before.tolist(),
                              'after_px':np.where(accepted,after,before).tolist(),'accepted':accepted.tolist()}


def ground_vertices(vertices,joints,root_id,scale,roots,floor,origin):
    camera=(np.asarray(vertices)-np.asarray(joints)[:,root_id:root_id+1,:3])*scale*np.array([1,-1,-1])+roots[:,None,:]
    world=camera@np.asarray(floor['camera_to_world']).T
    world[:,:,1]+=floor['offset_m'];world-=np.asarray(origin)
    return world


def partial_support(valid,scores,xyz):
    v=np.asarray(valid,bool);w=np.asarray(scores);x=np.asarray(xyz)
    if v.shape!=(23,) or w.shape!=(23,) or x.shape!=(23,3):return False
    if not np.isfinite(x).all() or not np.isfinite(w).all():return False
    mask=v&(w>.55)
    if v[[11,12]].all():return bool(mask.sum()>=4)
    # Feet alone cannot constrain the body. Require separated body observations.
    body=np.flatnonzero(mask[5:17])+5
    return bool(mask.sum()>=4 and len(body)>=2 and np.linalg.norm(np.ptp(x[body],axis=0))>=.25)
