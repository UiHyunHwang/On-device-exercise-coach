"""Constrained MHR fitting to robust front/side measurements, never RGB images."""
import numpy as np

SCALE_IDS=[139,141,142,143,146,149,150]
COCO_PAIRS=[(5,6),(11,12),(5,7),(7,9),(11,13),(13,15),(6,8),(8,10),(12,14),(14,16),(5,11),(6,12)]
RIG_PAIRS=[('l_uparm','r_uparm'),('l_upleg','r_upleg'),('l_uparm','l_lowarm'),('l_lowarm','l_wrist'),('l_upleg','l_lowleg'),('l_lowleg','l_foot'),('r_uparm','r_lowarm'),('r_lowarm','r_wrist'),('r_upleg','r_lowleg'),('r_lowleg','r_foot'),('l_uparm','l_upleg'),('r_uparm','r_upleg')]

def fit_body(model,profile,iterations=100):
    import torch
    zero=torch.zeros(1,204);identity=torch.zeros(1,45)
    captures=profile.get('captures',{});front=captures.get('front',{});side=captures.get('side',{})
    info={'version':2,'personalized':False,'method':'neutral','warnings':[]}
    if any(c.get('version')!=2 or c.get('sample_count',0)<8 for c in [front,side]):
        info['warnings']=['Capture new front and side views to personalize body shape.'];return zero,identity,info
    if not all(np.isfinite(c.get('width_ratios',[])).all() and len(c.get('width_ratios',[]))==4 and c.get('height_px',0)>0 for c in [front,side]):raise ValueError('Invalid body measurements.')
    names=model.character_torch.skeleton.joint_names;pair_ids=[[names.index(a),names.index(b)] for a,b in RIG_PAIRS]
    with torch.no_grad():v0,j0=model(identity,zero,None)
    stature0=(v0[:,:,1].max()-v0[:,:,1].min()).item()
    # Fixed torso vertex rings avoid arms/hands being interpreted as body width.
    torso_names=['root','c_spine1','c_spine2','c_spine3']
    lbs=model.character_torch.linear_blend_skinning
    skin_indices=lbs.skin_indices;skin_weights=lbs.skin_weights
    body=torch.zeros(len(v0[0]),dtype=torch.bool)
    mass=torch.zeros(len(body))
    for name in torso_names:
        if name in names:mass+=torch.where(skin_indices==names.index(name),skin_weights,0).sum(-1)
    body=mass>.35
    shoulder=j0[0,[names.index('l_uparm'),names.index('r_uparm')],1].mean()
    hip=j0[0,[names.index('l_upleg'),names.index('r_upleg')],1].mean()
    rings=[]
    for f in [.35,.55,.8,1.0]:
        y=shoulder*(1-f)+hip*f;mask=body & ((v0[0,:,1]-y).abs()<3.5)
        if mask.sum()<8:raise RuntimeError('Too few torso cross sections for the MHR model.')
        rings.append(mask)
    def features(vertices,joints):
        stature=vertices[0,:,1].max()-vertices[0,:,1].min()
        widths=torch.stack([vertices[0,mask,axis].max()-vertices[0,mask,axis].min() for axis in [0,2] for mask in rings])/stature
        lengths=torch.stack([torch.linalg.vector_norm(joints[0,a,:3]-joints[0,b,:3]) for a,b in pair_ids])/stature
        return widths,lengths
    p=np.asarray(front['points']);scores=np.asarray(front['scores']);height=front['height_px']
    bone_target=torch.tensor([np.linalg.norm(p[a]-p[b])/height for a,b in COCO_PAIRS],dtype=torch.float32)
    bone_weight=torch.tensor([min(scores[a],scores[b]) for a,b in COCO_PAIRS],dtype=torch.float32)
    # Surface COCO hips/shoulders do not exactly coincide with MHR skeleton pivots.
    bone_weight[:2]*=.2
    target=torch.tensor(front['width_ratios']+side['width_ratios'],dtype=torch.float32)
    if torch.any(target<.05) or torch.any(target>.34):raise ValueError('Body width is outside the measurement range. Take another measurement.')
    coeff=torch.zeros(1,45,requires_grad=True);scales=torch.zeros(1,len(SCALE_IDS),requires_grad=True)
    opt=torch.optim.Adam([coeff,scales],lr=.035)
    before=features(v0,j0)[0];initial=float(torch.mean(torch.abs(before-target)/target))
    for _ in range(iterations):
        params=zero.clone();params[:,SCALE_IDS]=scales;verts,joints=model(coeff,params,None);widths,lengths=features(verts,joints)
        loss=((widths-target)/.04).square().mean()+.15*(((lengths-bone_target)/.04).square()*bone_weight).mean()
        loss+=.04*coeff.square().mean()+8*scales.square().mean()
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():coeff.clamp_(-1.5,1.5);scales.clamp_(-.10,.10)
    params=zero.clone();params[:,SCALE_IDS]=scales.detach();identity=coeff.detach()
    with torch.no_grad():v,j=model(identity,params,None);widths,lengths=features(v,j)
    residual=float(torch.mean(torch.abs(widths-target)/target));bound=bool((scales.abs()>.099).any() or (coeff.abs()>1.49).any())
    info.update(method='front_side_silhouette_and_joints',initial_width_error=initial,width_error=residual,at_bound=bound,
                measured_width_ratios=target.tolist(),fitted_width_ratios=widths.tolist(),scale_parameters=scales.detach()[0].tolist())
    if not np.isfinite(residual) or residual>.18 or residual>initial+.005:
        info['warnings']=['The measurements differ substantially from the model, so the avatar uses default proportions. Try again in fitted clothing.']
        return zero,torch.zeros(1,45),info
    info['personalized']=True
    if bound:info['warnings'].append('Some shape adjustments reached their limits. Those proportions were capped.')
    return params,identity,info
