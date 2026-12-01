"""Optional cosmetic torso adjustment, independent of measured joint angles."""
import numpy as np


def apply_appearance(model,data,metadata,appearance):
    import torch
    amount=float(np.clip(appearance.get('waist_slimming',0),0,.15))
    if not amount and 'appearance_base_vertices' not in data:return data,metadata
    source=np.asarray(data.get('appearance_base_vertices',data['vertices']))
    output=dict(data);result=dict(metadata)
    identity=torch.as_tensor(data['identity'],dtype=torch.float32)
    params=torch.as_tensor(data['parameters'],dtype=torch.float32)
    neutral=torch.zeros_like(params[:1]);neutral[:,139:]=params[:1,139:]
    names=model.character_torch.skeleton.joint_names
    root=names.index('root');neck=names.index('c_neck')
    shoulders=[names.index('l_uparm'),names.index('r_uparm')]
    hips=[names.index('l_upleg'),names.index('r_upleg')]
    skin=model.character_torch.linear_blend_skinning
    with torch.inference_mode():
        rest,j=model(identity,neutral,None)
        low=j[0,hips,1].mean();high=j[0,shoulders,1].mean()
        height=(rest[0,:,1]-low)/(high-low)
        mass=sum(torch.where(skin.skin_indices==names.index(n),skin.skin_weights,0).sum(-1)
                 for n in ('root','c_spine0','c_spine1','c_spine2','c_spine3'))
        def ramp(x):
            x=x.clamp(0,1);return x*x*(3-2*x)
        weights=((mass-.2)/.8).clamp(0,1)*torch.exp(-.5*((height-.35)/.24).square())
        weights*=ramp(height/.15)*ramp((.95-height)/.25)
        vertices=source.astype(np.float32).copy()
        physical_scale=float(data['body_scale'])/100
        for start in range(0,len(params),24):
            v,j=model(identity,params[start:start+24],None);j=j[:,:,:3]
            up=torch.nn.functional.normalize(j[:,neck]-j[:,root],dim=-1)
            across=j[:,shoulders[0]]-j[:,shoulders[1]]
            across=torch.nn.functional.normalize(across-(across*up).sum(-1,keepdim=True)*up,dim=-1)
            basis=torch.stack((across,up,torch.linalg.cross(across,up)),dim=-1)
            local=(v-j[:,root:root+1])@basis
            center=(local*weights[None,:,None]).sum(1)/weights.sum().clamp(min=1)
            delta=-(local-center[:,None])*weights[None,:,None]*torch.tensor([amount,0.,amount*1.25])
            delta=(delta@basis.transpose(1,2)).numpy()*physical_scale
            if 'presentation_rotation' in data:delta=delta@np.asarray(data['presentation_rotation'])
            elif 'floor_rotation' in data:
                mask=np.asarray(data['ground_supported'])[start:start+len(delta)]
                delta[mask]=delta[mask]@np.diag([1.,-1.,-1.])@np.asarray(data['floor_rotation']).T
            vertices[start:start+len(delta)]+=delta
    output.update(vertices=vertices.astype(source.dtype),appearance_base_vertices=source)
    result['appearance']={'waist_slimming':amount,'mode':'cosmetic_torso_only','joint_angles_unchanged':True}
    return output,result
