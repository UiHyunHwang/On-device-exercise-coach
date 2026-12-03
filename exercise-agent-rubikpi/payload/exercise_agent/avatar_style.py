"""Reusable neutral sportswear materials, independent of measured motion."""
import numpy as np


def add_style(model,data,metadata):
    import torch
    identity=torch.as_tensor(data['identity']);q=torch.zeros_like(torch.as_tensor(data['parameters'][:1]));q[:,139:]=torch.as_tensor(data['parameters'][:1,139:])
    names=model.character_torch.skeleton.joint_names;skin=model.character_torch.linear_blend_skinning
    with torch.inference_mode():
        mesh,j=model(identity,q,None);v=mesh[0].numpy();j=j[0,:,:3].numpy()
        owner=skin.skin_indices.gather(1,skin.skin_weights.argmax(-1)[:,None])[:,0].numpy()
    labels=np.asarray([names[i] for i in owner]);materials=np.zeros(len(v),np.uint8)
    hips=j[[names.index('l_upleg'),names.index('r_upleg')],1].mean()
    neck=j[names.index('c_neck'),1]
    torso=np.array([s=='root' or s.startswith('c_spine') for s in labels])
    arms=np.array([s.startswith(('l_uparm','r_uparm','l_lowarm','r_lowarm')) for s in labels])
    legs=np.array([s.startswith(('l_upleg','r_upleg','l_lowleg','r_lowleg')) for s in labels])
    feet=np.array([s.startswith(('l_foot','r_foot','l_ball','r_ball','l_toe','r_toe','l_transversetarsal','r_transversetarsal')) for s in labels])
    hands=np.array([any(part in s for part in ('wrist','thumb','index','middle','ring','pinky','palm')) for s in labels])
    shoulders=np.array(['clavicle' in s for s in labels])
    materials[((v[:,1]>hips+2)&(v[:,1]<neck-1)&~hands)|arms|torso|shoulders]=1
    materials[legs|(torso&(v[:,1]<=hips+2))]=2
    ankles=j[[names.index('l_foot'),names.index('r_foot')],1].mean()
    materials[feet|(v[:,1]<ankles+.5)]=4
    head=j[names.index('c_head')];eyes=j[[names.index('l_eye'),names.index('r_eye')]].mean(0)
    hair=(labels=='c_head')&((v[:,1]>eyes[1]+3)|((v[:,2]<head[2])&(v[:,1]>eyes[1]-3)))
    materials[hair]=3
    palette=np.array([[.65,.48,.36],[.10,.12,.14],[.35,.30,.25],[.045,.035,.03],[.07,.075,.08]],np.float32)
    roughness=np.array([.55,.95,.95,.8,.85],np.float32)
    colors=palette[materials]
    grain=(np.sin(v[:,0]*4.1+v[:,1]*6.3+v[:,2]*3.2)*np.sin(v[:,1]*7.7))[:,None]
    colors=np.clip(colors+grain*np.where(materials[:,None]==0,.004,.008),0,1)
    output=dict(data,vertex_material=np.c_[colors,roughness[materials]].astype(np.float32))
    report=dict(metadata);report['render_style']='neutral_clothing_v1'
    report['style_note']='The avatar uses a generic head, long sleeves and trousers. Facial features and clothing textures are not reconstructed.'
    return output,report


def add_pose_surface(root,model,data,metadata):
    import torch,time
    from mhr import MHR
    if metadata.get('surface_correctives',{}).get('version')==1:return data,metadata
    started=time.monotonic();corrected=MHR.from_files(root/'models/mhr/assets',device='cpu',lod=3,wants_pose_correctives=True)
    corrected.requires_grad_(False)
    if corrected.pose_correctives_model is None:return data,dict(metadata,surface_correctives={'available':False})
    identity=torch.as_tensor(data['identity']);vertices=np.asarray(data['vertices'],np.float32).copy();maximum=0.
    with torch.inference_mode():
        for start in range(0,len(vertices),24):
            q=torch.as_tensor(data['parameters'][start:start+24]);a,ja=model(identity,q,None);b,jb=corrected(identity,q,None)
            if not torch.allclose(ja,jb,atol=1e-5,rtol=0):raise ValueError('Surface correction changed joints')
            delta=(b-a).numpy()/100*float(data['body_scale']);maximum=max(maximum,float(np.linalg.norm(delta,axis=-1).max()))
            if 'presentation_rotation' in data:delta=delta@np.asarray(data['presentation_rotation'])
            elif 'floor_rotation' in data:
                mask=np.asarray(data['ground_supported'])[start:start+len(delta)]
                delta[mask]=delta[mask]@np.diag([1.,-1.,-1.])@np.asarray(data['floor_rotation']).T
            vertices[start:start+len(delta)]+=delta
    if not np.isfinite(vertices).all():raise ValueError('Invalid corrected surface')
    return dict(data,vertices=vertices.astype(np.float16)),dict(metadata,surface_correctives=dict(version=1,joints_unchanged=True,max_displacement_m=maximum,seconds=time.monotonic()-started))
