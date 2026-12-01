"""Fit head and feet to image landmarks without moving body joints."""
import numpy as np

DETAIL_PARAMS=[24,25,26,27,28,29,54,55,56,57,58,63,64,65,66,67]

def rotate(q,v):
    import torch
    xyz=q[...,:3];uv=torch.linalg.cross(xyz,v)
    return v+2*(q[...,3:4]*uv+torch.linalg.cross(xyz,uv))

def states(model,params):
    import torch
    c=model.character_torch
    return c.joint_parameters_to_skeleton_state(c.model_parameters_to_joint_parameters(
        torch.cat((params,torch.zeros((len(params),117),dtype=params.dtype)),1)))

class DetailRig:
    def __init__(self,model,base,identity):
        import torch
        self.model=model;self.base=base;names=model.character_torch.skeleton.joint_names
        self.root=names.index('root');self.ankles=[names.index('l_foot'),names.index('r_foot')]
        self.soles=[names.index(n+'_transversetarsal') for n in ['l','r']]
        head=names.index('c_head')
        with torch.no_grad():
            state=states(model,base)[0];v,_=model(identity,base,None);v=v[0].numpy()
        pos=state[:,:3].numpy();h=pos[head];top=pos[names.index('c_head_null')]
        eye=[pos[names.index(n)] for n in ('l_eye','r_eye')]
        region=v[(v[:,1]>h[1]+.15*(top[1]-h[1]))&(v[:,1]<h[1]+.7*(top[1]-h[1]))&(abs(v[:,0]-h[0])<2.5)]
        nose=region[np.argmax(region[:,2])]
        ears=[]
        for sign in [1,-1]:
            candidates=v[(abs(v[:,1]-eye[0][1])<2.5)&(v[:,2]<eye[0][2]-2)&(v[:,2]>h[2]-4)]
            ears.append(candidates[np.argmax(sign*candidates[:,0])])
        markers=[nose,*eye,*ears];attachments=[head]*5
        for side,sign in [('l',1),('r',-1)]:
            ankle=pos[names.index(side+'_foot')];ball=pos[names.index(side+'_ball')]
            foot=v[(sign*v[:,0]>5)&(v[:,1]<ankle[1]+1)]
            toe=foot[np.argmax(foot[:,2])];heel=foot[np.argmin(foot[:,2])]
            lateral=foot[:,0].max() if sign==1 else foot[:,0].min()
            target=np.array([lateral,toe[1],ball[2]+.55*(toe[2]-ball[2])])
            small=foot[np.argmin(np.linalg.norm(foot-target,axis=1))]
            markers.extend([toe,small,heel]);attachments.extend([names.index(side+'_ball')]*2+[names.index(side+'_foot')])
        self.attachments=attachments;self.rest_markers=np.array(markers)
        selected=state[attachments];inverse=selected[:,3:7].clone();inverse[:,:3]*=-1
        self.local=rotate(inverse,torch.tensor(self.rest_markers)-selected[:,:3])/selected[:,7:8]
        inverse=state[self.soles,3:7].clone();inverse[:,:3]*=-1
        self.local_up=rotate(inverse,torch.tensor([[0.,1.,0.],[0.,1.,0.]]))
        self.lower=torch.full((204,),-float('inf'));self.upper=-self.lower
        limits=model.character_torch.parameter_limits
        for i,lo,hi in zip(limits.minmax_parameter_index.tolist(),limits.minmax_min.tolist(),limits.minmax_max.tolist()):
            if i<204:self.lower[i]=max(float(self.lower[i]),lo);self.upper[i]=min(float(self.upper[i]),hi)

    def markers(self,params,with_up=False,state=None):
        if state is None:state=states(self.model,params)
        selected=state[:,self.attachments]
        world=selected[:,:,:3]+rotate(selected[:,:,3:7],self.local[None].expand(len(params),-1,-1)*selected[:,:,7:8])
        if with_up:return world/100,state[:,:,:3]/100,rotate(state[:,self.soles,3:7],self.local_up[None].expand(len(params),-1,-1))
        return world/100,state[:,:,:3]/100

    def fit(self,params,observed,confidence,scale,times,exercise,previous=None,iterations=100,contact=None,stereo=None,stereo_weight=None):
        import torch
        source=torch.as_tensor(params,dtype=torch.float32);obs=torch.as_tensor(observed);weights=torch.as_tensor(confidence).clone()
        supported=np.stack([(confidence[:,:5]>0).sum(1)>=3,(confidence[:,5:8]>0).all(1),(confidence[:,8:11]>0).all(1)],1)
        sw=torch.zeros((len(params),11)) if stereo_weight is None else torch.as_tensor(stereo_weight,dtype=torch.float32)
        stereo_supported=np.stack([(sw[:,:5].numpy()>.55).sum(1)>=3,(sw[:,5:8].numpy()>.55).all(1),(sw[:,8:11].numpy()>.55).all(1)],1)
        supported |= stereo_supported
        for k,(lo,hi) in enumerate([(0,5),(5,8),(8,11)]):weights[~supported[:,k],lo:hi]=0
        values=source[:,DETAIL_PARAMS].clone()
        if previous is not None:values[:]=torch.as_tensor(previous)[DETAIL_PARAMS]
        values.requires_grad_();optimizer=torch.optim.Adam([values],lr=.035)
        scale=torch.as_tensor(scale).clamp(min=.05);factor=scale[:,None,None]*torch.tensor([1.,-1.])
        target=source[:,DETAIL_PARAMS].clone();target[:]=self.base[0,DETAIL_PARAMS]
        temporal=torch.as_tensor(np.clip(.1/np.maximum(np.diff(times),.025),.15,4),dtype=torch.float32)
        for _ in range(iterations):
            q=source.clone();q[:,DETAIL_PARAMS]=values;markers,joints,up=self.markers(q,with_up=True)
            relative=markers.clone();relative[:,:5]-=joints[:,self.root:self.root+1]
            relative[:,5:8]-=joints[:,self.ankles[0]:self.ankles[0]+1]
            relative[:,8:11]-=joints[:,self.ankles[1]:self.ankles[1]+1]
            projected=relative[:,:,:2]*factor
            loss=values.sum()*0
            for k,(lo,hi,length) in enumerate([(0,5,.12),(5,8,.20),(8,11,.20)]):
                w=weights[:,lo:hi];delta=(projected[:,lo:hi]-obs[:,lo:hi])/(scale[:,None,None]*length)
                if k==0:
                    offset=(delta*w[:,:,None]).sum(1)/w.sum(1).clamp(min=1)[:,None]
                    delta=delta-offset[:,None];loss+=.03*(offset.square().sum(1)*torch.as_tensor(supported[:,0])).mean()
                loss+=(delta.square().sum(-1)*w).sum()/w.sum().clamp(min=1)
                if stereo is not None:
                    measured=torch.as_tensor(stereo[:,lo:hi],dtype=torch.float32)
                    w3=sw[:,lo:hi]*torch.as_tensor(stereo_supported[:,k,None])
                    delta3=(relative[:,lo:hi]-measured)/length
                    if k==0:
                        offset3=(delta3*w3[:,:,None]).sum(1)/w3.sum(1).clamp(min=1)[:,None]
                        delta3=delta3-offset3[:,None]
                    loss+=4*(delta3.square().sum(-1)*w3).sum()/w3.sum().clamp(min=1)
            loss+=.025*(values-target).square().mean()
            # Stationary stance only. Moving heels must remain free to lift.
            if exercise=='squat':
                for side in range(2):
                    missing=torch.as_tensor(~supported[:,side+1])
                    strength=.24*missing.float()
                    if contact is not None:strength+=2*torch.as_tensor(contact[:,side]).float()
                    strength*=torch.as_tensor(~stereo_supported[:,side+1])
                    loss+=(strength*(1-up[:,side,1])).mean()
            if len(values)>1:loss+=.08*((values[1:]-values[:-1]).square().mean(1)*temporal).mean()
            if previous is not None:loss+=.02*(values[0]-torch.as_tensor(previous)[DETAIL_PARAMS]).square().mean()
            loss.backward();optimizer.step();optimizer.zero_grad()
            with torch.no_grad():values.copy_(torch.maximum(torch.minimum(values,self.upper[DETAIL_PARAMS]),self.lower[DETAIL_PARAMS]))
        result=source.clone();result[:,DETAIL_PARAMS]=values.detach()
        return result,supported
