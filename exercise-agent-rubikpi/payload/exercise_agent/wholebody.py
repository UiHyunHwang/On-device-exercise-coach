"""Additional replay landmarks, independent of the repetition counter."""
from pathlib import Path
import numpy as np
from .vision import Pose

class WholeBodyPose(Pose):
    backend='RTMW whole-body FP32 CPU'
    def __init__(self,root,threads=2):
        super().__init__(Path(root)/'models/rtmw_wholebody/end2end.onnx',refine=False,threads=threads)
    def observation(self,image,bbox):
        points,scores,ms=self(image,bbox)
        if points.shape!=(133,2) or scores.shape!=(133,) or not np.isfinite(points).all() or not np.isfinite(scores).all():
            raise ValueError('Invalid whole-body output')
        return {'points':points.round(2).tolist(),'scores':scores.round(3).tolist(),
                'model':'rtmw-dw-l-m-256x192','layout':'coco_wholebody_133'},ms

def detail_observations(rows,grid):
    """Return face and foot markers without bridging missing observations."""
    times=np.array([r['t'] for r in rows]);points=[];scores=[]
    for row in rows:
        body=np.asarray(row['points'],float);bs=np.asarray(row['scores'],float)
        p=np.zeros((11,2));s=np.zeros(11);p[:5]=body[:5];s[:5]=bs[:5]
        feet=body[[15,16]].copy();whole=row.get('wholebody')
        if whole:
            wp=np.asarray(whole.get('points'),float);ws=np.asarray(whole.get('scores'),float)
            if wp.shape==(133,2) and ws.shape==(133,) and np.isfinite(wp).all() and np.isfinite(ws).all():
                p=wp[[0,1,2,3,4,17,18,19,20,21,22]].copy();s=ws[[0,1,2,3,4,17,18,19,20,21,22]].copy()
                # Dense eye centres and nose tip refine the five head markers.
                for dst,ids in [(0,[53]),(1,list(range(65,71))),(2,list(range(59,65)))]:
                    if min(ws[ids])>=.45:p[dst]=wp[ids].mean(0);s[dst]=min(ws[ids])
                feet=wp[[15,16]].copy()
                scale=max(np.linalg.norm(body[5:17].max(0)-body[5:17].min(0)),1)
                for j,ankle in enumerate([15,16]):
                    if ws[ankle]<.45 or bs[ankle]<.35 or np.linalg.norm(wp[ankle]-body[ankle])>.08*scale:s[5+3*j:8+3*j]=0
        width,height=row['size'];clipped=(p[:,0]<width*.015)|(p[:,0]>width*.985)|(p[:,1]<height*.015)|(p[:,1]>height*.985)
        s=np.where(clipped| (s<.45),0,np.clip(s,0,1))
        # Express feet relative to the corresponding observed ankle.
        p[5:8]-=feet[0];p[8:11]-=feet[1]
        root=body[[11,12]].mean(0);p[:5]-=root
        points.append(p/(min(width,height)/2));scores.append(s)
    points=np.array(points);scores=np.array(scores);out=[];confidence=[]
    for t in grid:
        right=min(np.searchsorted(times,t),len(times)-1);left=max(0,right-1)
        if abs(times[right]-t)<1e-6:left=right
        dt=times[right]-times[left];alpha=(t-times[left])/dt if dt>0 else 0
        out.append(points[left]*(1-alpha)+points[right]*alpha)
        confidence.append(np.minimum(scores[left],scores[right]) if dt<=.35 else np.zeros(11))
    return np.asarray(out,np.float32),np.asarray(confidence,np.float32)

def contact_prior(rows,grid):
    """A stationary starting stance is a prior, not a measured ground plane."""
    times=np.array([r['t'] for r in rows]);contact=np.zeros((len(rows),2),bool)
    for side,ids in enumerate([[17,18,19],[20,21,22]]):
        points=np.zeros((len(rows),3,2));valid=np.zeros(len(rows),bool)
        for i,row in enumerate(rows):
            whole=row.get('wholebody',{});p=np.asarray(whole.get('points',[]));s=np.asarray(whole.get('scores',[]))
            if p.shape!=(133,2) or s.shape!=(133,) or not np.isfinite(p).all() or not np.isfinite(s).all():continue
            points[i]=p[ids]/(min(row['size'])/2);valid[i]=bool((s[ids]>=.55).all())
        if len(rows)<2 or not valid[:2].all():continue
        smooth=np.array([np.median(points[max(0,i-1):min(len(rows),i+2)],axis=0) if valid[max(0,i-1):min(len(rows),i+2)].all() else points[i] for i in range(len(rows))])
        velocity=np.linalg.norm(np.diff(smooth,axis=0),axis=-1).max(1)/np.maximum(np.diff(times),.001)
        if velocity[0]>.08:continue
        baseline=(smooth[:2,2]-smooth[:2,:2].mean(1)).mean(0)
        heel_vector=smooth[:,2]-smooth[:,:2].mean(1)
        stable=np.linalg.norm(heel_vector-baseline,axis=1)<.018
        contact[1:,side]=valid[1:]&valid[:-1]&stable[1:]&(velocity<.08)
        contact[0,side]=contact[1,side]
    out=[]
    for t in grid:
        right=min(np.searchsorted(times,t),len(times)-1);left=max(0,right-1)
        if abs(times[right]-t)<1e-6:left=right
        out.append(contact[left]&contact[right])
    return np.asarray(out,bool)
