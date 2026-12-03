"""Model-contract based pose inference. All geometry is restored to source pixels."""
import time
from pathlib import Path
import cv2
import numpy as np

JOINTS = ['nose','left_eye','right_eye','left_ear','right_ear','left_shoulder',
          'right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist',
          'left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle']
FLIP = [0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15]
TRIPLES = {'left_elbow':(5,7,9), 'right_elbow':(6,8,10),
           'left_knee':(11,13,15), 'right_knee':(12,14,16),
           'left_hip':(5,11,13), 'right_hip':(6,12,14)}
EDGES = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]

def angle(a,b,c):
    p=np.asarray([a,b,c],dtype=np.float64)
    if p.ndim!=2 or p.shape[0]!=3 or p.shape[1] not in (2,3) or not np.isfinite(p).all():return None
    u,v=p[0]-p[1],p[2]-p[1]
    n=np.linalg.norm(u)*np.linalg.norm(v)
    if n<1e-6:return None
    cross=abs(u[0]*v[1]-u[1]*v[0]) if p.shape[1]==2 else np.linalg.norm(np.cross(u,v))
    return float(np.degrees(np.arctan2(cross,np.dot(u,v))))


def session(path, threads=3):
    import onnxruntime as ort
    opts=ort.SessionOptions();opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    opts.add_session_config_entry('session.inter_op.allow_spinning','0')
    return ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])

def crop(image, bbox, size, padding=1.25):
    x1,y1,x2,y2=map(float,bbox);center=np.array([(x1+x2)/2,(y1+y2)/2],np.float32)
    scale=np.array([max(2,x2-x1),max(2,y2-y1)],np.float32)*padding
    w,h=size
    if scale[0]/scale[1] > w/h: scale[1]=scale[0]*h/w
    else: scale[0]=scale[1]*w/h
    mat=np.array([[w/scale[0],0,w/2-center[0]*w/scale[0]],
                  [0,h/scale[1],h/2-center[1]*h/scale[1]]],np.float32)
    return cv2.warpAffine(image,mat,(w,h)),center,scale

def peaks(values, refine=False):
    idx=values.argmax(-1);scores=values.max(-1);coords=idx.astype(np.float32)
    if refine:
        # Sub-bin estimate of the maximum; bounded so flat/noisy peaks cannot jump.
        y=np.log(np.maximum(values,1e-9));flat=y.reshape(-1,y.shape[-1]);ii=idx.ravel()
        row=np.arange(len(ii));im=np.clip(ii-1,0,flat.shape[1]-1);ip=np.clip(ii+1,0,flat.shape[1]-1)
        den=flat[row,im]-2*flat[row,ii]+flat[row,ip]
        good=(ii>0)&(ii<flat.shape[1]-1)&(den < -1e-6)
        off=np.zeros(len(ii),np.float32)
        off[good]=np.clip(.5*(flat[row,im][good]-flat[row,ip][good])/den[good],-.5,.5)
        coords+=off.reshape(idx.shape)
    return coords,scores

class Pose:
    def __init__(self, path, kind='rtmpose', refine=True, flip=False, threads=3):
        self.session=session(path,threads);self.kind=kind;self.refine=refine;self.flip=flip
        self.name=self.session.get_inputs()[0].name
        shape=self.session.get_inputs()[0].shape;self.size=(int(shape[3]),int(shape[2]))
    def tensor(self,image,bbox):
        img,center,scale=crop(image,bbox,self.size)
        # The downloaded SDK pipeline.json explicitly declares to_rgb=true.
        img=img[:,:,::-1].astype(np.float32)
        img=(img-np.array([123.675,116.28,103.53],np.float32))/np.array([58.395,57.12,57.375],np.float32)
        return np.ascontiguousarray(img.transpose(2,0,1)[None]),center,scale
    def decode(self,outputs,refine=None):
        refine=self.refine if refine is None else refine
        if self.kind=='rtmpose':
            x,sx=peaks(outputs[0],refine);y,sy=peaks(outputs[1],refine)
            return np.stack([x,y],-1)[0]/2, np.minimum(sx,sy)[0]
        hm=outputs[0][0];k,h,w=hm.shape;flat=hm.reshape(k,-1)
        idx=flat.argmax(-1);pts=np.stack([idx%w,idx//w],-1).astype(np.float32)
        if refine:
            for j,(x,y) in enumerate(pts.astype(int)):
                if 1<x<w-1 and 1<y<h-1:
                    pts[j]+=.25*np.sign([hm[j,y,x+1]-hm[j,y,x-1],hm[j,y+1,x]-hm[j,y-1,x]])
        return pts*np.array(self.size)/[w,h],flat.max(-1)
    def predict_tensor(self,tensor,center,scale):
        outputs=self.session.run(None,{self.name:tensor})
        pts,scores=self.decode(outputs)
        if self.flip:
            flipped=self.session.run(None,{self.name:np.ascontiguousarray(tensor[:,:,:,::-1])})
            fp,fs=self.decode(flipped);fp=fp[FLIP];fs=fs[FLIP];fp[:,0]=self.size[0]-1-fp[:,0]
            pts=(pts+fp)/2;scores=np.minimum(scores,fs)
        pts=pts/np.array(self.size)*scale+center-scale/2
        return pts.astype(np.float32),scores.astype(np.float32)

    def __call__(self,image,bbox):
        started=time.monotonic()
        points,scores=self.predict_tensor(*self.tensor(image,bbox))
        return points,scores,(time.monotonic()-started)*1000

class Detector:
    def __init__(self,path,threads=2):
        self.session=session(path,threads);i=self.session.get_inputs()[0];self.name=i.name
        self.size=int(i.shape[-1])
    def __call__(self,image):
        h,w=image.shape[:2];r=min(self.size/h,self.size/w)
        padded=np.full((self.size,self.size,3),114,np.uint8)
        small=cv2.resize(image,(int(w*r),int(h*r)));padded[:small.shape[0],:small.shape[1]]=small
        inp=np.ascontiguousarray(padded.transpose(2,0,1)[None],dtype=np.float32)
        outputs=self.session.run(None,{self.name:inp});pred=outputs[0]
        if pred.shape[-1]==5:
            rows=pred[0]
            return [np.r_[row[:4]/r,row[4]].tolist() for row in rows
                    if row[4]>.55 and (row[3]-row[1])/r>=max(80,.12*h)]
        grids=[];strides=[]
        for s in [8,16,32]:
            x,y=np.meshgrid(np.arange(self.size//s),np.arange(self.size//s))
            grids.append(np.stack([x,y],-1).reshape(-1,2));strides.extend([s]*x.size)
        grid=np.concatenate(grids);st=np.array(strides)[:,None];p=pred[0].copy()
        p[:,:2]=(p[:,:2]+grid)*st;p[:,2:4]=np.exp(p[:,2:4])*st
        scores=p[:,4]*p[:,5];keep=scores>.55;p=p[keep];scores=scores[keep]
        boxes=np.concatenate([p[:,:2]-p[:,2:4]/2,p[:,2:4]],1)/r
        ids=cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),.55,.45)
        out=[]
        for i in np.asarray(ids).reshape(-1):
            x,y,bw,bh=boxes[i]
            if bh>=max(80,.12*h):out.append([float(x),float(y),float(x+bw),float(y+bh),float(scores[i])])
        return out
