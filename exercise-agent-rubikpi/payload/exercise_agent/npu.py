"""Persistent QNN/Hexagon inference. Errors never silently fall back to CPU."""
import atexit,weakref
import ctypes as C,os,threading
from pathlib import Path
import cv2,numpy as np
from .vision import Pose

_sessions=weakref.WeakSet()

def _close_sessions():
    # Release HTP contexts before the vendor library's process-exit cleanup.
    for session in list(_sessions):session.close()

atexit.register(_close_sessions)

class NPUSession:
    backend='QNN HTP v68'
    def __init__(self,root,context):
        root=Path(root);runtime=root/'runtime/qnn'
        os.environ.setdefault('ADSP_LIBRARY_PATH',str(runtime/'dsp'))
        self.lock=threading.RLock();self.handle=None
        # Load the matching stub before the backend; system QAIRT may be a different version.
        self.stub=C.CDLL(str(runtime/'lib/libQnnHtpV68Stub.so'),mode=C.RTLD_GLOBAL)
        self.lib=C.CDLL(str(root/'runtime/libnpu_qnn.so'))
        self.lib.npu_create.argtypes=[C.c_char_p,C.c_char_p];self.lib.npu_create.restype=C.c_void_p
        self.lib.npu_error.restype=C.c_char_p
        self.lib.npu_dim.argtypes=[C.c_void_p,C.c_int,C.c_int];self.lib.npu_dim.restype=C.c_int
        self.lib.npu_output_count.argtypes=[C.c_void_p];self.lib.npu_output_count.restype=C.c_int
        self.lib.npu_name.argtypes=[C.c_void_p,C.c_int];self.lib.npu_name.restype=C.c_char_p
        self.lib.npu_destroy.argtypes=[C.c_void_p]
        fp=C.POINTER(C.c_float)
        self.lib.npu_run.argtypes=[C.c_void_p,fp,C.c_size_t,C.POINTER(fp),C.POINTER(C.c_size_t),C.c_size_t]
        self.lib.npu_run.restype=C.c_int
        self.handle=self.lib.npu_create(str(root/'models/npu'/context).encode(),str(runtime/'lib').encode())
        if not self.handle:raise RuntimeError('Could not initialize the NPU model: '+self.lib.npu_error().decode())
        try:
            self.input_shape=self.shape(-1);self.outputs=[];self.names=[]
            for i in range(self.lib.npu_output_count(self.handle)):
                self.outputs.append(np.empty(self.shape(i),np.float32));self.names.append(self.lib.npu_name(self.handle,i).decode())
        except Exception:self.close();raise
        _sessions.add(self)
    def shape(self,i):
        return tuple(self.lib.npu_dim(self.handle,i,j) for j in range(self.lib.npu_dim(self.handle,i,-1)))
    def run(self,tensor):
        x=np.ascontiguousarray(tensor,dtype=np.float32)
        if x.shape!=self.input_shape:raise ValueError(f'NPU input size mismatch: {x.shape}, {self.input_shape}')
        with self.lock:
            if not self.handle:raise RuntimeError('The NPU session is closed.')
            fp=C.POINTER(C.c_float);ptrs=(fp*len(self.outputs))(*(a.ctypes.data_as(fp) for a in self.outputs));sizes=(C.c_size_t*len(self.outputs))(*(a.size for a in self.outputs))
            if self.lib.npu_run(self.handle,x.ctypes.data_as(fp),x.size,ptrs,sizes,len(self.outputs)):
                raise RuntimeError('NPU inference failed: '+self.lib.npu_error().decode())
            return [a.copy() for a in self.outputs]
    def close(self):
        with self.lock:
            if self.handle:self.lib.npu_destroy(self.handle);self.handle=None
    def __del__(self):
        if getattr(self,'handle',None):self.close()

def dark_decode(hm,size):
    """Bounded DARK heatmap refinement; only decoding runs on the CPU."""
    k,h,w=hm.shape;flat=hm.reshape(k,-1);idx=flat.argmax(-1)
    points=np.stack([idx%w,idx//w],-1).astype(np.float32)
    for j,(x,y) in enumerate(points.astype(int)):
        a=np.log(np.maximum(cv2.GaussianBlur(hm[j],(11,11),0),1e-10))
        if 1<x<w-2 and 1<y<h-2:
            grad=np.array([.5*(a[y,x+1]-a[y,x-1]),.5*(a[y+1,x]-a[y-1,x])])
            xy=.25*(a[y+1,x+1]-a[y-1,x+1]-a[y+1,x-1]+a[y-1,x-1])
            hessian=np.array([[.25*(a[y,x+2]-2*a[y,x]+a[y,x-2]),xy],
                              [xy,.25*(a[y+2,x]-2*a[y,x]+a[y-2,x])]])
            if np.linalg.det(hessian)>1e-8 and np.trace(hessian)<0:
                points[j]+=np.clip(-np.linalg.solve(hessian,grad),-1,1)
    return points*np.array(size)/[w,h],flat.max(-1)

class NPUPose(Pose):
    backend='QNN HTP v68'
    def __init__(self,root,context='pose_l_w8a8.bin'):
        self.npu=NPUSession(root,context);self.kind='rtmpose';self.refine=False;self.flip=False;self.name='input'
        n,h,w,c=self.npu.input_shape
        if n!=1 or c!=3:raise ValueError('Unexpected input format for the NPU pose model.')
        self.size=(w,h);self.session=self
        if 'hrnet' in context:self.kind='hrnet';self.refine=True
    def run(self,unused,feed):
        outputs=self.npu.run(next(iter(feed.values())).transpose(0,2,3,1))
        if self.kind=='hrnet':
            return [outputs[0] if outputs[0].shape[1]==17 else outputs[0].transpose(0,3,1,2)]
        byname=dict(zip(self.npu.names,outputs));ordered=[byname[n] for n in ['simcc_x','simcc_y']]
        return [v if v.shape[1]==17 else v.transpose(0,2,1) for v in ordered]
    def decode(self,outputs,refine=None):
        if self.kind!='hrnet':return super().decode(outputs,refine)
        return dark_decode(outputs[0][0],self.size)
    def close(self):self.npu.close()

class NPUDetector:
    backend='QNN HTP v68'
    def __init__(self,root,context='detector_w8a8.bin'):
        self.npu=NPUSession(root,context);self.size=416
        grids=[];strides=[]
        for s in (8,16,32):
            x,y=np.meshgrid(np.arange(416//s),np.arange(416//s));grids.append(np.stack([x,y],-1).reshape(-1,2));strides.extend([s]*x.size)
        self.grid=np.concatenate(grids);self.strides=np.asarray(strides)[:,None]
    def __call__(self,image):
        h,w=image.shape[:2];r=min(self.size/h,self.size/w)
        tensor=np.full((1,self.size,self.size,3),114,np.float32);small=cv2.resize(image,(int(w*r),int(h*r)));tensor[0,:small.shape[0],:small.shape[1]]=small
        outputs=self.npu.run(tensor);byname={n.lstrip('_'):v for n,v in zip(self.npu.names,outputs)}
        reg=byname['1122'].reshape(-1,4);obj=byname['1121'].reshape(-1);cls=byname['1119'].reshape(-1,80)
        scores=obj*cls[:,0];keep=scores>.55;scores=scores[keep]
        p=reg[keep].copy();p[:,:2]=(p[:,:2]+self.grid[keep])*self.strides[keep];p[:,2:4]=np.exp(np.clip(p[:,2:4],-20,20))*self.strides[keep]
        boxes=np.concatenate([p[:,:2]-p[:,2:4]/2,p[:,2:4]],1)/r
        ids=cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),.55,.45);out=[]
        for i in np.asarray(ids).reshape(-1):
            x,y,bw,bh=boxes[i]
            if bh>=max(80,.12*h):out.append([float(x),float(y),float(x+bw),float(y+bh),float(scores[i])])
        return out
    def close(self):self.npu.close()
