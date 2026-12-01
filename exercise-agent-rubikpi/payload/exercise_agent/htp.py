"""Persistent W8A16 HTP runtime. No automatic CPU fallback."""
import ctypes as C
from pathlib import Path
import numpy as np
from .vision import Pose

class HTPSession:
    def __init__(self,root,context='pose_w8a16_v68.bin'):
        root=Path(root);self.lib=C.CDLL(str(root/'runtime/libpose_qnn.so'))
        self.lib.pose_create.argtypes=[C.c_char_p,C.c_char_p];self.lib.pose_create.restype=C.c_void_p
        self.lib.pose_error.restype=C.c_char_p
        self.lib.pose_output_dim.argtypes=[C.c_void_p,C.c_int,C.c_int];self.lib.pose_output_dim.restype=C.c_int
        self.lib.pose_output_name.argtypes=[C.c_void_p,C.c_int];self.lib.pose_output_name.restype=C.c_char_p
        ptr=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
        self.lib.pose_run.argtypes=[C.c_void_p,ptr,C.c_size_t,ptr,C.c_size_t,ptr,C.c_size_t]
        self.lib.pose_destroy.argtypes=[C.c_void_p]
        self.handle=self.lib.pose_create(str(root/'models/qnn'/context).encode(),str(root/'runtime/qnn/lib').encode())
        if not self.handle:raise RuntimeError(self.lib.pose_error().decode())
        self.outputs=[];self.names=[]
        for i in range(2):
            rank=self.lib.pose_output_dim(self.handle,i,-1)
            shape=[self.lib.pose_output_dim(self.handle,i,j) for j in range(rank)]
            self.outputs.append(np.empty(shape,np.float32));self.names.append(self.lib.pose_output_name(self.handle,i).decode())
        if sorted(a.size for a in self.outputs)!=[17*576,17*768]:raise RuntimeError('Unexpected SimCC dimensions')
    def run(self,unused,feed):
        x=np.ascontiguousarray(next(iter(feed.values())).transpose(0,2,3,1))
        a,b=self.outputs
        if self.lib.pose_run(self.handle,x,x.size,a,a.size,b,b.size):raise RuntimeError(self.lib.pose_error().decode())
        out=[]
        for v in sorted(self.outputs,key=lambda v:v.size):
            if v.shape[1]!=17:v=v.transpose(0,2,1)
            out.append(v.copy())
        return out
    def close(self):
        if self.handle:self.lib.pose_destroy(self.handle);self.handle=None

class HTPPose(Pose):
    def __init__(self,root,context='pose_w8a16_v68.bin'):
        self.session=HTPSession(root,context);self.kind='rtmpose';self.refine=False;self.flip=False
        self.name='input';self.size=(288,384)
