"""Cached shape evaluation and FP32 Adreno skinning for a fixed identity."""
import ctypes as C
from pathlib import Path
import numpy as np


def normalize(q):
    return q/np.maximum(np.sqrt((q*q).sum(-1, keepdims=True)), 1e-12)


def multiply(a, b):
    x,y,z,w=np.moveaxis(a,-1,0); X,Y,Z,W=np.moveaxis(b,-1,0)
    return np.stack((w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W,w*W-x*X-y*Y-z*Z),-1)


def rotate(q, v):
    cross=np.cross(q[...,:3],v)
    return v+2*(q[...,3:]*cross+np.cross(q[...,:3],cross))


def compose(a,b):
    qa,qb=normalize(a[...,3:7]),normalize(b[...,3:7])
    return np.concatenate((a[...,:3]+a[...,7:]*rotate(qa,b[...,:3]),multiply(qa,qb),a[...,7:]*b[...,7:]),-1)


class OpenCLSkin:
    def __init__(self, indices, weights):
        self.lib=C.CDLL('libOpenCL.so.1');self.buffers=[];self.context=self.queue=self.program=self.kernel=None
        def fn(name,result,args):
            f=getattr(self.lib,name);f.restype=result;f.argtypes=args;return f
        p,i,u,z=C.c_void_p,C.c_int,C.c_uint,C.c_size_t
        self.release_mem=fn('clReleaseMemObject',i,[p])
        self.create_buffer=fn('clCreateBuffer',p,[p,C.c_ulong,z,p,C.POINTER(i)])
        self.set_arg=fn('clSetKernelArg',i,[p,u,z,p])
        self.enqueue=fn('clEnqueueNDRangeKernel',i,[p,p,u,p,C.POINTER(z),p,u,p,p])
        self.read=fn('clEnqueueReadBuffer',i,[p,p,u,z,z,p,u,p,p])
        self.write=fn('clEnqueueWriteBuffer',i,[p,p,u,z,z,p,u,p,p])
        try:
            count=u();self.check(fn('clGetPlatformIDs',i,[u,C.POINTER(p),C.POINTER(u)])(0,None,C.byref(count)))
            platforms=(p*count.value)();self.check(self.lib.clGetPlatformIDs(count,platforms,None))
            device=p()
            self.check(fn('clGetDeviceIDs',i,[p,C.c_ulong,u,C.POINTER(p),C.POINTER(u)])(platforms[0],4,1,C.byref(device),None))
            name=C.create_string_buffer(256)
            self.check(fn('clGetDeviceInfo',i,[p,u,z,p,C.POINTER(z)])(device,0x102B,256,name,None))
            self.name=name.value.decode()
            if 'Adreno' not in self.name:raise RuntimeError('Adreno GPU required: '+self.name)
            error=i()
            self.context=fn('clCreateContext',p,[p,u,C.POINTER(p),p,p,C.POINTER(i)])(None,1,C.byref(device),None,None,C.byref(error));self.check(error.value)
            self.queue=fn('clCreateCommandQueue',p,[p,p,C.c_ulong,C.POINTER(i)])(self.context,device,0,C.byref(error));self.check(error.value)
            source=b'''__kernel void skin(__global const float4 *rest, __global const int *ids,
                __global const float *weights, __global const float *bones, __global float4 *out, int n){
                int index=get_global_id(0), v=index%n, frame=index/n;
                float3 point=rest[v].xyz; float3 result=(float3)(0);
                for(int a=0;a<4;++a){int b=(frame*127+ids[v*4+a])*12;
                    float3 q=(float3)(dot(vload3(0,bones+b),point)+bones[b+3],
                        dot(vload3(0,bones+b+4),point)+bones[b+7],dot(vload3(0,bones+b+8),point)+bones[b+11]);
                    result+=weights[v*4+a]*q;}
                out[index]=(float4)(result*(float3)(.01f,-.01f,-.01f),0.f);
            }'''
            strings=(C.c_char_p*1)(source)
            self.program=fn('clCreateProgramWithSource',p,[p,u,C.POINTER(C.c_char_p),p,C.POINTER(i)])(self.context,1,strings,None,C.byref(error));self.check(error.value)
            status=fn('clBuildProgram',i,[p,u,C.POINTER(p),C.c_char_p,p,p])(self.program,1,C.byref(device),b'-cl-std=CL1.2',None,None)
            if status:
                log=C.create_string_buffer(8192)
                fn('clGetProgramBuildInfo',i,[p,p,u,z,p,C.POINTER(z)])(self.program,device,0x1183,8192,log,None)
                raise RuntimeError(log.value.decode())
            self.kernel=fn('clCreateKernel',p,[p,C.c_char_p,C.POINTER(i)])(self.program,b'skin',C.byref(error));self.check(error.value)
            self.n=len(indices);self.batch=32
            self.rest=self.buffer(np.zeros((self.n,4),np.float32))
            self.ids=self.buffer(np.ascontiguousarray(indices,np.int32));self.weights=self.buffer(np.ascontiguousarray(weights,np.float32))
            self.bones=self.buffer(np.zeros((self.batch,127,3,4),np.float32))
            self.output=self.buffer(np.zeros((self.batch,self.n,4),np.float32))
            for index,handle in enumerate((self.rest,self.ids,self.weights,self.bones,self.output)):
                value=p(handle);self.check(self.set_arg(self.kernel,index,C.sizeof(p),C.byref(value)))
            n=i(self.n);self.check(self.set_arg(self.kernel,5,C.sizeof(n),C.byref(n)))
        except Exception:
            self.close();raise

    @staticmethod
    def check(code):
        if code:raise RuntimeError(f'OpenCL error {code}')

    def buffer(self, values):
        error=C.c_int();handle=self.create_buffer(self.context,1|32,values.nbytes,C.c_void_p(values.ctypes.data),C.byref(error))
        self.check(error.value);self.buffers.append(handle);return handle

    def set_shape(self, rest):
        data=np.ascontiguousarray(np.c_[rest,np.zeros(len(rest))],np.float32)
        self.check(self.write(self.queue,self.rest,1,0,data.nbytes,C.c_void_p(data.ctypes.data),0,None,None))

    def run(self, matrices):
        data=np.ascontiguousarray(matrices,np.float32)
        if len(data)>self.batch:raise ValueError('GPU skin batch too large')
        self.check(self.write(self.queue,self.bones,1,0,data.nbytes,C.c_void_p(data.ctypes.data),0,None,None))
        size=(C.c_size_t*1)(len(data)*self.n)
        self.check(self.enqueue(self.queue,self.kernel,1,None,size,None,0,None,None))
        out=np.empty((len(data),self.n,4),np.float32)
        self.check(self.read(self.queue,self.output,1,0,out.nbytes,C.c_void_p(out.ctypes.data),0,None,None))
        return out[...,:3].copy()

    def close(self):
        for buffer in self.buffers:self.release_mem(buffer)
        self.buffers=[]
        for name,attribute in [('clReleaseKernel','kernel'),('clReleaseProgram','program'),('clReleaseCommandQueue','queue'),('clReleaseContext','context')]:
            value=getattr(self,attribute,None)
            if value:
                f=getattr(self.lib,name);f.argtypes=[C.c_void_p];f(value);setattr(self,attribute,None)


class CachedMesh:
    def __init__(self, root, gpu=True):
        root=Path(root)
        self.data=dict(np.load(root/'models/instanthmr/mesh-constants.npz'))
        self.rig=dict(np.load(root/'models/mhr/assets/rig.npz'))
        parents=self.rig['joint_parents'];chains=[]
        for joint in range(len(parents)):
            chain=[joint]
            while parents[chain[-1]]>=0:chain.append(int(parents[chain[-1]]))
            chains.append(chain[::-1])
        self.levels=[]
        for level in range(10):
            partner=np.arange(len(parents));active=np.zeros(len(parents),bool)
            for chain in chains:
                n=len(chain)-1
                if (n>>level)&1:partner[chain[n]]=chain[((n>>level)<<level)-1];active[chain[n]]=True
            if not active.any():break
            self.levels.append((partner,active))
        self.identity=None;self.gpu=OpenCLSkin(self.data['skin_joint'],self.data['skin_weight']) if gpu else None

    def evaluate(self, params, shape):
        if self.identity is None or not np.array_equal(self.identity,shape):
            if len(shape)!=1:raise ValueError('A fixed identity is required')
            self.identity=shape.copy()
            self.rest=self.data['base_shape']+(shape@self.data['shape_vectors'].reshape(45,-1)).reshape(-1,3)
            if self.gpu:self.gpu.set_shape(self.rest)
        jp=(params@self.rig['parameter_transform'][:,:204].T).reshape(-1,127,7)
        sine,cosine=np.sin(jp[...,3:6]/2),np.cos(jp[...,3:6]/2)
        sr,sp,sy=np.moveaxis(sine,-1,0);cr,cp,cy=np.moveaxis(cosine,-1,0)
        q=np.stack((sr*cp*cy-cr*sp*sy,cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy,cr*cp*cy+sr*sp*sy),-1)
        q=multiply(self.rig['joint_prerotations'],q)
        state=np.concatenate((jp[...,:3]+self.rig['joint_offsets'],q,np.exp(np.float32(np.log(2))*jp[...,6:])),axis=-1)
        for partner,active in self.levels:state=np.where(active[:,None],compose(state[:,partner],state),state)
        bone=compose(state,self.rig['inverse_bind_pose']);x,y,z,w=np.moveaxis(normalize(bone[...,3:7]),-1,0)
        rotation=np.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),
                           2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).reshape(-1,127,3,3)*bone[...,7:,None]
        matrices=np.concatenate((rotation,bone[...,:3,None]),-1)
        if self.gpu:
            vertices=np.concatenate([self.gpu.run(matrices[i:i+32]) for i in range(0,len(params),32)])
        else:
            selected=matrices[:,self.data['skin_joint']]
            moved=(selected[...,:3]*self.rest[None,:,None,None,:]).sum(-1)+selected[...,3]
            vertices=(moved*self.data['skin_weight'][None,:,:,None]).sum(2)*np.array([.01,-.01,-.01],np.float32)
        joints=self.data['W_joint']@(state[...,:3]*np.array([.01,-.01,-.01],np.float32))+self.data['W_vert']@vertices[:,self.data['landmark_vertices']]
        return joints,vertices

    def close(self):
        if self.gpu:self.gpu.close()
