"""Board-side Adreno GLES renderer. A dedicated thread owns the EGL context."""
import ctypes as C,os,queue,threading,time
from concurrent.futures import Future,TimeoutError
import cv2,numpy as np
from .replay_quality import vertex_normals
P=C.c_void_p;I=C.c_int;U=C.c_uint;F=C.c_float

def fn(lib,name,result,args):
    f=getattr(lib,name);f.restype=result;f.argtypes=args;return f

class GpuRenderer:
    def __init__(self):
        self.requests=queue.Queue(maxsize=2);self.ready=Future();self.name=None;self.last_ms=None
        self.thread=threading.Thread(target=self._work,name='adreno-render',daemon=True);self.thread.start()
    def render(self,vertices,faces,yaw=0,pitch=10,zoom=1,reliable=True,material=None):
        try:self.ready.result(timeout=10)
        except TimeoutError:raise RuntimeError('GPU initialization timed out.')
        future=Future()
        try:self.requests.put((future,(vertices,faces,yaw,pitch,zoom,reliable,material)),timeout=1)
        except queue.Full:raise RuntimeError('The GPU is handling too many rendering requests. Try again shortly.')
        try:return future.result(timeout=10)
        except TimeoutError:
            future.cancel();raise RuntimeError('GPU rendering timed out.')
    def _work(self):
        try:device=_GLES();self.name=device.name;self.ready.set_result(True)
        except Exception as e:self.ready.set_exception(RuntimeError('Could not initialize the Adreno GPU: '+str(e)));return
        while True:
            future,args=self.requests.get()
            if not future.set_running_or_notify_cancel():continue
            try:
                t=time.monotonic();result=device.render(*args);self.last_ms=round((time.monotonic()-t)*1000,2);future.set_result(result)
            except Exception as e:future.set_exception(RuntimeError('GPU rendering failed: '+str(e)))

class _GLES:
    def __init__(self):
        # Select the actual vendor; never accept llvmpipe as GPU acceleration.
        os.environ['__EGL_VENDOR_LIBRARY_FILENAMES']='/usr/share/glvnd/egl_vendor.d/10_adreno.json'
        self.e=C.CDLL('libEGL.so.1');self.g=C.CDLL('libGLESv2.so.2');self.gbm=C.CDLL('libgbm.so.1')
        self.fd=None;self.gd=None;self.display=None;self.context=None;self.surface=None
        try:self._initialize()
        except Exception:self.close();raise
    def _initialize(self):
        e,g=self.e,self.g
        self.fd=os.open('/dev/dri/card0',os.O_RDWR|os.O_CLOEXEC)
        self.gd=fn(self.gbm,'gbm_create_device',P,[I])(self.fd)
        if not self.gd:raise RuntimeError('GBM device unavailable')
        self.display=fn(e,'eglGetPlatformDisplay',P,[U,P,P])(0x31D7,self.gd,None)
        a,b=I(),I()
        if not fn(e,'eglInitialize',U,[P,C.POINTER(I),C.POINTER(I)])(self.display,C.byref(a),C.byref(b)):raise RuntimeError('EGL initialize failed')
        fn(e,'eglBindAPI',U,[U])(0x30A0)
        # Prefer 4x MSAA, but the hardware renderer also supports non-MSAA configs.
        choose=fn(e,'eglChooseConfig',U,[P,C.POINTER(I),C.POINTER(P),I,C.POINTER(I)])
        self.samples=0;cfg=P();num=I()
        for samples in (4,0):
            attrs=[0x3033,1,0x3040,4,0x3024,8,0x3023,8,0x3022,8,0x3025,24]
            if samples:attrs += [0x3032,1,0x3031,samples]
            attrs += [0x3038]
            if choose(self.display,(I*len(attrs))(*attrs),C.byref(cfg),1,C.byref(num)) and num.value:self.samples=samples;break
        if not num.value:raise RuntimeError('No compatible EGL config')
        self.surface=fn(e,'eglCreatePbufferSurface',P,[P,P,C.POINTER(I)])(self.display,cfg,(I*5)(0x3057,960,0x3056,720,0x3038))
        self.context=fn(e,'eglCreateContext',P,[P,P,P,C.POINTER(I)])(self.display,cfg,None,(I*3)(0x3098,2,0x3038))
        if not self.surface or not self.context or not fn(e,'eglMakeCurrent',U,[P,P,P,P])(self.display,self.surface,self.surface,self.context):raise RuntimeError('EGL context unavailable')
        self.name=fn(g,'glGetString',C.c_char_p,[U])(0x1F01).decode()
        if 'Adreno' not in self.name:raise RuntimeError('Hardware GPU required, found '+self.name)
        vs=self.shader(0x8B31,'''attribute vec3 pos; attribute vec3 normal; attribute vec4 material;
uniform mat3 rot; uniform float zoom;
varying vec3 surfaceNormal; varying vec4 surfaceMaterial;
void main(){vec3 p=rot*(pos-vec3(0.0,0.85,0.0));
gl_Position=vec4(p.x*230.0*zoom/360.0,p.y*230.0*zoom/270.0,-p.z/8.0,1.0);
surfaceNormal=rot*normal;surfaceMaterial=material;}''')
        fs=self.shader(0x8B30,'''precision mediump float;
uniform vec3 base; uniform float unlit; uniform float opacity;
varying vec3 surfaceNormal; varying vec4 surfaceMaterial;
void main(){
vec3 n=normalize(surfaceNormal+vec3(0.0,0.0,0.00001));
if(!gl_FrontFacing)n=-n;
vec3 key=normalize(vec3(-0.5,0.8,1.0));
float diffuse=0.30+0.62*max(dot(n,key),0.0)+0.20*max(dot(n,normalize(vec3(0.8,0.3,0.2))),0.0);
float rough=surfaceMaterial.a;
float spec=(0.025+0.09*(1.0-rough))*pow(max(dot(n,normalize(key+vec3(0.0,0.0,1.0))),0.0),mix(36.0,9.0,rough));
float rim=0.045*pow(1.0-abs(n.z),3.0);
vec3 lit=surfaceMaterial.rgb*diffuse+vec3(spec+rim);
gl_FragColor=vec4(mix(lit,base,unlit),opacity);}''')
        self.program=fn(g,'glCreateProgram',U,[])();attach=fn(g,'glAttachShader',None,[U,U]);attach(self.program,vs);attach(self.program,fs)
        fn(g,'glLinkProgram',None,[U])(self.program);ok=I();fn(g,'glGetProgramiv',None,[U,U,C.POINTER(I)])(self.program,0x8B82,C.byref(ok))
        if not ok.value:raise RuntimeError('Shader link failed')
        fn(g,'glDeleteShader',None,[U])(vs);fn(g,'glDeleteShader',None,[U])(fs);fn(g,'glUseProgram',None,[U])(self.program)
        get=fn(g,'glGetUniformLocation',I,[U,C.c_char_p]);self.uniforms={n:get(self.program,n.encode()) for n in ['rot','zoom','base','unlit','opacity']}
        attrib=fn(g,'glGetAttribLocation',I,[U,C.c_char_p]);pos=attrib(self.program,b'pos');normal=attrib(self.program,b'normal');material=attrib(self.program,b'material')
        enable=fn(g,'glEnableVertexAttribArray',None,[U]);enable(pos);enable(normal);enable(material)
        buffer=U();fn(g,'glGenBuffers',None,[I,C.POINTER(U)])(1,C.byref(buffer));self.buffer=buffer
        fn(g,'glBindBuffer',None,[U,U])(0x8892,buffer)
        pointer=fn(g,'glVertexAttribPointer',None,[U,I,U,U,I,P]);pointer(pos,3,0x1406,0,40,None);pointer(normal,3,0x1406,0,40,P(12));pointer(material,4,0x1406,0,40,P(24))
        self.data=fn(g,'glBufferData',None,[U,C.c_ssize_t,P,U]);self.draw=fn(g,'glDrawArrays',None,[U,I,I]);self.clear=fn(g,'glClear',None,[U])
        self.u1=fn(g,'glUniform1f',None,[I,F]);self.u3=fn(g,'glUniform3f',None,[I,F,F,F]);self.um=fn(g,'glUniformMatrix3fv',None,[I,I,U,P])
        fn(g,'glClearColor',None,[F,F,F,F])(244/255,242/255,239/255,1);fn(g,'glEnable',None,[U])(0x0B71)
        fn(g,'glViewport',None,[I,I,I,I])(0,0,960,720)
        self.read=fn(g,'glReadPixels',None,[I,I,I,I,U,U,P]);self.error=fn(g,'glGetError',U,[])
        self.enable=fn(g,'glEnable',None,[U]);self.disable=fn(g,'glDisable',None,[U])
        self.rgba=np.empty((720,960,4),np.uint8)
        ground=[]
        for x in np.arange(-2,2.1,.25):ground.extend([[x,0,-2],[x,0,2],[-2,0,x],[2,0,x]])
        self.ground=np.zeros((len(ground),10),np.float32);self.ground[:,:3]=ground
    def shader(self,kind,text):
        g=self.g;sh=fn(g,'glCreateShader',U,[U])(kind);src=C.c_char_p(text.encode())
        fn(g,'glShaderSource',None,[U,I,C.POINTER(C.c_char_p),P])(sh,1,C.byref(src),None);fn(g,'glCompileShader',None,[U])(sh)
        ok=I();fn(g,'glGetShaderiv',None,[U,U,C.POINTER(I)])(sh,0x8B81,C.byref(ok))
        if not ok.value:
            log=C.create_string_buffer(2048);fn(g,'glGetShaderInfoLog',None,[U,I,P,P])(sh,2048,None,log);raise RuntimeError(log.value.decode())
        return sh
    def render(self,vertices,faces,yaw,pitch,zoom,reliable,material=None):
        v=np.asarray(vertices,np.float32);f=np.asarray(faces,np.int32)
        if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or f.ndim!=2 or f.shape[1]!=3 or f.size==0 or f.min()<0 or f.max()>=len(v):raise ValueError('Invalid mesh')
        a,b=np.deg2rad([yaw,pitch]);ca,sa,cb,sb=np.cos(a),np.sin(a),np.cos(b),np.sin(b)
        rot=np.array([[ca,0,sa],[-sb*sa,cb,sb*ca],[-cb*sa,-sb,cb*ca]],np.float32)
        matrix=rot.T.copy()
        self.um(self.uniforms['rot'],1,0,P(matrix.ctypes.data));self.u1(self.uniforms['zoom'],zoom)
        self.clear(0x4000|0x0100);self.u1(self.uniforms['opacity'],1)
        # The floor is a background guide, matching the existing replay view.
        # It must not write depth or occlude the body at low viewing angles.
        self.disable(0x0B71)
        self.u3(self.uniforms['base'],225/255,223/255,217/255);self.u1(self.uniforms['unlit'],1)
        self.data(0x8892,self.ground.nbytes,P(self.ground.ctypes.data),0x88E0);self.draw(1,0,len(self.ground))
        # A soft contact shadow makes the floor position visible.
        near_floor=v[v[:,1]<v[:,1].min()+.12][:,[0,2]]
        center=(near_floor.min(0)+near_floor.max(0))*.5
        radius=np.maximum((near_floor.max(0)-near_floor.min(0))*.5,[.12,.10])
        angle=np.linspace(0,2*np.pi,65)
        shadow=np.zeros((66,10),np.float32)
        self.enable(0x0BE2);fn(self.g,'glBlendFunc',None,[U,U])(0x0302,0x0303)
        self.u3(self.uniforms['base'],.36,.34,.32)
        for spread,opacity in ((1.7,.035),(1.4,.045),(1.1,.06),(.8,.07)):
            shadow[:,0]=center[0];shadow[:,2]=center[1]
            shadow[1:,0]+=np.cos(angle)*radius[0]*spread
            shadow[1:,2]+=np.sin(angle)*radius[1]*spread
            self.u1(self.uniforms['opacity'],opacity)
            self.data(0x8892,shadow.nbytes,P(shadow.ctypes.data),0x88E0);self.draw(6,0,len(shadow))
        self.disable(0x0BE2);self.u1(self.uniforms['opacity'],1)
        self.enable(0x0B71)
        normal=vertex_normals(v,f)
        if material is None:material=np.tile([176/255,146/255,124/255,.6],(len(v),1))
        material=np.asarray(material,np.float32)
        if material.shape!=(len(v),4) or not np.isfinite(material).all():raise ValueError('Invalid material')
        v=v+normal*(material[:,3]>.9)[:,None]*.008
        tri=v[f]
        packed=np.ascontiguousarray(np.concatenate([tri.reshape(-1,3),normal[f].reshape(-1,3),material[f].reshape(-1,4)],axis=1),np.float32)
        base=np.array([176,146,124])/255
        self.u3(self.uniforms['base'],*base);self.u1(self.uniforms['unlit'],0)
        self.data(0x8892,packed.nbytes,P(packed.ctypes.data),0x88E0);self.draw(4,0,len(packed))
        self.read(0,0,960,720,0x1908,0x1401,P(self.rgba.ctypes.data))
        error=self.error()
        if error:raise RuntimeError(f'GL error {error:#x}')
        image=cv2.cvtColor(self.rgba[::-1],cv2.COLOR_RGBA2BGR);ok,jpeg=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,90])
        if not ok:raise RuntimeError('JPEG encoding failed')
        return jpeg.tobytes()
    def close(self):
        if self.display:
            fn(self.e,'eglMakeCurrent',U,[P,P,P,P])(self.display,None,None,None)
            if self.context:fn(self.e,'eglDestroyContext',U,[P,P])(self.display,self.context)
            if self.surface:fn(self.e,'eglDestroySurface',U,[P,P])(self.display,self.surface)
            fn(self.e,'eglTerminate',U,[P])(self.display)
        if self.gd:fn(self.gbm,'gbm_device_destroy',None,[P])(self.gd)
        if self.fd is not None:os.close(self.fd)
