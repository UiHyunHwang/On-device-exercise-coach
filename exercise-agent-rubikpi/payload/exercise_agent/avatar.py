"""Torch-free replay interface for board and imported motion results."""
import fcntl, hashlib, json, math, os, re, subprocess, threading, time
from pathlib import Path
import cv2
import numpy as np


def identifier(value):
    if not isinstance(value,str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',value):
        raise ValueError('잘못된 기록 ID입니다.')
    return value


def atomic_json(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False));tmp.replace(path)


def configured_backend(root):
    path=Path(root)/'runtime/avatar_backend.json'
    return json.loads(path.read_text()).get('backend') if path.exists() else 'mhr'


def replay_worker(root, sid):
    backend=configured_backend(root)
    if sid=='profile-preview' or backend=='mhr':return 'exercise_agent.avatar_worker'
    if backend=='instanthmr':
        from .instanthmr_worker import MODEL_FILES
        if not all((Path(root)/'models/instanthmr'/name).is_file() for name in MODEL_FILES):
            raise ValueError('보드의 InstantHMR 모델을 확인해 주세요.')
        return 'exercise_agent.instanthmr_worker'
    if backend!='smplx':raise ValueError('지원하지 않는 복기 모델입니다.')
    if not (Path(root)/'models/smplx/SMPLX_NEUTRAL.npz').is_file():
        raise ValueError('보드의 SMPL-X 모델을 확인해 주세요.')
    return 'exercise_agent.smplx_worker'


def record_pose(root,session_id,*,at,started,points,scores,shape,set_number,valid,wholebody=None,sequence=None,started_at=None,stereo=None,details_only=False,tracking_only=False,live_observation=None):
    """Append original camera coordinates; never save camera images."""
    folder=Path(root)/'data/poses';folder.mkdir(parents=True,exist_ok=True)
    path=folder/(identifier(session_id)+('.tracking.jsonl' if tracking_only else '.details.jsonl' if details_only else '.jsonl'))
    if path.exists() and path.stat().st_size>40_000_000:return False
    p=np.asarray(points);s=np.asarray(scores)
    if p.shape!=(17,2) or s.shape!=(17,) or not np.isfinite(p).all() or not np.isfinite(s).all():return False
    elapsed=at-started_at if started_at is not None else time.time()-started-(time.monotonic()-at)
    row={'t':round(elapsed,4),'at':at,
         'points':p.round(2).tolist(),'scores':s.round(3).tolist(),
         'size':[int(shape[1]),int(shape[0])],'set':set_number,'valid':bool(valid)}
    row.update(schema_version=2,camera_sequence=sequence,time_source='camera_age_monotonic',camera_calibration=None)
    row['observation_source']='optical_flow' if tracking_only else 'network'
    if live_observation is not None and not details_only and not tracking_only:
        row['live_observation']=live_observation
    if wholebody is not None:
        wp=np.asarray(wholebody.get('points'));ws=np.asarray(wholebody.get('scores'))
        if wp.shape!=(133,2) or ws.shape!=(133,) or not np.isfinite(wp).all() or not np.isfinite(ws).all():return False
        row['wholebody']=wholebody
    if stereo is not None:
        xyz=np.asarray(stereo.get('xyz_m',[]));mask=np.asarray(stereo.get('valid',[]))
        if stereo.get('available') is not False and (xyz.shape!=(23,3) or mask.shape!=(23,) or not np.isfinite(xyz).all()):return False
        row.update(schema_version=3,stereo=stereo,camera_calibration=stereo.get('calibration_id'))
        calibration=Path(root)/'runtime/stereo_calibration.json'
        if calibration.exists():
            target=folder/'calibrations'/f"{identifier(stereo['calibration_id'])}.json"
            raw=calibration.read_bytes()
            if hashlib.sha256(raw).hexdigest()[:16]==stereo['calibration_id']:
                existing=target.read_bytes() if target.exists() else None
                if existing!=raw and (existing is None or json.loads(existing)==json.loads(raw)):
                    # Preserve the bytes used by the calibration identifier.
                    target.parent.mkdir(parents=True,exist_ok=True)
                    temp=target.with_suffix('.tmp');temp.write_bytes(raw);temp.replace(target)
        if stereo.get('floor_id'):
            source=Path(root)/'data/floor_calibration'/f"{identifier(stereo['floor_id'])}.json"
            if source.exists():
                target=folder/'floors'/source.name
                if not target.exists():atomic_json(target,json.loads(source.read_text()))
    with path.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    return True


def load_pose_rows(root,session_id):
    folder=Path(root)/'data/poses';sid=identifier(session_id)
    def read(path):
        with path.open() as f:
            for line in f:
                try:row=json.loads(line)
                except json.JSONDecodeError:continue # a power loss may leave one truncated line
                if isinstance(row,dict):yield row
    rows=list(read(folder/f'{sid}.jsonl'))
    path=folder/f'{sid}.details.jsonl'
    if path.exists():
        # Merge only the exact camera sample, including across process restarts.
        details={(r.get('at'),r.get('camera_sequence')):r for r in read(path)}
        for row in rows:
            detail=details.get((row.get('at'),row.get('camera_sequence')))
            if detail and row.get('at') is not None and row.get('camera_sequence') is not None:
                for key in ('wholebody','stereo','schema_version','camera_calibration'):
                    if key in detail:row[key]=detail[key]
    tracked=folder/f'{sid}.tracking.jsonl'
    if tracked.exists():
        index={(r.get('at'),r.get('camera_sequence')):r for r in rows}
        for row in read(tracked):
            if row.get('observation_source')!='optical_flow' or row.get('at') is None or row.get('camera_sequence') is None:continue
            key=(row['at'],row['camera_sequence']);base=index.get(key)
            if base is None:index[key]=row
            elif 'stereo' not in base:
                for name in ('wholebody','stereo','schema_version','camera_calibration'):
                    if name in row:base[name]=row[name]
        rows=sorted(index.values(),key=lambda r:r['t'])
    return rows


class AvatarManager:
    def __init__(self,root,engine):
        self.root=Path(root);self.engine=engine;self.lock=threading.RLock()
        self.folder=self.root/'data/avatars';self.folder.mkdir(parents=True,exist_ok=True)
        self.running=None;self.cache=None
        self.renderer=None
    def is_busy(self):
        path=self.folder/'worker.lock'
        if not path.exists():return None
        with path.open('r+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return lock.read().strip() or 'processing'
        return None
    def profile(self):
        path=self.folder/'profile.json'
        return json.loads(path.read_text()) if path.exists() else {'height_cm':170,'captures':{}}
    def save_profile(self,data):
        height=data.get('height_cm')
        if isinstance(height,bool) or not isinstance(height,(int,float)) or not math.isfinite(height) or not 100<=height<=220:
            raise ValueError('키는 100~220cm로 입력해 주세요.')
        with self.lock:
            if self.is_busy():raise ValueError('복기 생성이 끝난 뒤 체형을 변경해 주세요.')
            profile=self.profile();profile['height_cm']=height;profile['updated']=time.time()
            atomic_json(self.folder/'profile.json',profile)
        return profile
    def capture(self,view):
        if view not in ('front','side'):raise ValueError('정면 또는 측면을 선택해 주세요.')
        from . import accelerators
        from .body_measure import HumanSegmenter,validate_pose,silhouette_features,aggregate
        with self.lock,self.engine.lock:
            if self.engine.active:raise ValueError('운동을 마친 후 체형을 등록해 주세요.')
            if self.is_busy():raise ValueError('복기 생성이 끝난 뒤 촬영해 주세요.')
            if self.engine.detector is None:self.engine.detector=accelerators.detector(self.root,self.engine.hardware)
            name=self.engine.model_names['balanced']
            if name not in self.engine.models:
                for old in self.engine.models.values():
                    if hasattr(old,'close'):old.close()
                self.engine.models.clear();self.engine.models[name]=accelerators.pose(self.root,name,self.engine.hardware)
            if not hasattr(self,'segmenter'):self.segmenter=HumanSegmenter(self.root)
            samples=[];last_seq=None;deadline=time.monotonic()+12;last_error='카메라의 새 영상을 기다리고 있어요.'
            while len(samples)<8 and time.monotonic()<deadline:
                frame,at,seq,error=self.engine.camera.read()
                if frame is None or error or time.monotonic()-at>1.5 or seq==last_seq:
                    time.sleep(.03);continue
                last_seq=seq
                try:
                    boxes=self.engine.detector(frame)
                    if len(boxes)!=1:raise ValueError('한 사람만 카메라 앞에 서 주세요.')
                    points,scores,_=self.engine.models[name](frame,boxes[0][:4]);size=[frame.shape[1],frame.shape[0]]
                    validate_pose(points,scores,size,view)
                    shape=silhouette_features(self.segmenter(frame),points,view)
                    samples.append({'points':np.asarray(points).tolist(),'scores':np.asarray(scores).tolist(),'size':size,'silhouette':shape})
                except ValueError as exc:
                    last_error=str(exc)
                    if not samples:raise
            if len(samples)<8:raise ValueError(last_error+' 같은 자세로 다시 측정해 주세요.')
            capture=aggregate(samples,view)
            profile=self.profile();profile.setdefault('captures',{})[view]=capture;profile['updated']=time.time();profile['measurement_version']=2
            atomic_json(self.folder/'profile.json',profile)
        return profile
    def status(self,sid):
        sid=identifier(sid);folder=self.folder/sid;path=folder/'status.json'
        if path.exists():
            data=json.loads(path.read_text())
            if data.get('state')=='ready' and self.running==sid and 'total_generation_seconds' not in data:
                data={'state':'processing','message':'복기 화면을 준비하고 있어요.','progress':99}
            if data.get('state')=='processing' and self.running!=sid and self.is_busy()!=sid:
                return {'state':'interrupted','message':'생성이 중단됐어요. 다시 생성해 주세요.'}
            if data.get('state')=='processing':
                clock=folder/'generation-start.json'
                if clock.exists():
                    data['elapsed_seconds']=max(0,round(time.time()-json.loads(clock.read_text())['started']))
                if data.get('stage')=='preparing':
                    prefetch=getattr(self.engine,'replay_prefetch',None)
                    prepared=prefetch.status() if prefetch else {}
                    if prepared.get('session_id')==sid:
                        data['preparation']=prepared
            from .instanthmr_worker import VERSION
            data['model_update_available']=(data.get('state')=='ready' and sid!='profile-preview'
                and configured_backend(self.root)=='instanthmr' and
                (data.get('backend')!='board_instanthmr' or data.get('backend_version',0)<VERSION)
                and (self.root/'data/replay_images'/sid/'index.jsonl').is_file())
            return data
        return {'state':'missing','message':'3D 복기를 생성해 주세요.'}
    def start(self,sid,replace=False):
        sid=identifier(sid)
        if not isinstance(replace,bool):raise ValueError('잘못된 복기 생성 요청입니다.')
        with self.lock,self.engine.lock:
            if self.engine.active:raise ValueError('운동을 마친 후 복기를 생성해 주세요.')
            if getattr(self.engine,'busy',False):raise ValueError('답변이 끝난 뒤 복기를 생성해 주세요.')
            busy=self.is_busy()
            if busy:
                if busy==sid:return self.status(sid)
                raise ValueError('다른 복기를 생성하고 있어요. 완료 후 다시 시도해 주세요.')
            previous=self.status(sid)
            if sid!='profile-preview' and previous.get('state')=='ready':
                if not (replace and previous.get('model_update_available')):return previous
            source=self.root/'data/poses'/f'{sid}.jsonl'
            summary=self.root/'data/sessions'/f'{sid}.json'
            if sid!='profile-preview' and (not source.exists() or not summary.exists()):raise ValueError('이 운동에는 시간별 관절 기록이 없어요. 새 운동을 진행해 주세요.')
            module=replay_worker(self.root,sid)
            if module=='exercise_agent.instanthmr_worker':
                from .replay_capture import ImageArchive
                if not ImageArchive(self.root,sid).entries[0]:
                    raise ValueError('이 운동에는 저장된 원본 영상이 없어요. 새 운동을 촬영해 주세요.')
            python=self.root/('.venv/bin/python3' if module=='exercise_agent.instanthmr_worker' else '.avatar-venv/bin/python3')
            if not python.exists():raise ValueError('복기 실행 환경이 설치되지 않았습니다.')
            worker_lock=(self.folder/'worker.lock').open('a+')
            try:fcntl.flock(worker_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                worker_lock.close();raise ValueError('다른 복기를 생성하고 있어요.')
            worker_lock.seek(0);worker_lock.truncate();worker_lock.write(sid);worker_lock.flush()
            folder=self.folder/sid;folder.mkdir(exist_ok=True)
            if previous.get('state')=='ready':
                atomic_json(folder/f'status.before-upgrade-{time.time_ns()}.json',previous)
            atomic_json(folder/'profile.json',self.profile())
            requested=time.monotonic()
            atomic_json(folder/'generation-start.json',{'started':time.time()})
            atomic_json(folder/'status.json',{'state':'processing','message':'촬영 기록의 사전 분석을 마무리하고 있어요.','stage':'preparing','progress':0})
            self.running=sid
            self.cache=None
            def failed(message):
                if previous.get('state')=='ready':
                    atomic_json(folder/'status.json',{**previous,'upgrade_error':message})
                else:atomic_json(folder/'status.json',{'state':'error','message':message})
            def run():
                try:
                    if not self.engine.replay_details.wait(sid,timeout=30):
                        raise RuntimeError('Replay details did not finish')
                    prefetch=getattr(self.engine,'replay_prefetch',None)
                    if prefetch:prefetch.wait(sid,timeout=240)
                    preparation_seconds=time.monotonic()-requested
                    with (folder/'worker.log').open('w') as log:
                        result=subprocess.run([str(python),'-m',module,'--root',str(self.root),'--session',sid],
                            cwd=self.root,stdout=log,stderr=subprocess.STDOUT,timeout=3600,
                            pass_fds=(worker_lock.fileno(),),
                            env={**os.environ,'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'})
                    complete=json.loads((folder/'status.json').read_text())
                    if result.returncode or complete.get('state')!='ready':
                        failed('새 복기 생성에 실패했어요. 기존 결과를 보존했습니다. 다시 생성해 주세요.' if previous.get('state')=='ready' else '3D 생성에 실패했어요. 관절 기록과 보드 로그를 확인해 주세요.')
                    else:
                        complete.update(total_generation_seconds=round(time.monotonic()-requested,2),
                                        preparation_seconds=round(preparation_seconds,2))
                        atomic_json(folder/'status.json',complete)
                except Exception:
                    failed('3D 생성이 중단됐어요. 다시 시도해 주세요.')
                finally:
                    worker_lock.close()
                    with self.lock:self.running=None
            threading.Thread(target=run,daemon=True).start()
            return self.status(sid)
    def image(self,sid,index,yaw,pitch,zoom):
        sid=identifier(sid)
        if not all(math.isfinite(x) for x in (yaw,pitch,zoom)) or not -80<=pitch<=80 or not .5<=zoom<=2:
            raise ValueError('지원하지 않는 시점입니다.')
        metadata=self.status(sid)
        if metadata.get('state')!='ready':raise ValueError('아직 복기를 준비하고 있어요.')
        filename=metadata.get('replay_file','replay.npz')
        if not re.fullmatch(r'replay(?:-[a-zA-Z0-9_-]+)?\.npz',filename):raise ValueError('잘못된 복기 파일입니다.')
        path=self.folder/sid/filename
        stat=path.stat();key=(sid,filename,stat.st_mtime_ns,stat.st_size)
        with self.lock:
            if self.cache is None or self.cache[0]!=key:
                with np.load(path,allow_pickle=False) as z:
                    data={k:z[k] for k in ('vertices','faces','times','reliable')}
                    for name in ('vertex_material','image_vertices','image_joints','image_coco_joints','image_observed','image_scores','image_errors','image_observation_times'):
                        if name in z:data[name]=z[name]
                self.cache=(key,data)
            data=self.cache[1]
            if not 0<=index<len(data['vertices']):raise ValueError('없는 프레임입니다.')
            if self.engine.hardware['renderer']=='gpu':
                if self.renderer is None:
                    from .gpu_renderer import GpuRenderer
                    self.renderer=GpuRenderer()
                return self.renderer.render(data['vertices'][index],data['faces'],yaw,pitch,zoom,bool(data['reliable'][index]),data.get('vertex_material'))
            return render_mesh(data['vertices'][index],data['faces'],yaw,pitch,zoom,bool(data['reliable'][index]),data.get('vertex_material'))

    def stream(self,sid,index,yaw,pitch,zoom,speed=1):
        import bisect
        if speed not in (.25,.5,1):raise ValueError('지원하지 않는 재생 속도입니다.')
        sid=identifier(sid);meta=self.status(sid)
        first=self.image(sid,index,yaw,pitch,zoom)
        times=meta['times'];groups=meta['segments'];clock=[0.]
        for i in range(1,len(times)):
            delta=times[i]-times[i-1]
            clock.append(clock[-1]+(1/meta.get('display_fps',5) if groups[i]!=groups[i-1] or delta>.7 else delta))
        def frames():
            started=time.monotonic();origin=clock[index];current=index;jpeg=first
            while True:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpeg)).encode()+
                       b'\r\nX-Frame-Sequence: '+str(current).encode()+b'\r\n\r\n'+jpeg+b'\r\n')
                if current==len(times)-1:return
                wait=(clock[current+1]-origin)/speed-(time.monotonic()-started)
                if wait>0:time.sleep(wait)
                target=origin+(time.monotonic()-started)*speed
                current=min(len(times)-1,max(current+1,bisect.bisect_right(clock,target)-1))
                jpeg=self.image(sid,current,yaw,pitch,zoom)
        return frames()

    def source_image(self,sid,index,camera,overlay=False):
        from .replay_capture import ImageArchive
        sid=identifier(sid);meta=self.status(sid)
        if camera not in (0,1) or meta.get('state')!='ready' or not 0<=index<len(meta.get('times',[])):
            raise ValueError('잘못된 원본 영상 요청입니다.')
        archive=ImageArchive(self.root,sid);entries=archive.entries[camera];t=meta['times'][index]
        if not entries:raise ValueError('이 운동에는 저장된 원본 영상이 없습니다.')
        entry=min(entries,key=lambda e:abs(e['t']-t))
        if abs(entry['t']-t)>.12 or entry['set']!=meta['sets'][index]:raise ValueError('이 시각에는 원본 영상이 없습니다.')
        frame=archive.image(entry);h,w=frame.shape[:2]
        frame=cv2.resize(frame,(480,round(h*480/w)))
        if overlay and camera==0:
            with self.lock:
                # Refresh the revision even when an imported result replaces this session.
                self.image(sid,index,0,10,1)
                data=self.cache[1]
                if 'image_vertices' not in data:raise ValueError('이 기록에는 겹쳐 보기 자료가 없습니다.')
                from .image_overlay import draw_overlay
                frame=draw_overlay(frame,data,index,480/w,entry['t'])
        return cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()


def render_mesh(vertices,faces,yaw=0,pitch=10,zoom=1,reliable=True,material=None):
    """Board-side orthographic rendering; browser receives JPEG, no 3D compute."""
    vertices=np.asarray(vertices,dtype=np.float32);faces=np.asarray(faces,dtype=np.int32)
    # Model/replay coordinates are metres, Y up, +Z toward the camera.
    a,b=np.deg2rad([yaw,pitch]);ca,sa,cb,sb=np.cos(a),np.sin(a),np.cos(b),np.sin(b)
    rot=np.array([[ca,0,sa],[-sb*sa,cb,sb*ca],[-cb*sa,-sb,cb*ca]],np.float32)
    v=(vertices-np.array([0,.85,0],np.float32))@rot.T
    image=np.full((540,720,3),(239,242,244),np.uint8)
    scale=230*zoom
    def project(p):return np.round(p[:,:2]*[scale,-scale]+[360,270]).astype(np.int32)
    for x in np.arange(-2,2.1,.25):
        for world in (np.array([[x,0,-2],[x,0,2]]),np.array([[-2,0,x],[2,0,x]])):
            q=project((world-[0,.85,0])@rot.T);cv2.line(image,tuple(q[0]),tuple(q[1]),(217,223,225),1,cv2.LINE_AA)
    triangles=v[faces];normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-8)
    light=np.array([-.3,.6,1]);light/=np.linalg.norm(light)
    shades=.45+.55*np.abs(normal@light)
    base=np.array([124,146,176])
    base=base if material is None else np.asarray(material)[faces,:3].mean(1)[:,::-1]*255
    colors=np.clip(shades[:,None]*base,0,255).astype(np.uint8)
    pixels=project(v)
    for i in np.argsort(triangles[:,:,2].mean(1)):
        cv2.fillConvexPoly(image,pixels[faces[i]],tuple(int(c) for c in colors[i]),cv2.LINE_AA)
    return cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tobytes()
