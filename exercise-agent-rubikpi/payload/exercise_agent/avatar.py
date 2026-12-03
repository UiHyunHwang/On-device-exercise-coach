"""Torch-free replay interface for board and imported motion results."""
import fcntl, hashlib, json, math, os, re, subprocess, threading, time
from pathlib import Path
from .legacy_display import translate_replay_notices
import cv2
import numpy as np


def identifier(value):
    if not isinstance(value,str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',value):
        raise ValueError('Invalid record ID.')
    return value


def replay_set(value=None):
    # Each worker and its subprocesses inherit their own immutable selection.
    if value is None:
        value = os.environ.get('WORKOUT_REPLAY_SET', '1')
    if type(value) not in (str, int) or not re.fullmatch(r'[1-9][0-9]?', str(value)) or int(value)>30:
        raise ValueError('Choose a set between 1 and 30.')
    return int(value)


def replay_folder(root, sid, number=None):
    folder = Path(root)/'data/avatars'/identifier(sid)
    number = replay_set(number)
    return folder if number == 1 else folder/f'set-{number}'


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
            raise ValueError('Check the InstantHMR model installation on the board.')
        return 'exercise_agent.instanthmr_worker'
    if backend!='smplx':raise ValueError('Unsupported replay model.')
    if not (Path(root)/'models/smplx/SMPLX_NEUTRAL.npz').is_file():
        raise ValueError('Check the SMPL-X model installation on the board.')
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
    number = replay_set()
    def read(path):
        with path.open() as f:
            for line in f:
                try:row=json.loads(line)
                except json.JSONDecodeError:continue # a power loss may leave one truncated line
                if isinstance(row,dict) and row.get('set',1)==number:yield row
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
            raise ValueError('Enter a height between 100 and 220 cm.')
        with self.lock:
            if self.is_busy():raise ValueError('Wait for replay generation to finish before changing your measurements.')
            profile=self.profile();profile['height_cm']=height;profile['updated']=time.time()
            atomic_json(self.folder/'profile.json',profile)
        return profile
    def capture(self,view):
        if view not in ('front','side'):raise ValueError('Choose the front or side view.')
        from . import accelerators
        from .body_measure import HumanSegmenter,validate_pose,silhouette_features,aggregate
        with self.lock,self.engine.lock:
            if self.engine.active:raise ValueError('Finish your workout before setting up your avatar.')
            if self.is_busy():raise ValueError('Wait for replay generation to finish before capturing measurements.')
            if self.engine.detector is None:self.engine.detector=accelerators.detector(self.root,self.engine.hardware)
            name=self.engine.model_names['balanced']
            if name not in self.engine.models:
                for old in self.engine.models.values():
                    if hasattr(old,'close'):old.close()
                self.engine.models.clear();self.engine.models[name]=accelerators.pose(self.root,name,self.engine.hardware)
            if not hasattr(self,'segmenter'):self.segmenter=HumanSegmenter(self.root)
            samples=[];last_seq=None;deadline=time.monotonic()+12;last_error='Waiting for a new camera frame…'
            while len(samples)<8 and time.monotonic()<deadline:
                frame,at,seq,error=self.engine.camera.read()
                if frame is None or error or time.monotonic()-at>1.5 or seq==last_seq:
                    time.sleep(.03);continue
                last_seq=seq
                try:
                    boxes=self.engine.detector(frame)
                    if len(boxes)!=1:raise ValueError('Only one person should stand in front of the camera.')
                    points,scores,_=self.engine.models[name](frame,boxes[0][:4]);size=[frame.shape[1],frame.shape[0]]
                    validate_pose(points,scores,size,view)
                    shape=silhouette_features(self.segmenter(frame),points,view)
                    samples.append({'points':np.asarray(points).tolist(),'scores':np.asarray(scores).tolist(),'size':size,'silhouette':shape})
                except ValueError as exc:
                    last_error=str(exc)
                    if not samples:raise
            if len(samples)<8:raise ValueError(last_error+' Take another measurement in the same pose.')
            capture=aggregate(samples,view)
            profile=self.profile();profile.setdefault('captures',{})[view]=capture;profile['updated']=time.time();profile['measurement_version']=2
            atomic_json(self.folder/'profile.json',profile)
        return profile
    def recorded_sets(self,sid):
        sid=identifier(sid)
        path=self.root/'data/poses'/f'{sid}.jsonl'
        numbers=set()
        if path.is_file():
            with path.open() as rows:
                for line in rows:
                    try:
                        row=json.loads(line)
                    except ValueError:
                        continue
                    number=row.get('set',1) if isinstance(row,dict) else None
                    if type(number) is int and 1<=number<=30:
                        numbers.add(number)
        legacy=self.folder/sid/'status.json'
        if legacy.is_file():
            numbers.update(n for n in json.loads(legacy.read_text()).get('sets',[]) if type(n) is int and 1<=n<=30)
        return sorted(numbers)

    def status(self,sid,number=1):
        number=replay_set(number)
        sid=identifier(sid);folder=replay_folder(self.root,sid,number);path=folder/'status.json'
        legacy_path=self.folder/sid/'status.json'
        use_legacy=number!=1 and not path.exists() and legacy_path.exists()
        if path.exists() or use_legacy:
            data=json.loads((legacy_path if use_legacy else path).read_text())
            if use_legacy and (data.get('state')!='ready' or number not in data.get('sets',[])):
                return {'state':'missing','message':'Generate a 3D replay for this set.'}
            translate_replay_notices(data)
            if data.get('state')=='ready' and self.running==(sid,number) and 'total_generation_seconds' not in data:
                data={'state':'processing','message':'Preparing the replay…','progress':99}
            if data.get('state')=='processing' and self.running!=(sid,number) and self.is_busy()!=str(folder.relative_to(self.folder)):
                return {'state':'interrupted','message':'Replay generation was interrupted. Generate it again.'}
            if data.get('state')=='processing':
                clock=folder/'generation-start.json'
                if clock.exists():
                    data['elapsed_seconds']=max(0,round(time.time()-json.loads(clock.read_text())['started']))
                if data.get('stage')=='preparing':
                    prefetch=getattr(self.engine,'replay_prefetch',None)
                    prepared=prefetch.status() if prefetch else {}
                    if number==1 and prepared.get('session_id')==sid:
                        data['preparation']=prepared
            from .instanthmr_worker import VERSION
            data['model_update_available']=(data.get('state')=='ready' and sid!='profile-preview'
                and configured_backend(self.root)=='instanthmr' and
                (data.get('backend')!='board_instanthmr' or data.get('backend_version',0)<VERSION)
                and (self.root/'data/replay_images'/sid/'index.jsonl').is_file())
            if data.get('state')=='ready' and sid!='profile-preview' and any(n!=number for n in data.get('sets',[])):
                indices=[i for i,n in enumerate(data['sets']) if n==number]
                if not indices:
                    return {'state':'missing','message':'Generate a 3D replay for this set.'}
                for key in ('times','sets','segments','reliable','ground_supported','contact_supported',
                            'stereo_body_supported','stereo_fit_landmarks','stereo_landmarks','detail_supported'):
                    if key in data:data[key]=[data[key][i] for i in indices]
                data['frames']=len(indices)
                data.pop('source_frames',None)
                data['events']=[e for e in data.get('events',[]) if e.get('set',1)==number]
                data['archive_indices']=indices
                data['model_update_available']=False
            if use_legacy:data['legacy_file']=True
            return data
        return {'state':'missing','message':'Generate a 3D replay to view this workout.'}
    def start(self,sid,replace=False,number=1):
        number=replay_set(number)
        folder=replay_folder(self.root,sid,number)
        job=str(folder.relative_to(self.folder))
        sid=identifier(sid)
        if not isinstance(replace,bool):raise ValueError('Invalid replay generation request.')
        with self.lock,self.engine.lock:
            if self.engine.active:raise ValueError('Finish the workout before generating a replay.')
            if getattr(self.engine,'busy',False):raise ValueError('Wait for the reply to finish before generating a replay.')
            busy=self.is_busy()
            if busy:
                if busy==job:return self.status(sid,number)
                raise ValueError('Another replay is being generated. Try again when it finishes.')
            previous=self.status(sid,number)
            if sid!='profile-preview' and previous.get('state')=='ready':
                if not (replace and previous.get('model_update_available')):return previous
            source=self.root/'data/poses'/f'{sid}.jsonl'
            summary=self.root/'data/sessions'/f'{sid}.json'
            if sid=='profile-preview' and number!=1:raise ValueError('Invalid avatar preview selection.')
            if sid!='profile-preview' and number not in self.recorded_sets(sid):
                raise ValueError(f'No joint records were saved for set {number}.')
            if sid!='profile-preview' and (not source.exists() or not summary.exists()):raise ValueError('This workout has no joint tracking history. Record a new workout.')
            module=replay_worker(self.root,sid)
            if module=='exercise_agent.instanthmr_worker':
                from .replay_capture import ImageArchive
                if not ImageArchive(self.root,sid, set_number=number).entries[0]:
                    raise ValueError(f'No original footage was saved for set {number}.')
            python=self.root/('.venv/bin/python3' if module=='exercise_agent.instanthmr_worker' else '.avatar-venv/bin/python3')
            if not python.exists():raise ValueError('The replay runtime is not installed.')
            worker_lock=(self.folder/'worker.lock').open('a+')
            try:fcntl.flock(worker_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                worker_lock.close();raise ValueError('Another replay is being generated.')
            worker_lock.seek(0);worker_lock.truncate();worker_lock.write(job);worker_lock.flush()
            folder.mkdir(parents=True,exist_ok=True)
            if previous.get('state')=='ready':
                atomic_json(folder/f'status.before-upgrade-{time.time_ns()}.json',previous)
            atomic_json(folder/'profile.json',self.profile())
            requested=time.monotonic()
            atomic_json(folder/'generation-start.json',{'started':time.time()})
            atomic_json(folder/'status.json',{'state':'processing','message':'Finishing the initial analysis of the recording…','stage':'preparing','progress':0})
            self.running=(sid,number)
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
                            env={**os.environ,'WORKOUT_REPLAY_SET':str(number),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'})
                    complete=json.loads((folder/'status.json').read_text())
                    if result.returncode or complete.get('state')!='ready':
                        failed('Could not generate the new replay. Your previous replay is still available. Try again.' if previous.get('state')=='ready' else 'Could not generate the 3D replay. Check the joint records and board logs.')
                    else:
                        complete.update(total_generation_seconds=round(time.monotonic()-requested,2),
                                        preparation_seconds=round(preparation_seconds,2))
                        atomic_json(folder/'status.json',complete)
                except Exception:
                    failed('3D replay generation stopped. Try again.')
                finally:
                    worker_lock.close()
                    with self.lock:
                        if self.running==(sid,number):self.running=None
            threading.Thread(target=run,daemon=True).start()
            return self.status(sid,number)
    def image(self,sid,index,yaw,pitch,zoom,number=1):
        sid=identifier(sid)
        if not all(math.isfinite(x) for x in (yaw,pitch,zoom)) or not -80<=pitch<=80 or not .5<=zoom<=2:
            raise ValueError('Unsupported camera angle.')
        metadata=self.status(sid,number)
        if metadata.get('state')!='ready':raise ValueError('Preparing the replay…')
        filename=metadata.get('replay_file','replay.npz')
        if not re.fullmatch(r'replay(?:-[a-zA-Z0-9_-]+)?\.npz',filename):raise ValueError('Invalid replay file.')
        path=replay_folder(self.root,sid,1 if metadata.get('legacy_file') else number)/filename
        if not 0<=index<metadata['frames']:raise ValueError('Frame not found.')
        if 'archive_indices' in metadata:index=metadata['archive_indices'][index]
        stat=path.stat();key=(path,filename,stat.st_mtime_ns,stat.st_size)
        with self.lock:
            if self.cache is None or self.cache[0]!=key:
                with np.load(path,allow_pickle=False) as z:
                    data={k:z[k] for k in ('vertices','faces','times','reliable')}
                    for name in ('vertex_material','image_vertices','image_joints','image_coco_joints','image_observed','image_scores','image_errors','image_observation_times'):
                        if name in z:data[name]=z[name]
                self.cache=(key,data)
            data=self.cache[1]
            if not 0<=index<len(data['vertices']):raise ValueError('Frame not found.')
            if self.engine.hardware['renderer']=='gpu':
                if self.renderer is None:
                    from .gpu_renderer import GpuRenderer
                    self.renderer=GpuRenderer()
                return self.renderer.render(data['vertices'][index],data['faces'],yaw,pitch,zoom,bool(data['reliable'][index]),data.get('vertex_material'))
            return render_mesh(data['vertices'][index],data['faces'],yaw,pitch,zoom,bool(data['reliable'][index]),data.get('vertex_material'))

    def stream(self,sid,index,yaw,pitch,zoom,speed=1,number=1):
        import bisect
        if speed not in (.25,.5,1):raise ValueError('Unsupported playback speed.')
        sid=identifier(sid);meta=self.status(sid,number)
        first=self.image(sid,index,yaw,pitch,zoom,number)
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
                jpeg=self.image(sid,current,yaw,pitch,zoom,number)
        return frames()

    def source_image(self,sid,index,camera,overlay=False,number=1):
        from .replay_capture import ImageArchive
        sid=identifier(sid);meta=self.status(sid,number)
        if camera not in (0,1) or meta.get('state')!='ready' or not 0<=index<len(meta.get('times',[])):
            raise ValueError('Invalid request for original footage.')
        archive=ImageArchive(self.root,sid);entries=archive.entries[camera];t=meta['times'][index]
        if not entries:raise ValueError('No original footage was saved for this workout.')
        entry=min(entries,key=lambda e:abs(e['t']-t))
        if abs(entry['t']-t)>.12 or entry['set']!=meta['sets'][index]:raise ValueError('No original footage is available at this time point.')
        frame=archive.image(entry);h,w=frame.shape[:2]
        frame=cv2.resize(frame,(480,round(h*480/w)))
        if overlay and camera==0:
            with self.lock:
                # Refresh the revision even when an imported result replaces this session.
                self.image(sid,index,0,10,1,number)
                data=self.cache[1]
                if 'image_vertices' not in data:raise ValueError('Overlay data is unavailable for this recording.')
                from .image_overlay import draw_overlay
                source_index=meta['archive_indices'][index] if 'archive_indices' in meta else index
                frame=draw_overlay(frame,data,source_index,480/w,entry['t'])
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
