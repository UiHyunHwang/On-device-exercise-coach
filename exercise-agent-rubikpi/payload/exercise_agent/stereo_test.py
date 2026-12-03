"""Bounded diagnostic recordings, separate from workout sessions."""
import json,shutil,threading,time,uuid
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from .avatar import atomic_json
from .stereo_calibration import GRID,ordered


class StereoTest:
    def __init__(self,root,engine):
        self.root=Path(root);self.engine=engine;self.lock=threading.RLock();self.stop=threading.Event()
        self.state={'phase':'idle','message':'Start with the calibration check.'};self.worker=None
        saved=sorted((self.root/'data/stereo_tests').glob('*/status.json'))
        if saved:
            try:
                state=json.loads(saved[-1].read_text())
                if state.get('phase')=='complete':self.state=state
            except (OSError,ValueError):pass

    def status(self):
        with self.lock:return dict(self.state)

    def busy(self):return self.status()['phase'] in ('countdown','recording','analyzing')

    def update(self,**values):
        with self.lock:self.state.update(values)

    def command(self,action,mode=None):
        with self.lock:
            if action=='cancel':self.stop.set();return self.status()
            if action!='start' or mode not in ('board','motion'):raise ValueError('Choose a test type.')
            if self.worker and self.worker.is_alive():raise ValueError('A test is already running.')
            stereo=self.engine.stereo
            if not stereo.geometry:raise ValueError('This test requires a saved camera calibration.')
            if not stereo.right or not all(c.status()['live'] for c in (stereo.camera,stereo.right)):
                raise ValueError('Check that both camera feeds are live first.')
            if shutil.disk_usage(self.root).free<1024**3:raise ValueError('Recording requires at least 1 GB of free storage on the board.')
            self.stop.clear();self.state={'phase':'countdown','mode':mode,'remaining':7,'message':'Recording starts in 7 seconds.','counts':[0,0]}
            self.worker=threading.Thread(target=self.run,args=(mode,),daemon=True);self.worker.start()
            return self.status()

    def check(self):
        if self.stop.is_set():raise InterruptedError('Test canceled. Footage recorded so far has been kept.')

    def run(self,mode):
        folder=None
        try:
            for remaining in range(7,0,-1):
                self.check();self.update(remaining=remaining,message=f'{remaining} seconds until recording. '+('Hold the entire board still and visible in both views.' if mode=='board' else 'Put the board aside and stand fully in view of both cameras.'))
                self.stop.wait(1)
            self.check();sid=time.strftime('%Y%m%d-%H%M%S-')+uuid.uuid4().hex[:8]
            folder=self.root/'data/stereo_tests'/sid;folder.mkdir(parents=True)
            shutil.copyfile(self.root/'runtime/stereo_calibration.json',folder/'calibration.json')
            self.update(phase='recording',id=sid)
            cameras=(self.engine.stereo.camera,self.engine.stereo.right)
            records=[[],[]];seen=[set(),set()];start=time.monotonic();duration=8 if mode=='board' else 20;total=0
            for i in (0,1):(folder/f'camera{i}').mkdir()
            with (folder/'timestamps.jsonl').open('w') as manifest:
                while time.monotonic()-start<duration:
                    self.check();elapsed=time.monotonic()-start
                    self.update(remaining=max(0,round(duration-elapsed)),message=('Keep the board and both cameras still.' if mode=='board' else 'Stand still.' if elapsed<5 else 'Do two slow squats, then stand still.'))
                    for i,camera in enumerate(cameras):
                        for packet in camera.samples():
                            if packet['at']<start or packet['sequence'] in seen[i]:continue
                            seen[i].add(packet['sequence'])
                            if packet['frame'].shape[1::-1]!=self.engine.stereo.geometry.size:raise ValueError('The video resolution differs from the calibration resolution.')
                            ok,jpeg=cv2.imencode('.jpg',packet['frame'],[cv2.IMWRITE_JPEG_QUALITY,92])
                            if not ok:raise ValueError('Could not save the video.')
                            total+=jpeg.nbytes
                            if total>400*1024**2:raise ValueError('The 400 MB test recording limit has been reached.')
                            name=f'camera{i}/{len(records[i]):05d}.jpg';(folder/name).write_bytes(jpeg.tobytes())
                            row={'camera':i,'file':name,'pts_ns':packet['pts_ns'],'source_sequence':packet['source_sequence'],'elapsed':packet['at']-start}
                            records[i].append(row);manifest.write(json.dumps(row)+'\n')
                        if elapsed>2 and (not records[i] or elapsed-records[i][-1]['elapsed']>2):raise ValueError(f'Camera {i} stopped sending frames.')
                    self.update(counts=[len(r) for r in records]);self.stop.wait(.035)
            if min(map(len,records))<5:raise ValueError('Too little footage was recorded.')
            self.update(phase='analyzing',message='Recording complete. You can put the board down and rest while the footage is checked.')
            for i,rows in enumerate(records):
                fps=(len(rows)-1)/max(.1,(rows[-1]['pts_ns']-rows[0]['pts_ns'])/1e9)
                writer=cv2.VideoWriter(str(folder/f'camera{i}.avi'),cv2.VideoWriter_fourcc(*'MJPG'),fps,self.engine.stereo.geometry.size)
                if not writer.isOpened():raise ValueError('Could not create the playback video.')
                try:
                    for row in rows:
                        self.check();writer.write(cv2.imread(str(folder/row['file'])))
                finally:writer.release()
            result=self.analyze(folder,records,mode)
            self.check();result.update(id=sid,mode=mode,counts=list(map(len,records)),hardware_sync_verified=False)
            atomic_json(folder/'result.json',result)
            self.update(phase='complete',message=result['message'],result=result,path=str(folder),remaining=0)
        except InterruptedError as exc:self.update(phase='cancelled',message=str(exc))
        except Exception as exc:self.update(phase='error',message=f'Could not finish the test: {exc}')
        finally:
            if folder:atomic_json(folder/'status.json',self.status())

    def analyze(self,folder,records,mode):
        from .stereo import StereoGeometry
        geometry=StereoGeometry(folder/'calibration.json');results=[];errors=[]
        def packet(row):return {'frame':cv2.imread(str(folder/row['file'])),'pts_ns':row['pts_ns']}
        detector=model=None
        try:
            if mode=='motion':
                from . import accelerators
                from .wholebody import WholeBodyPose
                detector=accelerators.detector(self.root,self.engine.hardware);model=WholeBodyPose(self.root,threads=1)
            candidates=[r for r in records[0] if r['elapsed']>1]
            for idx in np.linspace(0,len(candidates)-1,min(8,len(candidates)),dtype=int):
                self.check();left=candidates[idx];right=min(records[1],key=lambda r:abs(r['pts_ns']-left['pts_ns']))
                a,b=packet(left),packet(right);row={'left':left['file'],'right':right['file'],'delta_ms':(right['pts_ns']-left['pts_ns'])/1e6}
                if mode=='board':
                    corners=[]
                    for p in (a,b):
                        ok,c=cv2.findChessboardCornersSB(cv2.cvtColor(p['frame'],cv2.COLOR_BGR2GRAY),GRID,cv2.CALIB_CB_NORMALIZE_IMAGE)
                        corners.append(ordered(c) if ok else None)
                    row['detected']=[c is not None for c in corners]
                    if all(row['detected']):
                        rect=[geometry.rectify_points(c,i) for i,c in enumerate(corners)]
                        error=np.abs(rect[0][:,1]-rect[1][:,1]);errors.extend(error.tolist());row['vertical_median_px']=float(np.median(error))
                else:
                    window_rows=temporal_window(records[1],left['pts_ns'])
                    if window_rows is None:
                        row['skip_reason']='missing_contiguous_frames'
                    else:
                        window=[packet(r) for r in window_rows]
                        b=window[1];row['right']=window_rows[1]['file']
                        row['delta_ms']=(b['pts_ns']-a['pts_ns'])/1e6
                        boxes=[detector(p['frame']) for p in (a,b)];row['people']=[len(v) for v in boxes]
                        if len(boxes[0])!=1:
                            row['skip_reason']='person_count'
                        else:
                            from .stereo_person import select_right
                            left_obs=model.observation(a['frame'],boxes[0][0][:4])[0]
                            selected,selection=select_right(geometry,left_obs,boxes[1]);row['person_selection']=selection
                            if selected is None:
                                row['skip_reason']='person_match'
                            else:
                                observations=[left_obs,model.observation(b['frame'],selected[:4])[0]]
                                row['observations']=[{k:np.asarray(v).tolist() for k,v in o.items()} for o in observations]
                                row['stereo']=geometry.observe_temporal(a,window,observations)
                results.append(row);atomic_json(folder/'observations.json',results)
                self.update(message=f'Recording complete · Checking observation {len(results)}/8')
            atomic_json(folder/'observations.json',results)
            if mode=='board':
                p95=float(np.percentile(errors,95)) if errors else None
                passed=sum(all(r['detected']) for r in results)>=5 and p95 is not None and p95<1.5
                message='Board alignment passed at this position. Remove the board and start the motion test.' if passed else 'Board detection or stereo alignment failed. Check that the whole board is visible and review the saved results before recalibrating.'
                return {'passed':passed,'vertical_p95_px':p95,'detected_pairs':sum(all(r['detected']) for r in results),'message':message,'scope':'single stationary board placement, not full calibration validation'}
            return motion_summary(results,geometry.size)
        finally:
            for obj in (detector,model):
                if hasattr(obj,'close'):obj.close()


def motion_summary(results,size):
    from .stereo_fit import partial_support
    counts=[];usable=0;partial=0;clipped=0;rejected=Counter();skipped=Counter()
    for row in results:
        stereo=row.get('stereo',{});valid=stereo.get('valid',[])
        reason=row.get('skip_reason') or ('person_count' if 'stereo' not in row and row.get('people') not in (None,[1,1]) else None)
        if reason:skipped[reason]+=1
        counts.append(sum(valid) if 'stereo' in row else None);usable+=bool(len(valid)==23 and sum(valid)>=6 and valid[11] and valid[12])
        partial+=partial_support(valid,stereo.get('scores',[]),stereo.get('xyz_m',[]))
        rejected.update(v for v in stereo.get('rejection_reasons',[]) if v!='valid')
        outside=False
        for obs in row.get('observations',[]):
            if not obs:continue
            p=np.asarray(obs['points'])[:5]
            outside |= bool(np.any((p[:,0]<0)|(p[:,0]>=size[0])|(p[:,1]<0)|(p[:,1]>=size[1])))
        clipped+=outside
    message=f"Observations: {len(results)} · Partial pose correction candidates: {partial} · Both hips visible and criteria met: {usable}. Valid joints per scene: {', '.join('not analyzed' if v is None else str(v) for v in counts)}."
    if skipped['missing_contiguous_frames']:message+=f" Too few consecutive frames: {skipped['missing_contiguous_frames']} depth checks skipped."
    if skipped['person_count']:message+=f" A single person was not detected in each view: {skipped['person_count']} joint checks skipped."
    if skipped['person_match']:message+=f" Could not match the person across views: {skipped['person_match']} joint checks skipped."
    if clipped:message+=f' {clipped} observations placed the head outside the frame. Step back so both views include your toes and space above your head.'
    message+=' Partial correction uses verified joints and estimates hidden hips. The candidate count does not indicate final avatar coverage or accuracy.'
    return dict(sampled_frames=len(results),usable_frames=usable,partial_fit_candidates=partial,valid_landmarks_per_frame=counts,
                head_outside_frames=clipped,rejected=dict(rejected),skipped=dict(skipped),message=message)


def temporal_window(records,target):
    before=[j for j,row in enumerate(records) if row['pts_ns']<=target]
    j=before[-1] if before else -1
    if not 1<=j<len(records)-1:return None
    window=records[j-1:j+2];stamps=np.asarray([r['pts_ns'] for r in window],np.int64)
    gaps=np.diff(stamps)
    if not np.all((gaps>0)&(gaps<=90_000_000)) or not stamps[1]<=target<stamps[2]:return None
    return window
