"""Calibrated sparse stereo with explicit correspondence and timing checks."""
import hashlib
import json
import threading
import time
from collections import deque,Counter
from pathlib import Path

import cv2
import numpy as np
from .temporal_stereo import align

class StereoGeometry:
    def __init__(self, path):
        raw=Path(path).read_bytes();self.data=json.loads(raw)
        self.identifier=hashlib.sha256(raw).hexdigest()[:16]
        if not self.data.get('quality_passed'):raise ValueError('Stereo calibration did not pass validation')
        self.size=tuple(self.data['image_size'])
        for name in ('K0','D0','K1','D1','R','T','R0','R1','P0','P1','Q'):
            value=np.asarray(self.data[name],np.float64)
            if not np.isfinite(value).all():raise ValueError('Invalid calibration matrix')
            setattr(self,name,value)
        if self.K0.shape!=(3,3) or self.R.shape!=(3,3) or self.T.shape!=(3,1):raise ValueError('Invalid calibration shape')
        self.baseline=float(np.linalg.norm(self.T))
        self.maps=[cv2.initUndistortRectifyMap(getattr(self,f'K{i}'),getattr(self,f'D{i}'),
                   getattr(self,f'R{i}'),getattr(self,f'P{i}'),self.size,cv2.CV_16SC2) for i in (0,1)]

    def rectify(self, image, camera):
        if image.shape[1::-1]!=self.size:raise ValueError('Calibration image size changed')
        return cv2.remap(image,*self.maps[camera],cv2.INTER_LINEAR)

    def rectify_points(self, points, camera):
        return cv2.undistortPoints(np.asarray(points,np.float32).reshape(-1,1,2),
            getattr(self,f'K{camera}'),getattr(self,f'D{camera}'),
            R=getattr(self,f'R{camera}'),P=getattr(self,f'P{camera}')).reshape(-1,2)

    def triangulate(self, left, right, scores, pair_delta_ms):
        left=np.asarray(left,np.float32);right=np.asarray(right,np.float32)
        scores=np.asarray(scores,np.float32)
        if left.shape!=right.shape or left.ndim!=2 or left.shape[1]!=2 or scores.shape!=(len(left),):
            raise ValueError('Invalid stereo landmark shapes')
        valid=np.isfinite(left).all(1)&np.isfinite(right).all(1)&np.isfinite(scores)&(scores>=.55)
        disparity=left[:,0]-right[:,0]
        vertical=np.abs(left[:,1]-right[:,1])
        homogeneous=cv2.triangulatePoints(self.P0,self.P1,left.T,right.T).T
        denominator=np.where(np.abs(homogeneous[:,3:4])>1e-8,homogeneous[:,3:4],np.nan)
        xyz=homogeneous[:,:3]/denominator
        depth=xyz[:,2]
        # One pixel correspondence error is a screening bound, not a confidence interval.
        uncertainty=np.abs(self.P1[0,3])/np.maximum(np.abs(disparity),.1)**2
        valid &= (np.abs(disparity)>3)&(vertical<1.5)&(depth>.4)&(depth<6)&(uncertainty<.15)
        valid &= np.isfinite(xyz).all(1)&np.isfinite(pair_delta_ms)&(abs(pair_delta_ms)<=20)
        for p in (left,right):valid &= (p[:,0]>8)&(p[:,0]<self.size[0]-8)&(p[:,1]>8)&(p[:,1]<self.size[1]-8)
        camera_xyz=xyz@self.R0
        camera1=camera_xyz@self.R.T+self.T.ravel()
        valid &= camera1[:,2]>0
        camera_xyz[~valid]=0
        return camera_xyz.astype(np.float32),valid,uncertainty.astype(np.float32),vertical

    def observe(self, frames, observations, pair_delta_ms):
        images=[cv2.cvtColor(self.rectify(f,i),cv2.COLOR_BGR2GRAY) for i,f in enumerate(frames)]
        raw=[np.asarray(o['points'],np.float32)[:23] for o in observations]
        score=np.minimum(*[np.asarray(o['scores'],np.float32)[:23] for o in observations])
        rect=[self.rectify_points(p,i) for i,p in enumerate(raw)]
        initial=rect[0].reshape(-1,1,2).copy();guess=rect[1].reshape(-1,1,2).copy()
        right,status,_=cv2.calcOpticalFlowPyrLK(images[0],images[1],initial,guess,
            winSize=(21,21),maxLevel=2,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))
        if right is None:raise ValueError('Could not match joints between the two views.')
        backward,reverse,_=cv2.calcOpticalFlowPyrLK(images[1],images[0],right,initial.copy(),
            winSize=(21,21),maxLevel=2,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        if backward is None:raise ValueError('Could not verify the joint matches between views.')
        right=right.reshape(-1,2);backward=backward.reshape(-1,2)
        match=status.ravel().astype(bool)&reverse.ravel().astype(bool)
        match &= np.linalg.norm(backward-rect[0],axis=1)<1
        match &= np.linalg.norm(right-rect[1],axis=1)<10
        for j,(p,q) in enumerate(zip(rect[0],right)):
            if not np.isfinite([p,q]).all():match[j]=False;continue
            a=cv2.getRectSubPix(images[0],(15,15),tuple(map(float,p))).astype(float)
            b=cv2.getRectSubPix(images[1],(15,15),tuple(map(float,q))).astype(float)
            a-=a.mean();b-=b.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
            if min(a.std(),b.std())<6 or den<1 or (a*b).sum()/den<.75:match[j]=False
        return self._result(raw,score,rect[0],right,match,pair_delta_ms)

    def observe_temporal(self, packet, window, observations):
        left=cv2.cvtColor(self.rectify(packet['frame'],0),cv2.COLOR_BGR2GRAY)
        images=[cv2.cvtColor(self.rectify(p['frame'],1),cv2.COLOR_BGR2GRAY) for p in window]
        raw=[np.asarray(o['points'],np.float32)[:23] for o in observations]
        score=np.minimum(*[np.asarray(o['scores'],np.float32)[:23] for o in observations])
        lp=self.rectify_points(raw[0],0);rp=self.rectify_points(raw[1],1)
        right,match,alignment=align(left,images,lp,rp,packet['pts_ns'],[p['pts_ns'] for p in window])
        # The interpolated coordinates refer to the left timestamp, not a new exposure.
        result=self._result(raw,score,lp,right,match,0)
        result.update(pair_delta_ms=round((window[1]['pts_ns']-packet['pts_ns'])/1e6,3),
                      temporal_alignment=alignment,method='rtmw_23_temporal_lk_triangulation')
        return result

    def _result(self, raw, score, left, right, match, pair_delta_ms):
        xyz,valid,uncertainty,vertical=self.triangulate(left,right,np.where(match,score,0),pair_delta_ms)
        # Reject isolated depth jumps and impossible limb segments.
        if valid[11] and valid[12]:
            root=xyz[[11,12]].mean(0)
            valid &= np.linalg.norm(xyz-root,axis=1)<1.6
        edges=[(5,6,.15,.65),(11,12,.1,.5),(5,7,.12,.55),(7,9,.1,.55),(6,8,.12,.55),
               (8,10,.1,.55),(11,13,.2,.75),(13,15,.2,.75),(12,14,.2,.75),(14,16,.2,.75)]
        rejected=set()
        for a,b,lo,hi in edges:
            if valid[a] and valid[b] and not lo<np.linalg.norm(xyz[a]-xyz[b])<hi:rejected.update((a,b))
        if rejected:valid[list(rejected)]=False
        xyz[~valid]=0
        reasons=['valid' if valid[j] else 'low_confidence' if score[j]<.55 else
                 'tracking' if not match[j] else 'vertical' if vertical[j]>=1.5 else
                 'depth_or_body' for j in range(len(valid))]
        return dict(xyz_m=xyz.round(6).tolist(),valid=valid.tolist(),
                    scores=np.where(valid,score,0).round(3).tolist(),
                    depth_error_per_px_m=np.nan_to_num(uncertainty,nan=99,posinf=99).round(4).tolist(),
                    epipolar_error_px=np.nan_to_num(vertical,nan=99,posinf=99).round(3).tolist(),
                    points0=raw[0].round(2).tolist(),points1=raw[1].round(2).tolist(),
                    rectified_points0=left.round(3).tolist(),rectified_points1=right.round(3).tolist(),
                    rejection_reasons=reasons,
                    coordinate_system='camera0_x_right_y_down_z_forward',
                    calibration_id=self.identifier,pair_delta_ms=round(float(pair_delta_ms),3),
                    hardware_sync_verified=False,method='rtmw_23_lk_cycle_ncc_triangulation')


class StereoReplay:
    def __init__(self, root, camera, autostart=True):
        from .camera import CameraClient
        self.root=Path(root);self.camera=camera;self.right=None;self.geometry=None
        self.error='';self.latest={};self.lock=threading.Lock();self.rectified_cache={}
        self.observations=deque(maxlen=100);self.diagnostic=None;self.floor=None
        path=self.root/'runtime/stereo_calibration.json'
        if path.exists():
            try:
                self.geometry=StereoGeometry(path)
                from .ground import load_floor
                self.floor=load_floor(self.root/'runtime/floor_calibration.json',self.geometry.identifier)
                self.right=CameraClient('http://127.0.0.1:8080/camera/1/photo.jpg')
                if autostart:threading.Thread(target=self.right.run,daemon=True).start()
            except Exception as exc:self.error=str(exc)

    def status(self):
        with self.lock:
            result=dict(enabled=self.geometry is not None,calibration_id=self.geometry.identifier if self.geometry else None,
                        message=self.error or ('Stereo calibration applied. Depth will be recorded for new workouts.' if self.geometry else 'Stereo calibration has not been applied.'),
                        hardware_sync_verified=False,physical_distance_verified=False)
            result.update(self.latest)
        if self.right:result['right_camera']=self.right.status()
        result['timing']=self.timing_status()
        result['floor_id']=self.floor['id'] if self.floor else None
        result['observation_fresh']=time.monotonic()-result.get('updated_at',-100)<3
        return result

    def prepare(self, packet):
        if self.right is None or packet is None or packet.get('pts_ns') is None:return None
        window=self.right.bracket(packet['pts_ns'])
        if window is not None:return {'mode':'interpolated','window':window,'other':window[1]}
        other=self.right.nearest(packet['pts_ns'],tolerance_ms=2)
        return {'mode':'direct','other':other} if other is not None else None

    def timing_status(self):
        if self.right is None:return {'ready':False,'mode':'unavailable'}
        now=time.monotonic()
        samples=[p for p in self.camera.samples() if .18<now-p['at']<.6]
        if not samples:return {'ready':False,'mode':'waiting'}
        packet=samples[-1];pair=self.prepare(packet)
        nearest=self.right.nearest(packet['pts_ns'],tolerance_ms=100)
        raw=(nearest['pts_ns']-packet['pts_ns'])/1e6 if nearest else None
        return {'ready':pair is not None,'mode':pair['mode'] if pair else 'waiting',
                'raw_delta_ms':round(raw,2) if raw is not None else None,
                'reference_pts_ns':packet['pts_ns'],'hardware_sync_verified':False}

    def capture(self, packet, wholebody, detector, model, pair=None,observed=None,source='network'):
        if self.geometry is None:return None
        try:
            if packet is None or packet.get('pts_ns') is None:raise ValueError('Capture times are unavailable. Recording the default pose estimate.')
            if isinstance(pair,tuple):pair={'mode':'direct','other':pair[1]}
            if pair is None:pair=self.prepare(packet)
            other=pair['other'] if pair else None
            if other is None:raise ValueError('Too few consecutive frames for timing correction. Recording the default estimate.')
            if observed is None:
                boxes=detector(other['frame'])
                from .stereo_person import select_right
                selected,selection=select_right(self.geometry,wholebody,boxes)
                if selected is None:raise ValueError('Could not uniquely match the person in the right view: '+selection['reason'])
                observation,ms=model.observation(other['frame'],selected[:4])
            else:observation=observed
            delta=(other['pts_ns']-packet['pts_ns'])/1e6
            if pair['mode']=='interpolated':
                result=self.geometry.observe_temporal(packet,pair['window'],[wholebody,observation])
                result['right_source_pts_ns']=[p['pts_ns'] for p in pair['window']]
                result['right_source_sequences']=[p['source_sequence'] for p in pair['window']]
            else:result=self.geometry.observe([packet['frame'],other['frame']],[wholebody,observation],delta)
            if observed is None:result['person_selection']=selection
            result.update(pts_ns=[packet['pts_ns'],other['pts_ns']],
                          sequences=[packet['source_sequence'],other['source_sequence']],observation_source=source)
            result['observation_scores0']=np.asarray(wholebody['scores'])[:23].tolist()
            result['observation_scores1']=np.asarray(observation['scores'])[:23].tolist()
            result['right_wholebody']=observation
            if self.floor:result['floor_id']=self.floor['id']
            with self.lock:
                count=sum(result['valid']);self.error=''
                now=time.monotonic();self.observations.append((now,packet['pts_ns'],source))
                recent=[r for r in self.observations if now-r[0]<10]
                stamps={r[1] for r in recent};span=max((max(stamps)-min(stamps))/1e9,1)
                groups={'head':list(range(5)),'body':list(range(5,17)),
                        'left_foot':[15,17,18,19],'right_foot':[16,20,21,22]}
                self.diagnostic=(packet,other,result)
                self.latest=dict(valid_landmarks=count,total_landmarks=23,pair_delta_ms=round(delta,2),
                                 alignment=pair['mode'],
                                 regions={name:{'valid':sum(result['valid'][j] for j in ids),'total':len(ids)} for name,ids in groups.items()},
                                 rejected=dict(Counter(r for r in result['rejection_reasons'] if r!='valid')),
                                 observed_hz=round(max(0,len(stamps)-1)/span,1),
                                 network_hz=round(len({r[1] for r in recent if r[2]=='network'})/span,1),
                                 source=source,
                                 message=f'Stereo depth coverage: {count}/23 joints · '+('Timing corrected using motion tracking · ' if pair['mode']=='interpolated' else '')+'Missing joints use the default estimate.',
                                 updated_at=time.monotonic())
            return result
        except Exception as exc:
            with self.lock:self.error=str(exc);self.latest={}
            return {'calibration_id':self.geometry.identifier,'available':False,'reason':str(exc)}

    def diagnostic_image(self,camera):
        with self.lock:sample=self.diagnostic
        if sample is None or time.monotonic()-sample[0]['at']>3:
            raise ValueError('Waiting for new joint observations during the workout…')
        packet=sample[camera];row=sample[2];canvas=self.geometry.rectify(packet['frame'],camera)
        points=self.geometry.rectify_points(row[f'points{camera}'],camera)
        for j,p in enumerate(points):
            if not np.isfinite(p).all():continue
            color=(80,230,90) if row['valid'][j] else (30,145,245)
            cv2.circle(canvas,tuple(np.round(p).astype(int)),5,color,-1,cv2.LINE_AA)
            cv2.putText(canvas,str(j),tuple(np.round(p+[6,-5]).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
        label=f"CAM {camera} | {row['observation_source']} | source PTS {packet['pts_ns']}"
        cv2.putText(canvas,label,(16,28),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),2)
        return cv2.imencode('.jpg',canvas,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()

    def rectified(self, camera):
        if self.geometry is None:raise ValueError('No verified calibration is available.')
        source=self.camera if camera==0 else self.right
        packet=source.packet()
        if packet is None or time.monotonic()-packet['at']>1:raise ValueError('Waiting for a fresh camera frame…')
        token=packet['sequence']
        with self.lock:
            cached=self.rectified_cache.get(camera)
            if cached and cached[0]==token:return cached
        image=self.geometry.rectify(packet['frame'],camera)
        jpeg=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()
        result=(token,jpeg,packet['at'])
        with self.lock:self.rectified_cache[camera]=result
        return result
