"""A stationary board defines the floor only after the user places it flat."""
import hashlib,json,threading,time
from pathlib import Path
import cv2
import numpy as np
from .avatar import atomic_json


def floor_corners(gray):
    from .stereo_calibration import GRID,ordered
    for scale in (1,2,3):
        image=gray if scale==1 else cv2.resize(gray,None,fx=1,fy=scale)
        ok,points=cv2.findChessboardCornersSB(image,GRID,cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:continue
        # Undo resize pixel-center mapping before geometric validation.
        points[:,:,1]=(points[:,:,1]+.5)/scale-.5
        return ordered(points)
    return None


def solve_floor(geometry,pairs):
    from .stereo_calibration import object_points
    if len(pairs)<8:raise ValueError('정지한 판을 8번 이상 확인해야 해요.')
    obj=object_points();normals=[];offsets=[];errors=[]
    for pair in pairs:
        ok,rv,tv=cv2.solvePnP(obj,np.asarray(pair[0],np.float32),geometry.K0,geometry.D0)
        if not ok:raise ValueError('바닥판 위치를 계산하지 못했어요.')
        rot=cv2.Rodrigues(rv)[0];xyz=obj@rot.T+tv.ravel()
        if np.min(xyz[:,2])<=0:raise ValueError('판이 카메라 앞에 보여야 해요.')
        for i in (0,1):
            r=rot if i==0 else geometry.R@rot
            t=tv if i==0 else geometry.R@tv+geometry.T
            projected=cv2.projectPoints(obj,cv2.Rodrigues(r)[0],t,getattr(geometry,f'K{i}'),getattr(geometry,f'D{i}'))[0][:,0]
            errors.extend(np.linalg.norm(projected-pair[i],axis=1).tolist())
        normal=rot[:,2]
        if normal@tv.ravel()>0:normal=-normal
        normals.append(normal);offsets.append(float(-normal@tv.ravel()))
    n=np.mean(normals,axis=0);n/=np.linalg.norm(n);d=float(np.median(offsets))
    angles=np.degrees(np.arccos(np.clip(np.asarray(normals)@n,-1,1)))
    metrics={'reprojection_p95_px':float(np.percentile(errors,95)),
             'normal_spread_deg':float(max(angles)),'height_spread_m':float(np.ptp(offsets)),
             'camera_height_m':d}
    if metrics['reprojection_p95_px']>2 or max(angles)>2 or np.ptp(offsets)>.02:
        raise ValueError('판의 흔들림이나 좌우 위치 오차가 커요. 평평하게 놓고 다시 측정해 주세요.')
    if not .2<d<2.5:raise ValueError('카메라와 바닥의 높이를 확인해 주세요. 판은 책상 대신 실제 바닥에 놓아야 해요.')
    x=np.array([1.,0,0]);x-=n*(x@n)
    if np.linalg.norm(x)<.2:raise ValueError('카메라 방향을 확인해 주세요.')
    x/=np.linalg.norm(x);rotation=np.stack((x,n,np.cross(x,n)))
    result={'version':1,'calibration_id':geometry.identifier,'normal':n.tolist(),'offset_m':d,
            'camera_to_world':rotation.tolist(),'metrics':metrics,'samples':len(pairs),
            'user_confirmed_floor':True,'independent_distance_verified':False,'created_at':time.time()}
    result['id']=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:16]
    return result


def load_floor(path,calibration_id):
    try:
        data=json.loads(Path(path).read_text());n=np.asarray(data['normal']);r=np.asarray(data['camera_to_world'])
        if data['calibration_id']!=calibration_id or data.get('user_confirmed_floor') is not True:return None
        if n.shape!=(3,) or r.shape!=(3,3) or not np.isfinite(r).all():return None
        if abs(np.linalg.norm(n)-1)>1e-5 or not np.allclose(r@r.T,np.eye(3),atol=1e-5):return None
        if not np.allclose(r[1],n,atol=1e-5) or np.linalg.det(r)<.99 or not .2<float(data['offset_m'])<2.5:return None
        return data
    except (OSError,ValueError,KeyError,TypeError):return None


class FloorCalibration:
    def __init__(self,root,stereo):
        self.root=Path(root);self.stereo=stereo;self.lock=threading.RLock();self.worker=None
        self.state={'phase':'idle','count':0,'total':8,'message':'확인란을 선택하고 바닥 측정을 시작해 주세요.','result':None}
        if stereo.geometry:
            result=load_floor(self.root/'runtime/floor_calibration.json',stereo.geometry.identifier)
            if result:self.state.update(phase='complete',count=8,result=result,message='저장된 바닥 기준을 사용해요. 카메라를 옮겼다면 다시 측정해 주세요.')

    def status(self):
        with self.lock:return dict(self.state)

    def command(self,action,confirmed=False):
        with self.lock:
            if action=='cancel':
                if self.state['phase']=='capturing':self.state.update(phase='idle',message='바닥 측정을 멈췄어요. 기존 기준은 보존됩니다.')
            elif action=='start':
                if not confirmed:raise ValueError('판이 실제 바닥에 평평하게 놓였는지 확인해 주세요.')
                if self.stereo.geometry is None:raise ValueError('카메라 보정을 먼저 완료해야 해요.')
                if self.worker and self.worker.is_alive():raise ValueError('바닥을 확인하고 있어요. 잠시 기다려 주세요.')
                self.state.update(phase='capturing',count=0,message='판을 움직이지 마세요. 양쪽에서 칸을 찾고 있어요.')
                self.worker=threading.Thread(target=self.run,daemon=True);self.worker.start()
            else:raise ValueError('지원하지 않는 바닥 측정 명령입니다.')
            return self.status()

    def run(self):
        from .stereo_calibration import distance
        samples=[];anchor=None;last_pts=None;deadline=time.monotonic()+60;first=None
        while time.monotonic()<deadline:
            if self.status()['phase']!='capturing':return
            try:
                left=self.stereo.camera.packet();right=self.stereo.right.nearest(left.get('pts_ns'),100) if left else None
                if not left or not right or time.monotonic()-min(left['at'],right['at'])>.3:
                    raise ValueError('두 카메라의 최신 영상을 기다리고 있어요.')
                pts=(left['pts_ns'],right['pts_ns'])
                if last_pts and any(a<=b for a,b in zip(pts,last_pts)):
                    time.sleep(.1);continue
                last_pts=pts;pair=[]
                for packet in (left,right):
                    gray=cv2.cvtColor(packet['frame'],cv2.COLOR_BGR2GRAY)
                    p=floor_corners(gray)
                    if p is None:raise ValueError('판의 격자 검출을 기다리고 있어요. 양쪽 영상에서 판 전체와 무늬가 선명한지 확인해 주세요. 카메라는 움직이지 마세요.')
                    pair.append(p)
                if anchor is None or max(distance(a,b) for a,b in zip(pair,anchor))>1.2:
                    anchor=pair;samples=[];first=time.monotonic()
                samples.append(pair)
                with self.lock:self.state.update(count=min(len(samples),8),message='좋아요. 판과 카메라를 그대로 유지해 주세요.')
                if len(samples)>=8 and time.monotonic()-first>=3:
                    result=solve_floor(self.stereo.geometry,samples)
                    with self.lock:
                        if self.state['phase']!='capturing':return
                        atomic_json(self.root/'data/floor_calibration'/f"{result['id']}.json",result)
                        atomic_json(self.root/'runtime/floor_calibration.json',result)
                        self.stereo.floor=result
                        self.state.update(phase='complete',count=8,result=result,message='바닥 기준 저장 완료. 판을 치우고 운동해도 돼요.')
                    return
            except (ValueError,cv2.error) as exc:
                samples=[];anchor=None
                with self.lock:
                    if self.state['phase']!='capturing':return
                    self.state.update(count=0,message=str(exc))
            except Exception:
                with self.lock:self.state.update(phase='error',message='바닥 측정 연결을 확인해 주세요. 기존 기준은 보존됩니다.')
                return
            time.sleep(.25)
        with self.lock:
            if self.state['phase']=='capturing':self.state.update(phase='idle',message='시간이 지났어요. 판을 양쪽 화면에 놓은 뒤 다시 시작해 주세요.')
