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
    if len(pairs)<8:raise ValueError('At least eight observations of the stationary board are required.')
    obj=object_points();normals=[];offsets=[];errors=[]
    for pair in pairs:
        ok,rv,tv=cv2.solvePnP(obj,np.asarray(pair[0],np.float32),geometry.K0,geometry.D0)
        if not ok:raise ValueError('Could not calculate the floor board position.')
        rot=cv2.Rodrigues(rv)[0];xyz=obj@rot.T+tv.ravel()
        if np.min(xyz[:,2])<=0:raise ValueError('The board must be visible in front of the camera.')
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
        raise ValueError('The board moved or the two views disagreed. Lay it flat and measure again.')
    if not .2<d<2.5:raise ValueError('Check the camera height above the floor. Place the board on the workout floor, not on a table.')
    x=np.array([1.,0,0]);x-=n*(x@n)
    if np.linalg.norm(x)<.2:raise ValueError('Check the camera orientation.')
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
        self.state={'phase':'idle','count':0,'total':8,'message':'Select the checkbox, then start measuring the floor.','result':None}
        if stereo.geometry:
            result=load_floor(self.root/'runtime/floor_calibration.json',stereo.geometry.identifier)
            if result:self.state.update(phase='complete',count=8,result=result,message='Using the saved floor reference. Measure again if you moved a camera.')

    def status(self):
        with self.lock:return dict(self.state)

    def command(self,action,confirmed=False):
        with self.lock:
            if action=='cancel':
                if self.state['phase']=='capturing':self.state.update(phase='idle',message='Floor measurement stopped. The previous reference is still available.')
            elif action=='start':
                if not confirmed:raise ValueError('Confirm that the board is lying flat on the workout floor.')
                if self.stereo.geometry is None:raise ValueError('Complete camera calibration first.')
                if self.worker and self.worker.is_alive():raise ValueError('Checking the floor. Please wait.')
                self.state.update(phase='capturing',count=0,message='Keep the board still while both cameras locate its squares.')
                self.worker=threading.Thread(target=self.run,daemon=True);self.worker.start()
            else:raise ValueError('Unsupported floor measurement command.')
            return self.status()

    def run(self):
        from .stereo_calibration import distance
        samples=[];anchor=None;last_pts=None;deadline=time.monotonic()+60;first=None
        while time.monotonic()<deadline:
            if self.status()['phase']!='capturing':return
            try:
                left=self.stereo.camera.packet();right=self.stereo.right.nearest(left.get('pts_ns'),100) if left else None
                if not left or not right or time.monotonic()-min(left['at'],right['at'])>.3:
                    raise ValueError('Waiting for fresh frames from both cameras…')
                pts=(left['pts_ns'],right['pts_ns'])
                if last_pts and any(a<=b for a,b in zip(pts,last_pts)):
                    time.sleep(.1);continue
                last_pts=pts;pair=[]
                for packet in (left,right):
                    gray=cv2.cvtColor(packet['frame'],cv2.COLOR_BGR2GRAY)
                    p=floor_corners(gray)
                    if p is None:raise ValueError('Looking for the checkerboard grid. Keep the cameras fixed and make sure the entire pattern is clearly visible in both views.')
                    pair.append(p)
                if anchor is None or max(distance(a,b) for a,b in zip(pair,anchor))>1.2:
                    anchor=pair;samples=[];first=time.monotonic()
                samples.append(pair)
                with self.lock:self.state.update(count=min(len(samples),8),message='Keep the board and cameras still.')
                if len(samples)>=8 and time.monotonic()-first>=3:
                    result=solve_floor(self.stereo.geometry,samples)
                    with self.lock:
                        if self.state['phase']!='capturing':return
                        atomic_json(self.root/'data/floor_calibration'/f"{result['id']}.json",result)
                        atomic_json(self.root/'runtime/floor_calibration.json',result)
                        self.stereo.floor=result
                        self.state.update(phase='complete',count=8,result=result,message='Floor reference saved. Remove the board and start your workout.')
                    return
            except (ValueError,cv2.error) as exc:
                samples=[];anchor=None
                with self.lock:
                    if self.state['phase']!='capturing':return
                    self.state.update(count=0,message=str(exc))
            except Exception:
                with self.lock:self.state.update(phase='error',message='Check the floor measurement connection. The previous reference is still available.')
                return
            time.sleep(.25)
        with self.lock:
            if self.state['phase']=='capturing':self.state.update(phase='idle',message='Measurement timed out. Place the board in both views and start again.')
