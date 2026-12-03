"""Foreground feature tracks checked against detections in both time directions."""
import copy
import json
import hashlib,os,subprocess
from functools import lru_cache
from pathlib import Path
from .avatar import replay_folder, replay_set
import cv2
import numpy as np
from .replay_capture import ImageArchive
from .replay_tracking import observation
from .temporal_stereo import track


class Foreground:
    def __init__(self,root):
        self.net=cv2.dnn.readNetFromONNX(str(Path(root)/'models/humanseg/model.onnx'))

    def __call__(self,image):
        x=cv2.resize(image[:,:,::-1],(192,192)).astype(np.float32)/127.5-1
        self.net.setInput(np.ascontiguousarray(x.transpose(2,0,1)[None]))
        probability=self.net.forward()[0,1]
        return (cv2.resize(probability,(image.shape[1],image.shape[0]))>.65).astype(np.uint8)


def surface_features(gray,points,scores,mask):
    features=[];owners=[]
    interior=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))
    for j in list(range(5,17))+[91,112]:
        if scores[j]<.55:continue
        region=np.zeros_like(interior)
        cv2.circle(region,tuple(np.round(points[j]).astype(int)),22,1,-1)
        corners=cv2.goodFeaturesToTrack(gray,6,.025,5,mask=region*interior)
        if corners is not None:
            features.extend(corners[:,0]);owners.extend([j]*len(corners))
    return np.asarray(features,np.float32).reshape(-1,2),np.asarray(owners,int)


def propagate(images,points,scores,mask):
    p=np.asarray(points,np.float32).copy();s=np.asarray(scores,float).copy()
    features,owners=surface_features(images[0],p,s,mask)
    alive=np.ones(len(features),bool);out=[(p.copy(),s.copy())]
    for previous,current in zip(images,images[1:]):
        joint_ids=np.arange(len(p));feature_ids=np.flatnonzero(alive)
        tracked,good=track(previous,current,np.concatenate((p[joint_ids],features[feature_ids])))
        next_p=p.copy();valid=np.zeros(len(p),bool);n=len(joint_ids)
        next_p[joint_ids]=tracked[:n];valid[joint_ids]=good[:n]
        next_features=features.copy();next_features[feature_ids]=tracked[n:];alive[feature_ids]&=good[n:]
        for j in np.unique(owners):
            use=(owners==j)&alive
            if use.sum()<3:continue
            delta=next_features[use]-features[use];shift=np.median(delta,axis=0)
            if np.max(np.linalg.norm(delta-shift,axis=1))>2:continue
            predicted=p[j]+shift
            if valid[j] and np.linalg.norm(predicted-next_p[j])<3:
                next_p[j]=.75*next_p[j]+.25*predicted
            elif not valid[j]:
                next_p[j]=predicted;valid[j]=True;s[j]*=.8
        s*=valid;features=next_features;p=next_p
        out.append((p.copy(),s.copy()))
    return out,len(features)


def interval_tracks(images,first,last,mask0,mask1,times):
    a=np.asarray(first['points']);b=np.asarray(last['points'])
    sa=np.asarray(first['scores']);sb=np.asarray(last['scores'])
    if a.shape!=(133,2) or b.shape!=(133,2):return [],0
    forward,n0=propagate(images,a,sa,mask0)
    backward,n1=propagate(images[::-1],b,sb,mask1);backward=backward[::-1]
    threshold=np.full(133,5.);threshold[91:]=3.
    anchored=(np.linalg.norm(forward[-1][0]-b,axis=1)<threshold)&(np.linalg.norm(backward[0][0]-a,axis=1)<threshold)
    results=[];duration=times[-1]-times[0]
    for i,(f,r) in enumerate(zip(forward,backward)):
        u=(times[i]-times[0])/duration;p=f[0]*(1-u)+r[0]*u
        good=anchored&(np.linalg.norm(f[0]-r[0],axis=1)<threshold)
        s=np.minimum(f[1],r[1])*good*np.exp(-.08*min(times[i]-times[0],times[-1]-times[i]))
        results.append(observation(p,s))
    return results,n0+n1


def enrich_rows(root,sid,rows,status=None,segmenter=None):
    archive=ImageArchive(root,sid, set_number=replay_set())
    report=dict(version=1,archive_frames=[len(e) for e in archive.entries],tracked_frames=[0,0],
                added_pose_frames=0,hand_track_frames=[0,0],surface_features=0,stereo_frames=0,
                mode='bidirectional_133_foreground_features',errors=[])
    if not archive.entries[0]:report['mode']='no_saved_images';return rows,report
    folder=replay_folder(root, sid);folder.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(b'visual-observations-set1-v5'+json.dumps(rows,sort_keys=True).encode()+(archive.folder/'index.jsonl').read_bytes())
    paths=list(archive.folder.glob('camera*.mjpg'))+[Path(root)/p for p in ('runtime/accelerators.json','models/humanseg/model.onnx','models/rtmw_wholebody/end2end.onnx','models/npu/detector_w8a8.bin','models/yolox_tiny/end2end.onnx')]
    paths += [Path(root)/'data/poses/calibrations'/f'{c}.json' for c in sorted({r.get('camera_calibration') for r in rows if r.get('camera_calibration')})]
    for path in paths:
        if path.exists():digest.update(f'{path.name}:{path.stat().st_size}:{path.stat().st_mtime_ns}'.encode())
    signature=digest.hexdigest();cache_path=folder/'visual_cache.json';observations_path=folder/'visual_observations.jsonl'
    use_cache=segmenter is None
    if use_cache and cache_path.exists() and observations_path.exists():
        try:cached=json.loads(cache_path.read_text())
        except (ValueError,OSError):cached={}
        raw=observations_path.read_bytes()
        if cached.get('signature')==signature and cached.get('observations_sha256')==hashlib.sha256(raw).hexdigest():
            report=dict(cached['report'],cache_hit=True)
            if status:status(2,'Loaded the saved video analysis.')
            return [json.loads(line) for line in raw.splitlines()],report
    cache_signature=signature
    if segmenter is None:
        segmenter=Foreground(root)
    @lru_cache(maxsize=8)
    def image(side,i):return archive.image(archive.entries[side][i])
    @lru_cache(maxsize=64)
    def gray(side,i):return cv2.cvtColor(image(side,i),cv2.COLOR_BGR2GRAY)
    @lru_cache(maxsize=4)
    def mask(side,i):return segmenter(image(side,i))
    tracks=[{},{}];anchors=[{},{}]
    left_index={(e['at'],e['sequence']):i for i,e in enumerate(archive.entries[0])}
    # PTS can restart. Match the right seed to the same capture epoch as the left.
    right_index={(e['pts_ns'],e['epoch']):i for i,e in enumerate(archive.entries[1])}
    for row in rows:
        whole=row.get('wholebody',{})
        if row.get('observation_source')!='network' or whole.get('source')=='optical_flow':continue
        i=left_index.get((row.get('at'),row.get('camera_sequence')))
        if i is None or len(whole.get('points',[]))!=133:continue
        anchors[0][i]=whole
        stereo=row.get('stereo',{});right=stereo.get('right_wholebody');pts=stereo.get('pts_ns',[])
        if right and len(pts)==2:
            j=right_index.get((pts[1],archive.entries[0][i]['epoch']))
            if j is not None:anchors[1][j]=right
    python=Path(root)/'.venv/bin/python'
    report['redetected_frames']=[0,0]
    if python.exists():
        folder=replay_folder(root, sid);folder.mkdir(parents=True,exist_ok=True)
        config_path=Path(root)/'runtime/accelerators.json'
        config_bytes=config_path.read_bytes() if config_path.exists() else b''
        signature=hashlib.sha256(b'keyframes-set1-v3'+config_bytes+(archive.folder/'index.jsonl').read_bytes()+json.dumps(rows,sort_keys=True).encode()).hexdigest()
        path=folder/'visual_keyframes.json';cached=json.loads(path.read_text()) if path.exists() else {}
        if cached.get('signature')!=signature:
            request=dict(signature=signature,rows=rows,anchors=[[archive.entries[side][i] for i in anchors[side]] for side in (0,1)])
            request_path=folder/'visual_request.json';request_path.write_text(json.dumps(request))
            if status:status(1,'Detecting additional hand and body joints in the saved footage…')
            with (folder/'visual_keyframes.log').open('w') as log:
                completed=subprocess.run([str(python),'-m','exercise_agent.visual_keyframes','--root',str(root),
                    '--session',sid,'--request',str(request_path),'--output',str(path)],cwd=root,
                    env={**os.environ,'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'},stdout=log,stderr=subprocess.STDOUT,timeout=1200)
            if completed.returncode:raise RuntimeError('Saved-image landmark detection failed')
            cached=json.loads(path.read_text())
        report['detector_backend']=cached.get('detector_backend','CPU')
        report['pose_backend']=cached.get('pose_backend','RTMW whole-body FP32 CPU')
        report['redetection_seconds']=cached.get('elapsed_seconds')
        for side in (0,1):
            extra={int(k):v for k,v in cached['anchors'][side].items()}
            report['redetected_frames'][side]=len(extra);anchors[side].update(extra)
    for side in (0,1):
        entries=archive.entries[side];ids=sorted(anchors[side]);tracks[side].update(anchors[side])
        for start,end in zip(ids,ids[1:]):
            chunk=entries[start:end+1];times=np.array([e['pts_ns']/1e9 for e in chunk])
            if (len(chunk)<3 or times[-1]-times[0]>3.5 or np.any(np.diff(times)<=0)
                or np.any(np.diff(times)>.22) or len({(e['set'],e['epoch'],tuple(e['size'])) for e in chunk})!=1):continue
            if status:status(2,f'Tracking hand and clothing features in the original footage from camera {side+1}')
            try:
                masks=[mask(side,start),mask(side,end)]
                if any(np.mean(m)<.01 or np.mean(m)>.85 for m in masks):continue
                found,count=interval_tracks([gray(side,k) for k in range(start,end+1)],
                                            anchors[side][start],anchors[side][end],*masks,times)
                report['surface_features']+=count
                for k,obs in zip(range(start+1,end),found[1:-1]):
                    if np.count_nonzero(np.asarray(obs['scores'])>.55)<6:continue
                    tracks[side][k]=obs;report['tracked_frames'][side]+=1
            except (ValueError,cv2.error) as exc:report['errors'].append(str(exc)[:120])
    result=copy.deepcopy(rows);existing={(r.get('at'),r.get('camera_sequence')):r for r in result}
    geometry=None;cal_ids={r.get('camera_calibration') for r in rows if r.get('camera_calibration')}
    if len(cal_ids)==1:
        from .stereo import StereoGeometry
        path=Path(root)/'data/poses/calibrations'/f'{next(iter(cal_ids))}.json'
        if path.exists():
            candidate=StereoGeometry(path)
            if candidate.identifier in cal_ids:geometry=candidate
    floors={r.get('stereo',{}).get('floor_id') for r in rows if r.get('stereo',{}).get('floor_id')}
    floor=next(iter(floors)) if len(floors)==1 else None
    right_entries=archive.entries[1];last_added=-float('inf');original_times=np.array([r['t'] for r in rows])
    for i,obs in sorted(tracks[0].items()):
        entry=archive.entries[0][i];key=(entry['at'],entry['sequence']);row=existing.get(key)
        redetected=i in anchors[0] and key not in existing
        scores=np.asarray(obs['scores']);points=np.asarray(obs['points'])
        if row is None:
            if (entry['t']-last_added<.14 or np.min(abs(original_times-entry['t']))<.12
                    or np.count_nonzero(scores[5:17]>.55)<6):continue
            row=dict(t=entry['t'],at=entry['at'],camera_sequence=entry['sequence'],size=entry['size'],
                     set=entry['set'],valid=False,schema_version=3,observation_source='network' if redetected else 'optical_flow',
                     time_source='archived_camera_timestamp',points=points[:17].tolist(),scores=scores[:17].tolist())
            result.append(row);existing[key]=row;last_added=entry['t'];report['added_pose_frames']+=1
        # Independent network body observations remain the primary evidence.
        if row.get('wholebody',{}).get('source')!='optical_flow' and len(row.get('wholebody',{}).get('points',[]))==133:continue
        row['wholebody']=obs;row['visual_tracking']='network_redetection' if i in anchors[0] else 'bidirectional_foreground'
        for side,start in enumerate((91,112)):
            report['hand_track_frames'][side]+=int(i not in anchors[0] and np.count_nonzero(scores[start:start+21]>.55)>=12)
        if geometry is None or row.get('stereo',{}).get('available',False):continue
        candidates=[j for j,e in enumerate(right_entries) if e['epoch']==entry['epoch'] and e['set']==entry['set'] and e['pts_ns']<=entry['pts_ns']]
        if not candidates:continue
        j=candidates[-1]
        if j<1 or j+1>=len(right_entries) or j not in tracks[1]:continue
        window=right_entries[j-1:j+2];stamps=[e['pts_ns'] for e in window]
        if (len({(e['epoch'],e['set']) for e in window})!=1 or not stamps[1]<=entry['pts_ns']<stamps[2]
                or np.any(np.diff(stamps)<=0) or np.any(np.diff(stamps)>90_000_000)):continue
        try:
            packet={**entry,'frame':image(0,i)}
            packets=[{**e,'frame':image(1,k)} for k,e in zip(range(j-1,j+2),window)]
            measured=geometry.observe_temporal(packet,packets,[obs,tracks[1][j]])
            measured.update(observation_source='recorded_image_reanalysis',
                            landmark_sources=[obs.get('source','network'),tracks[1][j].get('source','network')],pts_ns=[entry['pts_ns'],stamps[1]],
                            right_source_pts_ns=stamps,right_source_sequences=[e['source_sequence'] for e in window],
                            sequences=[entry['source_sequence'],window[1]['source_sequence']])
            if floor:measured['floor_id']=floor
            old=sum(row.get('stereo',{}).get('valid',[]))
            if sum(measured['valid'])>old:
                row.update(stereo=measured,camera_calibration=geometry.identifier);report['stereo_frames']+=1
        except (ValueError,cv2.error) as exc:report['errors'].append(str(exc)[:120])
    result.sort(key=lambda r:r['t']);report['errors']=report['errors'][:5]
    folder=replay_folder(root, sid);folder.mkdir(parents=True,exist_ok=True)
    (folder/'visual_tracking.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    with (folder/'visual_observations.jsonl').open('w') as stream:
        for row in result:stream.write(json.dumps(row,allow_nan=False)+'\n')
    if use_cache:
        from .avatar import atomic_json
        atomic_json(cache_path,dict(signature=cache_signature,observations_sha256=hashlib.sha256(observations_path.read_bytes()).hexdigest(),report=report))
    report['cache_hit']=False
    return result,report
