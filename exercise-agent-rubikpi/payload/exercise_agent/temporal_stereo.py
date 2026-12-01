"""Sparse optical-flow alignment. Original sensor timestamps stay unchanged."""
import cv2
import numpy as np


def track(source,target,points,guess=None):
    p=np.ascontiguousarray(points,dtype=np.float32).reshape(-1,1,2)
    if not len(p):return p.reshape(-1,2),np.zeros(0,bool)
    q=None if guess is None else np.asarray(guess,np.float32).reshape(-1,1,2).copy()
    flags=0 if guess is None else cv2.OPTFLOW_USE_INITIAL_FLOW
    # Include nearby fabric detail without relaxing correspondence checks.
    q,ok,_=cv2.calcOpticalFlowPyrLK(source,target,p,q,winSize=(31,31),maxLevel=2,flags=flags,
        criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))
    if q is None:return p.reshape(-1,2).copy(),np.zeros(len(p),bool)
    back,reverse,_=cv2.calcOpticalFlowPyrLK(target,source,q,p.copy(),winSize=(31,31),maxLevel=2,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    if back is None:return q.reshape(-1,2),np.zeros(len(p),bool)
    p=p.reshape(-1,2);q=q.reshape(-1,2)
    valid=ok.ravel().astype(bool)&reverse.ravel().astype(bool)
    valid &= np.linalg.norm(back.reshape(-1,2)-p,axis=1)<.75
    h,w=source.shape
    valid &= np.isfinite(p).all(1)&np.isfinite(q).all(1)
    for a in (p,q):valid &= (a[:,0]>8)&(a[:,0]<w-8)&(a[:,1]>8)&(a[:,1]<h-8)
    ids=np.flatnonzero(valid)
    if len(ids):
        pa=np.stack([cv2.getRectSubPix(source,(21,21),tuple(map(float,p[j]))) for j in ids]).astype(float).reshape(len(ids),-1)
        pb=np.stack([cv2.getRectSubPix(target,(21,21),tuple(map(float,q[j]))) for j in ids]).astype(float).reshape(len(ids),-1)
        pa-=pa.mean(1,keepdims=True);pb-=pb.mean(1,keepdims=True)
        den=np.linalg.norm(pa,axis=1)*np.linalg.norm(pb,axis=1)
        valid[ids]&=(pa.std(1)>=6)&(pb.std(1)>=6)&(den>=1)&((pa*pb).sum(1)/np.maximum(den,1e-12)>=.75)
    return np.nan_to_num(q),valid


def align(left,right_images,left_points,right_before,target_pts,source_pts):
    stamps=np.asarray(source_pts,dtype=np.int64)
    if stamps.shape!=(3,):raise ValueError('Three right frames are required')
    dt=np.diff(stamps)/1e9
    if not np.all((dt>0)&(dt<=.09)) or not stamps[1]<=target_pts<stamps[2]:
        raise ValueError('Temporal alignment needs consecutive bracketing frames')
    alpha=float((target_pts-stamps[1])/(stamps[2]-stamps[1]))
    previous,before,after=right_images
    predicted_after,model_valid=track(before,after,right_before)
    p0,valid0=track(left,before,left_points,right_before)
    p1,valid1=track(left,after,left_points,predicted_after)
    valid=valid0&valid1&model_valid
    valid &= (np.linalg.norm(p0-right_before,axis=1)<10)&(np.linalg.norm(p1-predicted_after,axis=1)<10)
    tracked_after,cycle=track(before,after,p0,p1)
    pprev,history=track(before,previous,p0)
    valid &= cycle&history&(np.linalg.norm(tracked_after-p1,axis=1)<.75)
    velocity=(p1-p0)/dt[1];past_velocity=(p0-pprev)/dt[0]
    acceleration=(velocity-past_velocity)/((dt[0]+dt[1])/2)
    # Curvature is a rejection screen, not a guaranteed error bound.
    curvature=.5*np.linalg.norm(acceleration,axis=1)*(alpha*dt[1])*((1-alpha)*dt[1])
    valid &= (np.linalg.norm(velocity,axis=1)<300)&(curvature<.5)
    result=p0*(1-alpha)+p1*alpha
    meta={'method':'flow_bracket_v1','target_pts_ns':int(target_pts),
          'source_pts_ns':stamps.tolist(),'alpha':alpha,'span_ms':float(dt[1]*1000),
          'raw_nearest_delta_ms':float(min(abs(stamps[1:]-target_pts))/1e6),
          'estimated':True,'valid':valid.tolist(),'curvature_px':curvature.round(4).tolist()}
    return result,valid,meta


def timing_supported(row):
    if row.get('available') is False:return False
    alignment=row.get('temporal_alignment')
    if alignment is None:return abs(row.get('pair_delta_ms',999))<=20
    try:
        stamps=np.asarray(alignment['source_pts_ns'],np.int64);target=int(alignment['target_pts_ns'])
        if stamps.shape!=(3,) or alignment['method']!='flow_bracket_v1' or alignment.get('estimated') is not True:return False
        gaps=np.diff(stamps)/1e6
        alpha=float(alignment['alpha']);expected=(target-stamps[1])/(stamps[2]-stamps[1]) if gaps[1]>0 else -1
        mask=np.asarray(alignment['valid'],bool);curvature=np.asarray(alignment['curvature_px'],float)
        valid=np.asarray(row.get('valid',[]),bool)
        return bool(np.all((gaps>0)&(gaps<=90)) and stamps[1]<=target<stamps[2]
                    and np.isfinite(alpha) and abs(alpha-expected)<1e-6
                    and mask.shape==curvature.shape==valid.shape==(23,) and np.isfinite(curvature).all()
                    and np.all(~valid|(mask&(curvature<.5))))
    except (KeyError,ValueError,TypeError,OverflowError):return False
