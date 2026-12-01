"""Short image tracks between network samples, used only by replay."""
import time
import cv2
import numpy as np
from .temporal_stereo import track
from .avatar import record_pose


def observation(points,scores):
    p=np.zeros((133,2));s=np.zeros(133);n=len(points);p[:n]=points;s[:n]=scores
    return {'points':p.round(3).tolist(),'scores':s.round(3).tolist(),
            'layout':'coco_wholebody_133','model':'short_flow_133','source':'optical_flow'}


def track_replay(root,stereo,sid,packet,pair,result,record,context,wholebody=None):
    if context is None or not result or result.get('available') is False or not pair:return 0
    if 'observation_scores1' not in result:return 0
    state=context()
    def allowed(state,p):
        return (state.get('session_id')==sid and state.get('active') and state.get('phase')=='exercising'
                and state.get('set')==record['set_number'] and state.get('people')==1
                and p['at']>=state.get('since',float('inf')))
    if not allowed(state,packet):return 0
    seed_epoch=state['epoch'];other=pair['other'];seed_pts=packet['pts_ns'];saved=0;last_written=seed_pts
    lp=np.asarray(result['points0'],np.float32);rp=np.asarray(result['points1'],np.float32)
    ls=np.asarray(result['observation_scores0'],float);rs=np.asarray(result['observation_scores1'],float)
    if wholebody is not None and result.get('right_wholebody'):
        lp=np.asarray(wholebody['points'],np.float32);ls=np.asarray(wholebody['scores'],float)
        rp=np.asarray(result['right_wholebody']['points'],np.float32);rs=np.asarray(result['right_wholebody']['scores'],float)
    lg=cv2.cvtColor(packet['frame'],cv2.COLOR_BGR2GRAY);rg=cv2.cvtColor(other['frame'],cv2.COLOR_BGR2GRAY)
    last_left=packet;last_right=other
    # Retain capture timestamps. Tracking never writes to the repetition counter.
    for p in stereo.camera.samples():
        if p['pts_ns']<=seed_pts:continue
        age=(p['pts_ns']-seed_pts)/1e9
        if age>1.6:break
        state=context()
        if state.get('epoch')!=seed_epoch or not allowed(state,p):break
        dt=(p['pts_ns']-last_left['pts_ns'])/1e9
        if not 0<dt<.25:break
        current=cv2.cvtColor(p['frame'],cv2.COLOR_BGR2GRAY)
        lp,valid=track(lg,current,lp);ls*=valid;lg=current;last_left=p
        if (p['pts_ns']-last_written)<180_000_000:continue
        prepared=stereo.prepare(p)
        if not prepared:continue
        right=prepared['other'];dt=(right['pts_ns']-last_right['pts_ns'])/1e9
        if not 0<=dt<.4:break
        if dt:
            current=cv2.cvtColor(right['frame'],cv2.COLOR_BGR2GRAY)
            rp,valid=track(rg,current,rp);rs*=valid;rg=current;last_right=right
        decay=np.exp(-age*.18);left_obs=observation(lp,ls*decay);right_obs=observation(rp,rs*decay)
        if sum(np.minimum(ls[:23],rs[:23])>.55)<6:break
        measured=stereo.capture(p,left_obs,None,None,pair=prepared,observed=right_obs,source='optical_flow')
        state=context()
        if state.get('epoch')!=seed_epoch or not allowed(state,p):break
        args=dict(record);args.update(at=p['at'],sequence=p['sequence'],shape=p['frame'].shape,
                                      points=lp[:17],scores=ls[:17]*decay,valid=False)
        if record_pose(root,sid,**args,wholebody=left_obs,stereo=measured,tracking_only=True):saved+=1
        last_written=p['pts_ns']
    return saved
