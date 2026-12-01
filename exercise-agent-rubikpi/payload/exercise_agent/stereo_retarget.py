"""Root-relative stereo constraints. Missing measurements stay unsupported."""
import numpy as np
from .temporal_stereo import timing_supported

DETAIL_IDS=[0,1,2,3,4,17,18,19,20,21,22]


def constraints(rows, grid, body_scale=1.):
    count=len(grid);body=np.zeros((count,17,3),np.float32);weight=np.zeros((count,17),np.float32)
    detail=np.zeros((count,11,3),np.float32);dw=np.zeros((count,11),np.float32)
    times=np.array([r['t'] for r in rows]);mapping={1:12,2:14,3:16,4:11,5:13,6:15,9:0,11:5,12:7,13:9,14:6,15:8,16:10}
    for i,t in enumerate(grid):
        index=int(np.argmin(abs(times-t)))
        if abs(times[index]-t)>.025:continue
        row=rows[index].get('stereo',{})
        if not timing_supported(row):continue
        xyz=np.asarray(row.get('xyz_m',[]),np.float32);valid=np.asarray(row.get('valid',[]),bool)
        score=np.asarray(row.get('scores',[]),np.float32)
        if xyz.shape!=(23,3) or valid.shape!=(23,) or score.shape!=(23,) or not np.isfinite(xyz).all():continue
        if not valid[[11,12]].all():continue
        root=xyz[[11,12]].mean(0)
        relative=(xyz-root)*[1,-1,-1]/body_scale
        for target,source in mapping.items():
            if valid[source]:body[i,target]=relative[source];weight[i,target]=score[source]
        weight[i,0]=min(score[11],score[12]);body[i,0]=0
        if valid[[5,6]].all():
            body[i,8]=relative[[5,6]].mean(0);weight[i,8]=min(score[5],score[6])
            body[i,7]=body[i,8]/2;weight[i,7]=min(weight[i,0],weight[i,8])*.5
        for j,source in enumerate(DETAIL_IDS):
            anchor=root if j<5 else xyz[15 if j<8 else 16]
            anchor_valid=True if j<5 else valid[15 if j<8 else 16]
            if valid[source] and anchor_valid:
                detail[i,j]=(xyz[source]-anchor)*[1,-1,-1]/body_scale
                dw[i,j]=score[source]
    # Surface head markers are fitted by DetailRig, not to skeleton joint pivots.
    weight[:,7:11]=0
    # Use a short median only within valid neighbours.
    for points,scores in ((body,weight),(detail,dw)):
        source=points.copy()
        for i in range(1,count-1):
            if max(grid[i]-grid[i-1],grid[i+1]-grid[i])>.5:continue
            mask=(scores[i-1:i+2]>0).all(0)
            points[i,mask]=np.median(source[i-1:i+2,mask],axis=0)
    return body,weight,detail,dw


def fuse_target(target_cm, stereo_m, confidence):
    result=np.asarray(target_cm,np.float32).copy()
    mask=np.asarray(confidence)>.55
    # Direct metric positions preserve stance width instead of copying a predicted leg spread.
    result[mask]=np.asarray(stereo_m)[mask]*100
    return result,mask
