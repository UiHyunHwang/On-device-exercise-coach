"""On-board multi-frame body measurements. RGB frames and masks are not persisted."""
import time
from pathlib import Path
import cv2,numpy as np
from .vision import angle,session
LEVELS=[.35,.55,.8,1.0]

class HumanSegmenter:
    def __init__(self,root):
        try:self.session=session(Path(root)/'models/humanseg/model.onnx',threads=2)
        except Exception as exc:raise RuntimeError('Could not load the silhouette model. Check the model installation on the board.') from exc
        self.name=self.session.get_inputs()[0].name
    def __call__(self,image):
        # OpenCV Zoo PPHumanSeg: RGB, 192x192, mean/std=.5.
        x=cv2.resize(image[:,:,::-1],(192,192)).astype(np.float32)/127.5-1
        output=self.session.run(None,{self.name:np.ascontiguousarray(x.transpose(2,0,1)[None])})[0][0]
        prob=cv2.resize(output[1],(image.shape[1],image.shape[0]))
        return (prob>.65).astype(np.uint8)

def validate_pose(points,scores,size,view):
    p=np.asarray(points);s=np.asarray(scores);w,h=size
    if p.shape!=(17,2) or s.shape!=(17,) or not np.isfinite(p).all() or not np.isfinite(s).all():raise ValueError('Try measuring your joints again.')
    required=[0,5,6,11,12,13,14,15,16] if view=='front' else max(([0,5,11,13,15],[0,6,12,14,16]),key=lambda ids:float(np.min(s[ids])))
    if np.min(s[required])<.55 or np.any(p[required]<[w*.025,h*.025]) or np.any(p[required]>[w*.975,h*.975]):raise ValueError('Keep your head and feet fully in view.')
    height=float(np.mean(p[[15,16],1])-p[0,1])
    if height<h*.4:raise ValueError('Step a little closer while keeping your whole body in view.')
    shoulder=np.linalg.norm(p[5]-p[6])/height
    if view=='front' and shoulder<.16:raise ValueError('Face the camera and hold your arms slightly away from your sides.')
    if view=='side' and shoulder>.20:raise ValueError('Turn sideways to the camera.')
    legs=[angle(*p[ids]) for ids in ([11,13,15],[12,14,16]) if np.min(s[ids])>.55]
    if not legs or max(legs)<165:raise ValueError('Stand upright with your knees straight.')
    mid=p[[5,6]].mean(0);hip=p[[11,12]].mean(0)
    if abs(mid[0]-hip[0])>max(10,.15*abs(mid[1]-hip[1])):raise ValueError('Stand upright and keep the camera level.')
    if view=='front' and (min(s[[9,10]])<.5 or p[9,0]>p[11,0]-height*.08 or p[10,0]<p[12,0]+height*.08):
        # Camera mirroring does not affect coordinates; accept either anatomical ordering.
        wrists=sorted(p[[9,10],0]);hips=sorted(p[[11,12],0])
        if min(s[[9,10]])<.5 or wrists[0]>hips[0]-height*.08 or wrists[1]<hips[1]+height*.08:raise ValueError('Move both arms a little farther from your torso so its outline is visible.')
    return height

def silhouette_features(mask,p,view):
    """Central connected row widths, normalized by segmented crown-to-floor height."""
    h,w=mask.shape;p=np.asarray(p);center=p[[11,12]].mean(0)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    x,y=np.clip(np.round(center).astype(int),[0,0],[w-1,h-1]);label=labels[y,x]
    if not label:raise ValueError('Could not separate your silhouette from the background. Try brighter lighting and contrasting clothing.')
    x0,y0,bw,bh,area=stats[label]
    if y0<3 or y0+bh>h-3 or x0<2 or x0+bw>w-2 or bh<h*.4:raise ValueError('Your full silhouette must be visible from head to toe.')
    if not .12<area/max(bw*bh,1)<.95:raise ValueError('Could not measure a stable body outline.')
    binary=labels==label;shoulder=p[[5,6]].mean(0);hip=p[[11,12]].mean(0);widths=[]
    for level in LEVELS:
        c=shoulder*(1-level)+hip*level;xx=int(round(c[0]));yy=int(round(c[1]));values=[]
        for row in range(max(0,yy-2),min(h,yy+3)):
            if not 0<=xx<w or not binary[row,xx]:continue
            left=xx;right=xx
            while left>0 and binary[row,left-1]:left-=1
            while right<w-1 and binary[row,right+1]:right+=1
            values.append((right-left+1)/bh)
        if len(values)<3:raise ValueError('Your torso is obscured. Move your arms away from your sides.')
        widths.append(float(np.median(values)))
    lo,hi=(.10,.32) if view=='front' else (.065,.27)
    if not all(lo<v<hi for v in widths):raise ValueError('Could not see your torso clearly. Wear fitted clothing and keep your arms clear of your torso.')
    return {'height_px':float(bh),'width_ratios':widths,'levels':LEVELS,'area_fraction':float(area/(h*w))}

def aggregate(samples,view):
    if len(samples)<8:raise ValueError('Too few stable measurements. Hold still and try again.')
    sizes={tuple(r['size']) for r in samples}
    if len(sizes)!=1:raise ValueError('The frame size changed. Take another measurement.')
    heights=np.array([r['silhouette']['height_px'] for r in samples]);widths=np.array([r['silhouette']['width_ratios'] for r in samples]);p=np.array([r['points'] for r in samples]);scores=np.array([r['scores'] for r in samples])
    # Translation is removed only for a stability check; saved points retain source coordinates.
    normalized=(p-p[:,[11,12]].mean(1)[:,None])/heights[:,None,None]
    jitter=float(np.median(np.linalg.norm(normalized[:,5:]-np.median(normalized[:,5:],axis=0),axis=-1)))
    spread=np.median(np.abs(widths-np.median(widths,axis=0)),axis=0)
    if jitter>.012 or float(np.max(spread))>.012 or float(np.std(heights)/np.mean(heights))>.025:raise ValueError('Your pose or outline changed during capture. Hold the same pose and try again.')
    return {'version':2,'view':view,'points':np.median(p,axis=0).tolist(),'scores':np.percentile(scores,20,axis=0).tolist(),
            'size':samples[0]['size'],'at':time.time(),'sample_count':len(samples),'height_px':float(np.median(heights)),
            'width_ratios':np.median(widths,axis=0).tolist(),'width_mad':spread.tolist(),'levels':LEVELS,'jitter':jitter}
