"""Re-detect sparse whole-body anchors in saved images, outside live inference."""
import argparse,json,time
from pathlib import Path
from .avatar import replay_set
import cv2,numpy as np
from .replay_capture import ImageArchive
from .accelerators import configuration,detector as make_detector
from .wholebody import WholeBodyPose
from .avatar import atomic_json


def detect(root,sid,request,output):
    cv2.setNumThreads(2)
    archive=ImageArchive(root,sid, set_number=replay_set());config=json.loads(Path(request).read_text())
    detector=make_detector(root,configuration(root));started=time.monotonic()
    detection_seconds=0.;pose_seconds=0.
    model=WholeBodyPose(root,threads=2);results=[{},{}];attempts=0
    try:
        for side in (0,1):
            known=config['anchors'][side];last=-float('inf');side_attempts=0
            for i,e in enumerate(archive.entries[side]):
                if e['t']-last<.65:continue
                last=e['t']
                if any(abs(e['t']-a['t'])<.32 and e['set']==a['set'] and e['epoch']==a['epoch'] for a in known):continue
                if side_attempts>=240:break
                attempts+=1;side_attempts+=1
                state=Path(output).parent/'status.json'
                if attempts%10==0 and state.exists():
                    atomic_json(state,dict(state='processing',progress=1,message=f'Checking hands and body in the saved footage: {attempts} scenes analyzed so far.'))
                image=archive.image(e);step=time.monotonic();boxes=detector(image)
                detection_seconds+=time.monotonic()-step
                if len(boxes)!=1:continue
                # Reject a different or distant person, even in a single-person detection.
                near=min(config['rows'],key=lambda r:abs(r['t']-e['t']))
                if near['set']!=e['set']:continue
                expected=np.asarray(near['points'])[5:17];confidence=np.asarray(near['scores'])[5:17]>.55
                x0,y0,x1,y1=boxes[0][:4];center=np.array([(x0+x1)/2,(y0+y1)/2])
                if confidence.sum()<4 or np.linalg.norm(np.median(expected[confidence],axis=0)-center)>.55*(y1-y0):continue
                step=time.monotonic();obs,_=model.observation(image,boxes[0][:4]);pose_seconds+=time.monotonic()-step
                if np.count_nonzero(np.asarray(obs['scores'])[5:17]>.55)<6:continue
                obs['source']='network';results[side][str(i)]=obs
    finally:
        if hasattr(detector,'close'):detector.close()
    Path(output).write_text(json.dumps(dict(signature=config['signature'],anchors=results,attempts=attempts,
        detector_backend=getattr(detector,'backend','CPU'),pose_backend=model.backend,
        elapsed_seconds=time.monotonic()-started,detection_seconds=detection_seconds,pose_seconds=pose_seconds)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--session',required=True);parser.add_argument('--request',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();detect(args.root,args.session,args.request,args.output)
