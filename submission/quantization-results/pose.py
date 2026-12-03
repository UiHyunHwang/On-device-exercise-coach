"""Evaluate matched person crops and class-0 boxes from the COCO8-pose archive."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from exercise_agent.vision import Detector, Pose, crop, session
from exercise_agent.npu import NPUDetector, NPUPose, dark_decode

cache, root = map(lambda s: Path(s).resolve(), sys.argv[1:3])
name = sys.argv[3]
data = cache/'coco8-pose'
samples = []
cv2.setNumThreads(1)
for p in sorted(data.glob('images/*/*.jpg')):
    image = cv2.imread(str(p))
    h, w = image.shape[:2]
    labels = np.loadtxt(data/'labels'/p.parent.name/(p.stem+'.txt'), ndmin=2)
    people = []
    for row in labels:
        c = row[1:3]*[w,h]
        half = row[3:5]*[w,h]/2
        gt = row[5:].reshape(-1,3)*[w,h,1]
        people.append((np.r_[c-half,c+half], gt))
    samples.append((p.stem, image, people))

rows = []
detector_test = name.startswith('yolox_')
if name == 'yolox_coco':
    nets = [Detector(cache/'yolox_coco.onnx',3), NPUDetector(root)]
elif name == 'yolox_tiny':
    nets = [Detector(root/'models/yolox_tiny/end2end.onnx',3),
            Detector(cache/'yolox_tiny-u8.onnx',3), NPUDetector(root)]
elif name == 'hrnet':
    hr = session(sys.argv[4], 3)
    npu = NPUPose(root, 'pose_hrnet_w8a16.bin')
    def reference(image, box):
        size = npu.size
        patch, center, scale = crop(image, box, size)
        inp = np.ascontiguousarray(patch[:,:,::-1].transpose(2,0,1)[None], dtype=np.float32)/255
        heatmaps = hr.run(None, {hr.get_inputs()[0].name:inp})[0][0]
        p, s = dark_decode(heatmaps, size)
        return p/np.array(size)*scale+center-scale/2,s,None
    nets = [reference, npu]
else:
    nets = [Pose(p, refine=False, threads=3) for p in
            [root/'models'/name/'end2end.onnx', cache/(name+'-u8.onnx')]]
for idx, (key, image, people) in enumerate(samples):
    for person, (box, gt) in enumerate(people):
        order = list(range(len(nets)))
        if (idx+person)%2:
            order.reverse()
        row = dict(image=key, person=person, ms={}, metrics={})
        for i in order:
            args = (image,) if detector_test else (image, box)
            if idx==person==0:
                nets[i](*args)
            start=time.perf_counter()
            result=nets[i](*args)
            row['ms'][i]=(time.perf_counter()-start)*1000
            if detector_test:
                row['metrics'][i]=result
                row['truth']=[b.tolist() for b,g in people]
            else:
                points=result[0][:17]
                mask=gt[:,2]>0
                errors=np.linalg.norm(points[mask]-gt[mask,:2],axis=1)
                threshold=.1*max(box[2:]-box[:2])
                row['metrics'][i]=dict(px_sum=float(errors.sum()), n=len(errors), correct=int(sum(errors<=threshold)))
        rows.append(row)
        if detector_test:
            break
Path(__file__).with_name(name+'.json').write_text(json.dumps(rows,indent=2))
