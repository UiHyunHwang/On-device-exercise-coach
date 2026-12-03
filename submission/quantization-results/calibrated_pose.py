"""Calibrate per-channel Conv INT8 on COCO8 train crops. Score only the val split."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from exercise_agent.vision import Pose

cache=Path(sys.argv[1])
name=sys.argv[2]
src=Path('exercise-agent-rubikpi/models')/name/'end2end.onnx'
dst=cache/(name+('-u8s8' if name=='rtmw_wholebody' else '')+'-op13-qdq.onnx')
base=Pose(src,refine=False,threads=3)
cv2.setNumThreads(1)


def people(split):
    for photo in sorted((cache/'coco8-pose/images'/split).glob('*.jpg')):
        img=cv2.imread(str(photo))
        h,w=img.shape[:2]
        labels=cache/'coco8-pose/labels'/split/(photo.stem+'.txt')
        for row in np.loadtxt(labels,ndmin=2):
            center=row[1:3]*[w,h]
            half=row[3:5]*[w,h]/2
            yield photo.stem,img,np.r_[center-half,center+half],row[5:].reshape(-1,3)*[w,h,1]


class Reader(CalibrationDataReader):
    def __init__(self):
        self.samples=iter(people('train'))

    def get_next(self):
        entry=next(self.samples,None)
        if entry is not None:
            _,img,box,_=entry
            return {base.name:base.tensor(img,box)[0]}


if not dst.is_file():
    import onnx
    graph = onnx.load(src)
    converted = cache/(name+'-op13.onnx')
    onnx.save(onnx.version_converter.convert_version(graph,13),converted)
    del graph
    quantize_static(str(converted),str(dst),Reader(),quant_format=QuantFormat.QDQ,per_channel=True,
                    op_types_to_quantize=['Conv'],activation_type=QuantType.QUInt8 if name=="rtmw_wholebody" else QuantType.QInt8,weight_type=QuantType.QInt8)
quant=Pose(dst,refine=False,threads=3)
rows=[]
for key,img,box,gt in people('val'):
    row=dict(image=key,metrics={},ms={})
    for i in ([0,1] if len(rows)%2==0 else [1,0]):
        net=[base,quant][i]
        if not rows:
            net(img,box)
        points,_,elapsed=net(img,box)
        mask=gt[:,2]>0
        err=np.linalg.norm(points[:17][mask]-gt[mask,:2],axis=1)
        row['ms'][i]=elapsed
        row['metrics'][i]=dict(n=len(err),correct=int(sum(err<=.1*max(box[2:]-box[:2]))))
    rows.append(row)
Path(__file__).with_name(name+'-qdq.json').write_text(json.dumps(dict(bytes=[src.stat().st_size,dst.stat().st_size],rows=rows),indent=2))
