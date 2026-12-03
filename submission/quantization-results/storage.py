"""Reconstruct FP32 local geometry from saved inference parameters and test FP16 storage."""
import json
from pathlib import Path

import numpy as np
from exercise_agent.vision import session

root = Path('exercise-agent-rubikpi')
body = session(root/'models/instanthmr/mhr-body.onnx', 1)
rows=[]
for path in sorted((root/'state/data/avatars').glob('*/set-*/inference.npz')):
    with np.load(path) as archive:
        pose,shape=archive['mhr_params'],archive['shape_params']
        for i in np.unique(np.linspace(0,len(pose)-1,6,dtype=int)):
            inputs=dict(mhr_params=pose[i].reshape(1,-1).astype('f'),
                        shape_params=shape[min(i,len(shape)-1)].reshape(1,-1).astype('f'))
            mesh=body.run(['vertices'],inputs)[0]
            delta=np.linalg.norm(mesh-mesh.astype(np.float16).astype(np.float32),axis=-1)*1000
            rows.append(dict(session=path.parents[1].name,set=path.parent.name,frame=int(i),
                        bytes=mesh.nbytes,fp16_bytes=mesh.size*2,mean_mm=float(delta.mean()),max_mm=float(delta.max())))
Path(__file__).with_name('storage.json').write_text(json.dumps(rows,indent=2))
