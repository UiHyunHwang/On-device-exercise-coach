"""Measure CPU head process high-water RSS in separate processes."""
import json
import resource
import sys
from pathlib import Path

import numpy as np
from exercise_agent.vision import session
path=Path(sys.argv[1])
net=session(path,3)
inputs={i.name:np.ones(i.shape,dtype=np.float16 if i.type=='tensor(float16)' else np.float32)
        for i in net.get_inputs()}
inputs['cam'][:]=[770,320,180]
inputs['crop_box'][:]=[80,20,220,220]
for _ in range(3):
    net.run(None,inputs)
Path(__file__).with_name(path.stem+'-memory.json').write_text(json.dumps(
    dict(file=path.name,bytes=path.stat().st_size,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
