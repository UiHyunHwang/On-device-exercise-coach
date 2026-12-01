"""Run real device inference and rendering, without personal exercise records."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.sched_setaffinity(0, {4, 5, 6, 7})
from exercise_agent.npu import NPUSession
from exercise_agent.instanthmr_runtime import BoardModel
from exercise_agent.gpu_renderer import _GLES
from exercise_agent.vision import Pose
from exercise_agent.wholebody import WholeBodyPose

result = {'affinity': sorted(os.sched_getaffinity(0))}
with urllib.request.urlopen('http://127.0.0.1:8080/status.json', timeout=5) as response:
    camera = json.load(response)
assert len(camera['cameras']) == 2 and all(c['live'] for c in camera['cameras']), camera
result['camera'] = camera
detector = NPUSession(ROOT, 'detector_w8a8.bin')
outputs = detector.run(np.zeros(detector.input_shape, np.float32))
assert all(np.isfinite(x).all() for x in outputs)
result['detector_outputs'] = [list(x.shape) for x in outputs]
detector.close()
for name in ['rtmpose_l', 'rtmpose_m', 'rtmpose_x']:
    pose = Pose(ROOT/f'models/{name}/end2end.onnx', refine=False, threads=2)
    pose(np.zeros((720, 1280, 3), np.uint8), [400, 50, 800, 700])
    del pose
wholebody = WholeBodyPose(ROOT, threads=2)
wholebody.observation(np.zeros((720, 1280, 3), np.uint8), [400, 50, 800, 700])
del wholebody
model = BoardModel(ROOT, 955., threads=4)
features = model.prepare(np.zeros((720, 1280, 3), np.uint8), np.array([400, 50, 800, 700]), 955.)
pose = model.finish(features)
assert all(np.isfinite(x).all() for x in pose.values())
result['instanthmr_outputs'] = {k: list(v.shape) for k, v in pose.items()}
model.close()
from exercise_agent.mesh_acceleration import CachedMesh
mesh = CachedMesh(ROOT, gpu=True)
result['mesh_gpu'] = mesh.gpu.name
joints, vertices = mesh.evaluate(pose['mhr_params'], pose['shape_params'])
assert np.isfinite(vertices).all() and np.isfinite(joints).all()
result['mesh_shape'] = list(vertices.shape)
mesh.close()
gpu = _GLES()
result['gpu'] = gpu.name
vertices = np.array([[-.1, 0., 0.], [.1, 0., 0.], [0., 1.8, 0.]], np.float32)
rendered = gpu.render(vertices, np.array([[0, 1, 2]], np.int32), 0, 10, 1, True)
assert len(rendered) > 100
gpu.close()
script = 'from pathlib import Path; import torch; from exercise_agent.instanthmr_contact import load_body; torch.set_num_threads(2); b=load_body(Path.cwd(),contact_only=True); print("contact_body_loaded")'
result['contact'] = subprocess.check_output([str(ROOT/'.avatar-venv/bin/python'), '-c', script], text=True).strip()
print(json.dumps(result, indent=2))
