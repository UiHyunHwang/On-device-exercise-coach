"""Run from repository root with payload on PYTHONPATH, QNN libs on LD_LIBRARY_PATH."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from exercise_agent.instanthmr_runtime import BoardModel, DETECTOR_TO_GT_BOX, session
from exercise_agent.npu import NPUDetector
from exercise_agent.vision import Detector

root = Path(sys.argv[1]).resolve()  # directory with models/ and runtime/
original = Path(sys.argv[2])
cv2.setNumThreads(1)
models = root / 'models'
folder = models / 'instanthmr'
cpu = Detector(models / 'yolox_tiny/end2end.onnx', threads=3)
htp = NPUDetector(root)
board = BoardModel(root, None, threads=3)
heads = [session(folder / 'medium-fit-head.onnx', 3), board.network.head]
full = session(original, 3)
names = ['mhr_params', 'shape_params', 'cam_trans', 'joints_2d']
rows = []


def timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, (time.perf_counter() - start) * 1000


def extract(outputs):
    pose, shape, cam, xy = outputs
    joints, mesh = board.body.run(['joints_3d', 'vertices'], dict(mhr_params=pose, shape_params=shape))
    return xy, joints, mesh, cam


def drift(a, b):
    return {k: float(np.linalg.norm(x-y, axis=-1).mean())
            for k, x, y in zip(['joint_px', 'joint_local', 'vertex_local', 'translation'], a, b)}


for clip in ['squat cam', 'pushup cam']:
    video = cv2.VideoCapture(f'submission/demo video/raw source/{clip}.mp4')
    n = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    assert n > 0
    for index in np.linspace(0, n-2, 16, dtype=int):
        video.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, image = video.read()
        assert ok
        image = cv2.resize(image, (640, 360))
        if not rows:
            cpu(image)
            htp(image)
        order = [0, 1] if len(rows) % 2 == 0 else [1, 0]
        boxes, times = {}, {}
        for i in order:
            boxes[i], times[i] = timed([cpu, htp][i], image)
        row = dict(clip=clip, frame=int(index), detector_boxes=boxes, detector_ms=times)
        rows.append(row)
        if not boxes[0]:
            continue
        box = np.array(max(boxes[0], key=lambda b:b[4])[:4], np.float32)
        rgb = image[:, :, ::-1]
        f = board.focal_px(360, 640)
        center, half = (box[:2]+box[2:])/2, (box[2:]-box[:2])*DETECTOR_TO_GT_BOX/2
        crop, cliff, square = board._crop(rgb, np.r_[center-half, center+half], board.scales[0], f)
        feeds = dict(image=crop[None], cliff_cond=cliff[None], crop_box=np.asarray([square], np.float32),
                     cam=np.array([[f, 320, 180]], np.float32))
        if not any('head_ms' in r for r in rows):
            features = board.network.features(feeds)
            for i, head in enumerate(heads):
                head.run(names, features if i else dict(features, features=features["features"].astype(np.float16)))
            full.run(names, feeds)
        features, backbone_ms = timed(board.network.features, feeds)
        outputs, head_ms = {}, {}
        original_features = dict(features, features=features["features"].astype(np.float16))
        for i in order:
            outputs[i], head_ms[i] = timed(heads[i].run, names, features if i else original_features)
        baseline, full_ms = timed(full.run, names, feeds)
        before, after, reference = map(extract, [outputs[0], outputs[1], baseline])
        row.update(head_ms=head_ms, backbone_ms=backbone_ms, full_ms=full_ms,
                   head_drift=drift(before, after), full_drift=drift(reference, after),
                   backbone_path_drift=drift(reference, before))
    video.release()
Path(__file__).with_name('vision.json').write_text(json.dumps(rows, indent=2))
board.close()
htp.close()
