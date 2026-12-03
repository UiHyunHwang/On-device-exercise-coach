"""Measure pose-call latency for the two shipped modes on the same static crop."""
import argparse
import json
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=Path, default=Path.cwd())
root = parser.parse_args().root.resolve()
sys.path.insert(0, str(root))
from exercise_agent import accelerators

image = cv2.imread(str(root / 'web/assets/squat-athlete.webp'))
if image is None:
    raise SystemExit('Run inside the app runtime with its web assets mounted')
image = cv2.resize(image, (720, 480))
box = [100, 10, 620, 475]
config = accelerators.configuration(root)
results = {}
for quality in ('balanced', 'realtime'):
    name = accelerators.quality_models(config)[quality]
    model = accelerators.pose(root, name, config)
    try:
        model(image, box)
        times = []
        for _ in range(10):
            points, scores, ms = model(image, box)
            assert points.shape == (17, 2) and scores.shape == (17,)
            assert np.isfinite(points).all() and np.isfinite(scores).all()
            times.append(round(ms, 2))
        results[quality] = dict(model=name, times_ms=times, median_ms=round(statistics.median(times), 2))
    finally:
        model.close()
print(json.dumps(results,indent=2))
