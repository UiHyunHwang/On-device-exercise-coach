"""Preview framing hints only; never crop the input to pose or angle estimation."""
import numpy as np


def target_frame(boxes, shape, points=None, scores=None):
    if len(boxes) != 1:
        return {'status': 'multiple' if len(boxes) > 1 else 'searching', 'box': None}
    # A torso-only detection must not be mistaken for a complete body.
    if points is None or scores is None:
        return {'status': 'partial', 'box': None}
    points, scores = np.asarray(points), np.asarray(scores)
    required = [0, 5, 6, 9, 10, 11, 12, 15, 16]  # Head, shoulders, wrists, hips, ankles.
    if (points.shape != (17, 2) or scores.shape != (17,) or
            not np.isfinite(points).all() or not np.isfinite(scores).all() or
            np.min(scores[required]) < .35):
        return {'status': 'partial', 'box': None}
    h, w = shape[:2]
    box = np.asarray(boxes[0][:4], dtype=float)
    if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
        return {'status': 'partial', 'box': None}
    visible = points[scores >= .35]
    box[:2] = np.minimum(box[:2], visible.min(axis=0))
    box[2:] = np.maximum(box[2:], visible.max(axis=0))
    box /= [w, h, w, h]
    # Revert to full view near sensor edges, where clipping cannot be recovered.
    if np.any(box[:2] < .03) or np.any(box[2:] > .97):
        return {'status': 'partial', 'box': None}
    return {'status': 'tracking', 'box': box.tolist()}
