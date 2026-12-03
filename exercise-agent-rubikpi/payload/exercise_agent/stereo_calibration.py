"""Guided stationary chessboard capture and offline stereo calibration."""
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

GRID = (8, 6)
SQUARE_M = 0.075
SIZE = (1280, 720)
GUIDES = [
    'Hold the board upright and still in the center of both views.',
    'Move the board to the left. Keep every square visible in both views.',
    'Move the board to the right.',
    'Move the board toward the top of the frame.',
    'Move the board toward the bottom of the frame.',
    'Keep the board centered and bring it a little closer. Keep the edges in view.',
    'Move the board a little farther away. Keep each square in focus.',
    'Turn the left edge of the board 20–30° toward the cameras.',
    'Turn the right edge of the board 20–30° toward the cameras.',
    'Tilt the top of the board 20–30° toward the cameras.',
    'Tilt the bottom of the board 20–30° toward the cameras.',
    'Center the board and rotate it about 15° clockwise.',
    'Center the board and rotate it about 15° counterclockwise.',
    'Move the board to the upper left and turn its left edge slightly toward the cameras.',
    'Move the board to the upper right and turn its right edge slightly toward the cameras.',
    'Move the board to the lower left and tilt its top slightly toward the cameras.',
    'Move the board to the lower right and tilt its top slightly toward the cameras.',
    'Bring the board closer and turn its left edge slightly toward the cameras.',
    'Bring the board closer and turn its right edge slightly toward the cameras.',
    'Bring the board closer and tilt its top slightly toward the cameras.',
    'Move the board farther away and turn its left edge slightly toward the cameras.',
    'Move the board farther away and turn its right edge slightly toward the cameras.',
    'Move the board farther away and tilt its top slightly toward the cameras.',
    'Hold the board in the center at a new distance and angle.',
    'Validation capture: hold the board at a slight angle in the center.',
    'Validation capture: hold the board on the left at a new angle.',
    'Validation capture: hold the board on the right at a new angle.',
    'Validation capture: hold the board near the top at a new angle.',
    'Validation capture: bring the board closer and hold it at a new angle.',
    'Final validation capture: move the board farther away and hold it at a new angle.',
]


def ordered(corners):
    points = np.asarray(corners, np.float32).reshape(-1, 2)
    return points[::-1].copy() if points[0].sum() > points[-1].sum() else points


def distance(a, b):
    return float(np.sqrt(np.mean(np.sum((np.asarray(a)-np.asarray(b))**2, axis=-1))))


class CaptureGate:
    def __init__(self):
        self.reset()

    def reset(self):
        self.anchor = None
        self.since = None
        self.samples = 0

    def check(self, pair, now, saved):
        if saved and min(max(distance(pair[i], old[i]) for i in (0, 1)) for old in saved) < 18:
            self.reset()
            return False, 0, 'This pose has already been captured. Change the board’s position or tilt.'
        if self.anchor is None or max(distance(pair[i], self.anchor[i]) for i in (0, 1)) > 1.5:
            self.anchor = [p.copy() for p in pair]
            self.since = now
            self.samples = 1
            return False, 0, 'Stop moving and hold for about 2 seconds.'
        self.samples += 1
        elapsed = now-self.since
        return elapsed >= 2 and self.samples >= 4, min(1, elapsed/2), 'Hold that position.'


def object_points():
    obj = np.zeros((GRID[0]*GRID[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:GRID[0], 0:GRID[1]].T.reshape(-1, 2)*SQUARE_M
    return obj


def solve(pairs):
    if len(pairs) != len(GUIDES):
        raise ValueError('30 image pairs are required.')
    obj = object_points()
    train = pairs[:24]
    objects = [obj.copy() for _ in train]
    points = [[np.asarray(p[i], np.float32).reshape(-1, 1, 2) for p in train] for i in (0, 1)]
    models = [cv2.calibrateCamera(objects, p, SIZE, None, None) for p in points]
    rms0, k0, d0, rv0, _ = models[0]
    rms1, k1, d1, _, _ = models[1]
    rms, k0, d0, k1, d1, rotation, translation, essential, fundamental = cv2.stereoCalibrate(
        objects, points[0], points[1], k0, d0, k1, d1, SIZE,
        flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_COUNT, 100, 1e-7))
    r0, r1, p0, p1, q, _, _ = cv2.stereoRectify(k0, d0, k1, d1, SIZE, rotation, translation, alpha=0)
    vertical = []
    right_errors = []
    for pair in pairs[24:]:
        left, right = [np.asarray(p, np.float32).reshape(-1, 1, 2) for p in pair]
        u0 = cv2.undistortPoints(left, k0, d0, R=r0, P=p0)
        u1 = cv2.undistortPoints(right, k1, d1, R=r1, P=p1)
        vertical.extend(np.abs(u0[:, 0, 1]-u1[:, 0, 1]).tolist())
        ok, rv, tv = cv2.solvePnP(obj, left, k0, d0)
        if not ok:
            raise ValueError('Held-out board pose could not be solved.')
        rr = cv2.Rodrigues(rotation@cv2.Rodrigues(rv)[0])[0]
        projected = cv2.projectPoints(obj, rr, rotation@tv+translation, k1, d1)[0]
        right_errors.extend(np.linalg.norm(projected[:, 0]-right[:, 0], axis=1).tolist())
    normals = np.asarray([cv2.Rodrigues(rv)[0][:, 2] for rv in rv0])
    angular_span = float(np.degrees(np.arccos(np.clip(normals@normals.T, -1, 1))).max())
    areas = [abs(cv2.contourArea(np.asarray(p[0], np.float32)[[0, 7, 47, 40]])) for p in train]
    scale_ratio = float(np.sqrt(max(areas)/max(min(areas), 1)))
    baseline = float(np.linalg.norm(translation))
    metrics = dict(intrinsic_rms_px=[float(rms0), float(rms1)], stereo_rms_px=float(rms),
                   heldout_vertical_median_px=float(np.median(vertical)),
                   heldout_vertical_p95_px=float(np.percentile(vertical, 95)),
                   heldout_right_p95_px=float(np.percentile(right_errors, 95)),
                   board_normal_span_deg=angular_span, board_scale_ratio=scale_ratio,
                   estimated_baseline_m=baseline)
    checks = dict(intrinsics=max(rms0, rms1)<1, stereo=rms<1.5,
                  heldout_vertical=metrics['heldout_vertical_p95_px']<2,
                  heldout_projection=metrics['heldout_right_p95_px']<3,
                  tilt_diversity=angular_span>15, distance_diversity=scale_ratio>1.3,
                  baseline_plausible=0.005<baseline<2,
                  finite=all(np.isfinite(np.asarray(v)).all() for v in metrics.values()))
    result = dict(grid_inner_corners=list(GRID), square_size_m=SQUARE_M, image_size=list(SIZE),
                  training_pairs=24, heldout_pairs=6, metrics=metrics, checks=checks,
                  quality_passed=bool(all(checks.values())), hardware_sync_verified=False,
                  physical_distance_verified=False, applied_to_replay=False)
    for name, matrix in dict(K0=k0, D0=d0, K1=k1, D1=d1, R=rotation, T=translation,
                             E=essential, F=fundamental, R0=r0, R1=r1, P0=p0, P1=p1, Q=q).items():
        result[name] = matrix.tolist()
    return result


class StereoCalibration:
    def __init__(self, root):
        self.root = Path(root)/'data/stereo_calibration'
        self.lock = threading.RLock()
        self.worker = None
        self.folder = None
        self.pairs = []
        self.gate = CaptureGate()
        self.state = dict(phase='idle', count=0, total=len(GUIDES), instruction=GUIDES[0],
                          message='Secure both cameras, then select Start auto capture.',
                          detected=[False, False], hold=0, result=None)
        completed=sorted(self.root.glob('*/calibration.json')) if self.root.exists() else []
        if completed:
            try:
                result=json.loads(completed[-1].read_text())
                self.folder=completed[-1].parent
                self.state.update(phase='complete' if result.get('quality_passed') else 'review',count=30,
                                  result=result,instruction='Saved calibration results.',
                                  message='Calibration is complete. Run a new capture if you have moved either camera.')
            except (OSError,ValueError):pass

    def status(self):
        with self.lock:
            return dict(self.state)

    def command(self, action):
        with self.lock:
            if action == 'pause':
                if self.state['phase'] == 'capturing':
                    self.state.update(phase='paused', message='Capture paused. You can move the board without saving images.', hold=0)
                    self.gate.reset()
            elif action == 'start':
                if self.state['phase'] in ('solving', 'complete', 'review', 'error'):
                    raise ValueError('Select Prepare a new capture to start a new calibration.')
                if self.folder is None:
                    self.folder = self.root/(time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
                    self.folder.mkdir(parents=True)
                self.state.update(phase='capturing', message='Looking for the board in both views…')
                if self.worker is None or not self.worker.is_alive():
                    self.worker = threading.Thread(target=self.run, daemon=True)
                    self.worker.start()
            elif action == 'new':
                if self.state['phase'] in ('capturing', 'solving') or (self.worker and self.worker.is_alive()):
                    raise ValueError('Pause capture first and wait a moment.')
                self.folder = None
                self.pairs = []
                self.gate.reset()
                self.state.update(phase='idle', count=0, instruction=GUIDES[0], hold=0,
                                  result=None, detected=[False, False], message='Ready for a new capture. Select Start auto capture.')
            else:
                raise ValueError('Unsupported action.')
            return self.status()

    @staticmethod
    def fetch(camera):
        with requests.get(f'http://127.0.0.1:8080/camera/{camera}/photo.jpg', timeout=(2, 3)) as r:
            r.raise_for_status()
            age = float(r.headers.get('X-Camera-Age-Ms', 'inf'))
            pts = int(r.headers.get('X-Camera-PTS-Ns', '-1'))
            if age > 250 or pts < 0 or r.headers.get('X-Camera-Id') != str(camera):
                raise ValueError('Waiting for a fresh camera frame…')
            data = r.content
        gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape[::-1] != SIZE:
            raise ValueError('Check the capture resolution.')
        return data, gray, pts

    def run(self):
        last_pts = None
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                while self.status()['phase'] == 'capturing':
                    started = time.monotonic()
                    try:
                        frames = list(pool.map(self.fetch, (0, 1)))
                        pts = [f[2] for f in frames]
                        if abs(pts[0]-pts[1]) > 100_000_000 or (last_pts and any(a<=b for a,b in zip(pts,last_pts))):
                            raise ValueError('Waiting for a fresh pair of camera frames…')
                        last_pts = pts
                        corners = []
                        for _, gray, _ in frames:
                            ok, points = cv2.findChessboardCornersSB(gray, GRID, cv2.CALIB_CB_NORMALIZE_IMAGE)
                            corners.append(ordered(points) if ok else None)
                        with self.lock:
                            if self.state['phase'] != 'capturing':
                                return
                            detected = [p is not None for p in corners]
                            self.state['detected'] = detected
                            if not all(detected):
                                self.gate.reset()
                                self.state.update(hold=0, message='Keep all the black and white squares visible in both views.')
                            elif any(np.min(p)<12 or np.max(p[:, 0])>SIZE[0]-12 or np.max(p[:, 1])>SIZE[1]-12 for p in corners):
                                self.gate.reset()
                                self.state.update(hold=0, message='Move the board slightly away from the edge of the frame.')
                            else:
                                ready, hold, message = self.gate.check(corners, time.monotonic(), self.pairs)
                                self.state.update(hold=hold, message=message)
                                if ready:
                                    self.save(corners, frames)
                                    if len(self.pairs) == len(GUIDES):
                                        self.state.update(phase='solving', message='Capture complete. You can put the board down while calibration runs.', hold=1)
                                        break
                    except (requests.RequestException, ValueError) as exc:
                        with self.lock:
                            if self.state['phase'] != 'capturing':
                                return
                            self.gate.reset()
                            self.state.update(hold=0, detected=[False, False], message=str(exc) if isinstance(exc, ValueError) else 'Waiting for the cameras to connect…')
                    time.sleep(max(0.05, 0.45-(time.monotonic()-started)))
            if self.status()['phase'] == 'solving':
                result = solve(self.pairs)
                (self.folder/'calibration.json').write_text(json.dumps(result, indent=2, allow_nan=False))
                with self.lock:
                    good = result['quality_passed']
                    self.state.update(phase='complete' if good else 'review', result=result,
                                      message='Calibration passed the image error checks. Physical distances and camera synchronization still need verification.' if good else 'Image error or pose diversity checks failed. Review the results and capture a new set.')
        except Exception as exc:
            with self.lock:
                self.state.update(phase='error', message=f'Processing stopped. The captured files have been kept. {exc}', hold=0)

    def save(self, corners, frames):
        index = len(self.pairs)
        for camera, (data, _, _) in enumerate(frames):
            (self.folder/f'{index:02d}-camera{camera}.jpg').write_bytes(data)
        record = dict(index=index, role='training' if index<24 else 'heldout',
                      instruction=GUIDES[index], corners=[p.tolist() for p in corners],
                      pts_ns=[f[2] for f in frames], square_size_m=SQUARE_M, inner_grid=list(GRID))
        (self.folder/f'{index:02d}-corners.json').write_text(json.dumps(record, ensure_ascii=False))
        self.pairs.append([p.copy() for p in corners])
        self.gate.reset()
        count = len(self.pairs)
        self.state.update(count=count, hold=0, instruction=GUIDES[min(count, len(GUIDES)-1)],
                          message=f'{count} pairs saved. Move the board as directed for the next capture.')
