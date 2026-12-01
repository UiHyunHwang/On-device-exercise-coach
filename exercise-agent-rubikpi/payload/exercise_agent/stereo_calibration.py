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
    '판을 두 화면 중앙에 세우고 가만히 유지해 주세요.',
    '판을 화면 왼쪽으로 옮겨 주세요. 양쪽에서 모든 칸이 보여야 해요.',
    '판을 화면 오른쪽으로 옮겨 주세요.',
    '판을 화면 위쪽으로 올려 주세요.',
    '판을 화면 아래쪽으로 내려 주세요.',
    '판을 중앙에서 조금 가까이 가져와 주세요. 테두리를 자르지 마세요.',
    '판을 조금 멀리 옮겨 주세요. 각 칸이 선명해야 해요.',
    '판의 왼쪽 끝을 카메라 쪽으로 20~30도 돌려 주세요.',
    '판의 오른쪽 끝을 카메라 쪽으로 20~30도 돌려 주세요.',
    '판의 위쪽을 카메라 쪽으로 20~30도 기울여 주세요.',
    '판의 아래쪽을 카메라 쪽으로 20~30도 기울여 주세요.',
    '판을 중앙에서 시계 방향으로 약 15도 기울여 주세요.',
    '판을 중앙에서 반시계 방향으로 약 15도 기울여 주세요.',
    '판을 왼쪽 위로 옮기고 왼쪽 끝을 조금 앞으로 돌려 주세요.',
    '판을 오른쪽 위로 옮기고 오른쪽 끝을 조금 앞으로 돌려 주세요.',
    '판을 왼쪽 아래로 옮기고 위쪽을 조금 앞으로 기울여 주세요.',
    '판을 오른쪽 아래로 옮기고 위쪽을 조금 앞으로 기울여 주세요.',
    '판을 가까이 옮기고 왼쪽 끝을 조금 앞으로 돌려 주세요.',
    '판을 가까이 옮기고 오른쪽 끝을 조금 앞으로 돌려 주세요.',
    '판을 가까이 옮기고 위쪽을 조금 앞으로 기울여 주세요.',
    '판을 멀리 옮기고 왼쪽 끝을 조금 앞으로 돌려 주세요.',
    '판을 멀리 옮기고 오른쪽 끝을 조금 앞으로 돌려 주세요.',
    '판을 멀리 옮기고 위쪽을 조금 앞으로 기울여 주세요.',
    '판을 중앙에서 이전과 다른 거리와 각도로 유지해 주세요.',
    '검증 촬영이에요. 판을 중앙에서 조금 비스듬히 유지해 주세요.',
    '검증 촬영이에요. 판을 왼쪽에서 새로운 각도로 유지해 주세요.',
    '검증 촬영이에요. 판을 오른쪽에서 새로운 각도로 유지해 주세요.',
    '검증 촬영이에요. 판을 위쪽에서 새로운 각도로 유지해 주세요.',
    '검증 촬영이에요. 판을 가까이에서 새로운 각도로 유지해 주세요.',
    '마지막 검증이에요. 판을 멀리에서 새로운 각도로 유지해 주세요.',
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
            return False, 0, '이미 촬영한 자세예요. 위치나 기울기를 더 바꿔 주세요.'
        if self.anchor is None or max(distance(pair[i], self.anchor[i]) for i in (0, 1)) > 1.5:
            self.anchor = [p.copy() for p in pair]
            self.since = now
            self.samples = 1
            return False, 0, '움직임을 멈추고 약 2초 유지해 주세요.'
        self.samples += 1
        elapsed = now-self.since
        return elapsed >= 2 and self.samples >= 4, min(1, elapsed/2), '좋아요. 그대로 유지해 주세요.'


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
                          message='카메라를 고정하고 자동 촬영 시작을 눌러 주세요.',
                          detected=[False, False], hold=0, result=None)
        completed=sorted(self.root.glob('*/calibration.json')) if self.root.exists() else []
        if completed:
            try:
                result=json.loads(completed[-1].read_text())
                self.folder=completed[-1].parent
                self.state.update(phase='complete' if result.get('quality_passed') else 'review',count=30,
                                  result=result,instruction='저장된 보정 결과예요.',
                                  message='보정 촬영과 계산이 완료되어 있어요. 카메라를 옮겼다면 새 촬영이 필요해요.')
            except (OSError,ValueError):pass

    def status(self):
        with self.lock:
            return dict(self.state)

    def command(self, action):
        with self.lock:
            if action == 'pause':
                if self.state['phase'] == 'capturing':
                    self.state.update(phase='paused', message='일시정지했어요. 판을 옮겨도 저장되지 않아요.', hold=0)
                    self.gate.reset()
            elif action == 'start':
                if self.state['phase'] in ('solving', 'complete', 'review', 'error'):
                    raise ValueError('새 촬영 버튼으로 새로운 보정을 시작해 주세요.')
                if self.folder is None:
                    self.folder = self.root/(time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
                    self.folder.mkdir(parents=True)
                self.state.update(phase='capturing', message='두 카메라에서 판을 찾고 있어요.')
                if self.worker is None or not self.worker.is_alive():
                    self.worker = threading.Thread(target=self.run, daemon=True)
                    self.worker.start()
            elif action == 'new':
                if self.state['phase'] in ('capturing', 'solving') or (self.worker and self.worker.is_alive()):
                    raise ValueError('먼저 일시정지하고 잠시 기다려 주세요.')
                self.folder = None
                self.pairs = []
                self.gate.reset()
                self.state.update(phase='idle', count=0, instruction=GUIDES[0], hold=0,
                                  result=None, detected=[False, False], message='새 촬영을 준비했어요. 시작을 눌러 주세요.')
            else:
                raise ValueError('지원하지 않는 동작입니다.')
            return self.status()

    @staticmethod
    def fetch(camera):
        with requests.get(f'http://127.0.0.1:8080/camera/{camera}/photo.jpg', timeout=(2, 3)) as r:
            r.raise_for_status()
            age = float(r.headers.get('X-Camera-Age-Ms', 'inf'))
            pts = int(r.headers.get('X-Camera-PTS-Ns', '-1'))
            if age > 250 or pts < 0 or r.headers.get('X-Camera-Id') != str(camera):
                raise ValueError('카메라의 최신 프레임을 기다리고 있어요.')
            data = r.content
        gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape[::-1] != SIZE:
            raise ValueError('촬영 해상도를 확인해 주세요.')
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
                            raise ValueError('두 카메라의 최신 영상 쌍을 기다리고 있어요.')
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
                                self.state.update(hold=0, message='양쪽 화면에서 검은색·흰색 칸 전체가 보이도록 해 주세요.')
                            elif any(np.min(p)<12 or np.max(p[:, 0])>SIZE[0]-12 or np.max(p[:, 1])>SIZE[1]-12 for p in corners):
                                self.gate.reset()
                                self.state.update(hold=0, message='판을 화면 가장자리에서 조금 안쪽으로 옮겨 주세요.')
                            else:
                                ready, hold, message = self.gate.check(corners, time.monotonic(), self.pairs)
                                self.state.update(hold=hold, message=message)
                                if ready:
                                    self.save(corners, frames)
                                    if len(self.pairs) == len(GUIDES):
                                        self.state.update(phase='solving', message='촬영 완료. 판을 내려놓아도 돼요. 보정값을 계산하고 있어요.', hold=1)
                                        break
                    except (requests.RequestException, ValueError) as exc:
                        with self.lock:
                            if self.state['phase'] != 'capturing':
                                return
                            self.gate.reset()
                            self.state.update(hold=0, detected=[False, False], message=str(exc) if isinstance(exc, ValueError) else '카메라 연결을 기다리고 있어요.')
                    time.sleep(max(0.05, 0.45-(time.monotonic()-started)))
            if self.status()['phase'] == 'solving':
                result = solve(self.pairs)
                (self.folder/'calibration.json').write_text(json.dumps(result, indent=2, allow_nan=False))
                with self.lock:
                    good = result['quality_passed']
                    self.state.update(phase='complete' if good else 'review', result=result,
                                      message='보정 계산과 영상 오차 검사를 통과했어요. 실제 거리 확인과 시간 동기 검증은 남아 있어요.' if good else '오차 또는 자세 다양성 기준을 통과하지 못했어요. 결과를 확인한 뒤 새 촬영이 필요해요.')
        except Exception as exc:
            with self.lock:
                self.state.update(phase='error', message=f'처리를 멈췄어요. 촬영 파일은 보존돼요. {exc}', hold=0)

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
                          message=f'{count}쌍 저장 완료. 다음 안내에 따라 판을 옮겨 주세요.')
