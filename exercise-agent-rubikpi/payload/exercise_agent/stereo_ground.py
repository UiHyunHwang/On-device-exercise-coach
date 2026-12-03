"""Session-scoped floor fitting from calibrated background stereo points."""
import hashlib
import json
import time
from pathlib import Path
from .avatar import replay_folder, replay_set

import cv2
import numpy as np


def fit_plane(points, prior, seed=4, threshold=.025):
    points = np.asarray(points, float)
    points = points[np.isfinite(points).all(1)]
    if len(points) < 100:
        raise ValueError('Insufficient floor points')
    rng = np.random.default_rng(seed)
    sample = points[rng.choice(len(points), min(len(points), 6000), replace=False)]
    up = np.asarray(prior['normal'], float)
    best, count = None, 0
    for _ in range(700):
        p = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(p[1]-p[0], p[2]-p[0])
        length = np.linalg.norm(n)
        if length < .015:
            continue
        n /= length
        if n@up < 0:
            n = -n
        d = -n@p[0]
        if n@up < np.cos(np.deg2rad(18)) or abs(d-prior['offset_m']) > .25:
            continue
        inside = abs(sample@n+d) < threshold
        if inside.sum() > count:
            count, best = int(inside.sum()), (n, d)
    if best is None:
        raise ValueError('No plausible floor plane')
    n, d = best
    for _ in range(4):
        inside = abs(points@n+d) < threshold
        p = points[inside]
        center = np.median(p, axis=0)
        _, _, vectors = np.linalg.svd(p-center, full_matrices=False)
        n = vectors[-1]
        if n@up < 0:
            n = -n
        d = -float(np.median(p@n))
    return n, d, abs(points@n+d) < threshold


def floor_cloud(left, right, cal, prior, person_points=None, width=960):
    original = tuple(cal['image_size'])
    if left.shape[1::-1] != original or right.shape[1::-1] != original:
        raise ValueError('Stereo image size mismatch')
    size = (width, round(original[1]*width/original[0]))
    ratio = width/original[0]
    k = [np.array(cal[f'K{i}'], float) for i in (0, 1)]
    for intrinsic in k:
        intrinsic[:2] *= ratio
    distortion = [np.array(cal[f'D{i}']) for i in (0, 1)]
    r0, r1, p0, p1, q, _, _ = cv2.stereoRectify(k[0], distortion[0], k[1], distortion[1],
        size, np.array(cal['R']), np.array(cal['T']), flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    images, maps = [], []
    for i, source in enumerate((left, right)):
        remap = cv2.initUndistortRectifyMap(k[i], distortion[i], (r0, r1)[i],
            (p0, p1)[i], size, cv2.CV_32FC1)
        maps.append(remap)
        image = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
        images.append(cv2.remap(image, *remap, cv2.INTER_LINEAR))
    gray = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in images]
    maximum = int(np.ceil(abs(p1[0, 3])/.65/16)*16)
    maximum = min(192, max(64, maximum))
    options = dict(numDisparities=maximum, blockSize=5, P1=8*25, P2=32*25,
        uniquenessRatio=10, speckleWindowSize=80, speckleRange=2,
        disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    dl = cv2.StereoSGBM_create(minDisparity=0, **options).compute(*gray).astype(np.float32)/16
    dr = cv2.StereoSGBM_create(minDisparity=-maximum, **options).compute(*gray[::-1]).astype(np.float32)/16
    yy, xx = np.indices(dl.shape)
    xr = xx-dl
    sampled = cv2.remap(dr, xr.astype(np.float32), yy.astype(np.float32), cv2.INTER_LINEAR)
    valid = (dl > 3) & (xr > 2) & (xr < width-3) & (abs(dl+sampled) < .8)
    valid &= (yy > size[1]*.51) & (yy < size[1]-12) & (xx > 16) & (xx < width-16)
    texture = cv2.GaussianBlur(gray[0].astype(float)**2, (5, 5), 0)-cv2.GaussianBlur(gray[0].astype(float), (5, 5), 0)**2
    valid &= texture > 8
    if person_points is not None:
        points = np.asarray(person_points, np.float32)
        points = points[np.isfinite(points).all(1)]*ratio
        if len(points) >= 6:
            rect = cv2.undistortPoints(points[:, None], k[0], distortion[0], R=r0, P=p0)[:, 0]
            low, high = rect.min(0)-25, rect.max(0)+25
            valid &= ~((xx >= low[0]) & (xx <= high[0]) & (yy >= low[1]) & (yy <= high[1]))
    # Q returns rectified coordinates. Restore the original left camera frame.
    xyz = cv2.reprojectImageTo3D(dl, q)@r0
    valid &= np.isfinite(xyz).all(2) & (xyz[:, :, 2] > .8) & (xyz[:, :, 2] < 5)
    valid &= abs(xyz@np.array(prior['normal'])+prior['offset_m']) < .25
    grid = (xx % 3 == 0) & (yy % 3 == 0)
    return xyz[valid & grid], images[0], xyz, valid


def estimate(root, sid, calibration, cid, prior, output, samples=9):
    from .replay_capture import ImageArchive
    from .smplx_observations import paired_samples
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    archive = ImageArchive(root, sid, set_number=replay_set())
    pairs = [(l, r) for l, r in paired_samples(archive.entries, .5)
        if r is not None and abs(l['pts_ns']-r['pts_ns']) <= 10_000_000]
    if len(pairs) < samples:
        raise ValueError('Insufficient synchronized floor views')
    obs_path = replay_folder(root, sid)/'board-observations.npz'
    obs = dict(np.load(obs_path)) if obs_path.exists() else None
    selected = np.linspace(0, len(pairs)-1, samples).round().astype(int)
    clouds, rows, grids = [], [], []
    preview = None
    for i, index in enumerate(selected):
        left, right = pairs[index]
        points = None
        if obs is not None:
            near = abs(obs['t']-left['t']).argmin()
            if abs(obs['t'][near]-left['t']) < .5:
                points = obs['points'][near, 0, :23][obs['scores'][near, 0, :23] > .4]
        cloud, image, xyz, valid = floor_cloud(archive.image(left), archive.image(right), calibration, prior, points)
        row = dict(time=left['t'], points=len(cloud))
        if len(cloud) >= 100:
            n, d, inside = fit_plane(cloud, prior, seed=i)
            row.update(normal=n.tolist(), offset_m=d, inlier_ratio=float(inside.mean()))
        rows.append(row)
        clouds.append(cloud)
        grids.append(np.where(valid[::3, ::3, None], xyz[::3, ::3], np.nan))
        if preview is None:
            preview = image, xyz, valid
        print(json.dumps(dict(floor_sample=i+1, points=len(cloud), elapsed=time.monotonic()-started)), flush=True)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        grid = np.array([g for i, g in enumerate(grids) if i % 3 != 2])
        middle = np.nanmedian(grid, axis=0)
        deviation = np.nanmedian(np.linalg.norm(grid-middle, axis=-1), axis=0)
    stable = np.isfinite(grid[..., 0]).sum(0) >= 3
    stable &= np.isfinite(middle).all(-1) & (deviation < .08)
    fit_cloud = middle[stable]
    n, d, inside = fit_plane(fit_cloud, prior)
    validation = np.concatenate([c for i, c in enumerate(clouds) if i % 3 == 2])
    residual = abs(validation@n+d)
    plausible = residual < .04
    normals = np.array([r['normal'] for r in rows if r.get('inlier_ratio', 0) > .35])
    offsets = np.array([r['offset_m'] for r in rows if r.get('inlier_ratio', 0) > .35])
    spread = float(np.degrees(np.arccos(np.clip(normals@n, -1, 1))).max()) if len(normals) else 180.
    supported = fit_cloud[inside]
    extent = np.quantile(supported, .95, axis=0)-np.quantile(supported, .05, axis=0)
    reference = np.median(supported, axis=0)
    if obs is not None and 'xyz' in obs and 'stereo' in obs:
        feet = obs['xyz'][:, 15:17][obs['stereo'][:, 15:17]]
        feet = feet[np.isfinite(feet).all(1)]
        if len(feet) > 10:
            reference = np.median(feet, axis=0)
    reference -= n*(reference@n+d)
    local_heights = normals@reference+offsets
    metrics = dict(training_points=len(fit_cloud), inliers=int(inside.sum()), inlier_ratio=float(inside.mean()),
        validation_points=len(validation), validation_inlier_ratio=float(plausible.mean()),
        validation_p95_m=float(np.quantile(residual[plausible], .95)) if plausible.any() else 1.,
        normal_spread_deg=spread, height_spread_m=float(np.ptp(offsets)) if len(offsets) else 1.,
        extent_camera_xz_m=extent[[0, 2]].tolist(),
        prior_angle_deg=float(np.degrees(np.arccos(np.clip(n@prior['normal'], -1, 1)))),
        prior_height_change_m=float(d-prior['offset_m']),
        floor_reference_m=reference.tolist(), local_height_spread_m=float(np.ptp(local_heights)),
        prior_validation_p95_m=float(np.quantile(abs(validation@prior['normal']+prior['offset_m']), .95)))
    accepted = bool(len(normals) >= 6 and inside.sum() > 300 and inside.mean() > .4
        and plausible.mean() > .4 and spread < 2 and np.ptp(local_heights) < .03
        and min(extent[[0, 2]]) > .6 and .2 < d < 2.5)
    floor = dict(normal=n.tolist(), offset_m=d, mode='stereo_background_plane', measured=False,
        calibration_id=cid, source_session=sid, height_source='background_stereo', quality_passed=accepted,
        metrics=metrics, samples=rows, processing_seconds=time.monotonic()-started)
    floor['id'] = hashlib.sha256(json.dumps(floor, sort_keys=True).encode()).hexdigest()[:16]
    (output/'floor.json').write_text(json.dumps(floor, indent=2))
    np.savez_compressed(output/'floor-cloud.npz', points=np.concatenate(clouds), normal=n, offset_m=d)
    image, xyz, valid = preview
    mask = valid & (abs(xyz@n+d) < .025)
    overlay = image.copy()
    overlay[mask] = image[mask]*.45+np.array([60, 210, 70])*.55
    cv2.imwrite(str(output/'floor-detection.jpg'), overlay)
    print(json.dumps(floor), flush=True)
    return floor


def saved_floor(root, sid, cid):
    """Only reuse a plane with the same archive and calibration."""
    root = Path(root)
    path = replay_folder(root, sid)/'background-floor.json'
    index = root/'data/replay_images'/sid/'index.jsonl'
    try:
        floor = json.loads(path.read_text())
        n = np.array(floor['normal'])
        if (floor.get('source_set') != replay_set() or not floor.get('quality_passed') or floor.get('mode') != 'stereo_background_plane'
                or floor.get('calibration_id') != cid or floor.get('source_session') != sid
                or n.shape != (3,) or not np.isfinite(n).all() or abs(np.linalg.norm(n)-1) > 1e-5
                or not .2 < float(floor['offset_m']) < 2.5):
            return None
        if floor.get('archive_sha256') != hashlib.sha256(index.read_bytes()).hexdigest():
            return None
        return floor
    except (OSError, ValueError, KeyError, TypeError):
        return None


def resolve_floor(root, sid, calibration, cid, prior, output, reuse=True):
    """Accept a session-matched plane or retain the existing floor on failure."""
    from .avatar import atomic_json
    started = time.monotonic()
    scope = calibration.get('validation_scope') if calibration else None
    if (not calibration or not cid or not calibration.get('quality_passed') or
            (scope and (scope.get('session') != sid or not calibration.get('scene_validation', {}).get('passed')))):
        return None, dict(used=False, reason='calibration_not_validated', seconds=0.)
    cached = saved_floor(root, sid, cid) if reuse else None
    if cached:
        return cached, dict(used=True, reused=True, seconds=time.monotonic()-started)
    if not prior:
        return None, dict(used=False, reason='no_floor_orientation', seconds=time.monotonic()-started)
    try:
        floor = estimate(root, sid, calibration, cid, prior, Path(output)/'ground-fit')
        if not floor['quality_passed']:
            return None, dict(used=False, reason='floor_quality_rejected', metrics=floor['metrics'],
                              seconds=time.monotonic()-started)
        index = Path(root)/'data/replay_images'/sid/'index.jsonl'
        floor['source_set'] = replay_set()
        floor['archive_sha256'] = hashlib.sha256(index.read_bytes()).hexdigest()
        atomic_json(Path(output)/'background-floor.json', floor)
        return floor, dict(used=True, reused=False, seconds=time.monotonic()-started)
    except (OSError, ValueError, KeyError, cv2.error) as error:
        return None, dict(used=False, reason='floor_estimation_failed', error=str(error),
                          seconds=time.monotonic()-started)
