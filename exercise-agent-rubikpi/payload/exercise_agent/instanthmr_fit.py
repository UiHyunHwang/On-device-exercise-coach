"""Run contact and stereo fitting in one board worker."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np


def save_result(path, **values):
    temporary = path.with_suffix('.tmp.npz')
    np.savez(temporary, **values)
    temporary.replace(path)


def save_timing(path, timing):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(timing))
    temporary.replace(path)


def run(root, data, observations, calibration, contact_output, stereo_output):
    from .instanthmr_contact import run as contact_fit
    from .instanthmr_stereo import refine
    started = time.monotonic()
    contact = contact_fit(root, data)
    save_result(contact_output, **contact)
    timing = dict(contact_seconds=time.monotonic()-started)
    timing_path = contact_output.parent/'fit-timing.json'
    save_timing(timing_path, timing)
    baseline = dict(mhr_params=contact['params'], cam_trans=contact['trans'], shape_params=data['shape'],
        body_scale=data['scale'], times=data['times'], segments=data['segments'], contact_weights=contact['weights'],
        fast_fit=np.array(json.loads(str(data.get('context_json','{}'))).get('fast_fit',False)))
    save_result(contact_output.parent/'stereo-body-input.npz', **baseline)
    started = time.monotonic()
    try:
        with np.load(observations) as loaded:
            candidate, details = refine(root, baseline, dict(loaded), json.loads(calibration.read_text()))
        for key in ('mhr_params', 'cam_trans'):
            if candidate[key].shape != baseline[key].shape or not np.isfinite(candidate[key]).all():
                raise ValueError('Invalid stereo correction')
    except Exception as error:
        traceback.print_exc()
        candidate = {key: baseline[key] for key in ('mhr_params', 'cam_trans')}
        details = dict(used=False, reason='worker_failed', error=str(error))
    save_result(stereo_output, **candidate, metadata_json=np.array(json.dumps(details)))
    timing['stereo_seconds'] = time.monotonic()-started
    save_timing(timing_path, timing)


def main():
    import torch
    parser = argparse.ArgumentParser()
    for name in ('root', 'input', 'output', 'observations', 'calibration', 'stereo-output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if hasattr(os, 'sched_getaffinity') and {4, 5, 6, 7} <= os.sched_getaffinity(0):
        os.sched_setaffinity(0, {4, 5, 6, 7})
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with np.load(args.input) as data:
        run(args.root, dict(data), args.observations, args.calibration, args.output, args.stereo_output)


if __name__ == '__main__':
    main()
