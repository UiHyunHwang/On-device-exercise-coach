"""Snapshot only deployable code, active models and calibration from the board."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
SOURCE = Path('/home/ubuntu/exercise_agent')


def copy(relative, target):
    source = SOURCE / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target, symlinks=True, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '.git', '*.pyc'))
    else:
        shutil.copy2(source, target)


for name in ['exercise_agent', 'web', 'vendor', '.venv', '.avatar-venv',
             'requirements.txt', 'THIRD_PARTY.md']:
    copy(name, HERE/'payload'/name)
for name in ['Qwen3.5-2B-Q5_K_M.gguf', 'rtmpose_l', 'rtmpose_m',
             'rtmpose_x', 'yolox_tiny', 'rtmw_wholebody', 'humanseg',
             'instanthmr', 'motionbert', 'mhr/assets', 'npu/detector_w8a8.bin', 'npu/pose_hrnet_w8a16.bin', 'manifest.json']:
    copy('models/'+name, HERE/'models'/name)
for name in ['accelerators.json', 'assistant.json', 'avatar_backend.json',
             'stereo_calibration.json', 'libnpu_qnn.so', 'qnn/lib', 'qnn/dsp', 'llama-b12651']:
    copy('runtime/'+name, HERE/'seed-runtime'/name)
copy('runtime/floor_calibration.json', HERE/'calibration-archive/floor_calibration.json')
copy('runtime/stereo_calibration.json', HERE/'calibration-archive/stereo_calibration.json')
copy('camera/camera.py', HERE/'camera/camera.py')
for env in ['.venv', '.avatar-venv']:
    script = 'import importlib.metadata as m;print(chr(10).join(sorted(d.metadata["Name"]+"=="+d.version for d in m.distributions())))'
    text = subprocess.check_output([str(SOURCE/env/'bin/python'), '-c', script], text=True)
    (HERE/(env.strip('.')+'-lock.txt')).write_text(text)
(HERE/'source-packages.txt').write_text(subprocess.check_output(['dpkg-query', '-W'], text=True))
metadata = {'architecture': 'aarch64', 'os': Path('/etc/os-release').read_text(),
            'kernel': subprocess.check_output(['uname', '-r'], text=True).strip(),
            'cpu_affinity': [4, 5, 6, 7], 'personal_data_included': False,
            'floor_active_by_default': False,
            'stereo_sha256': hashlib.sha256((HERE/'seed-runtime/stereo_calibration.json').read_bytes()).hexdigest()}
(HERE/'source-environment.json').write_text(json.dumps(metadata, indent=2))
print('Snapshot prepared:', HERE)
