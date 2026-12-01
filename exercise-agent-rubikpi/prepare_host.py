"""Prepare local driver mounts without redistributing another board's drivers."""
import glob
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
assert platform.machine() == 'aarch64', 'Use the destination Rubik Pi, not an x86 PC.'
assert 'VERSION_ID="24.04"' in Path('/etc/os-release').read_text(), 'Ubuntu 24.04 required.'
assert {4, 5, 6, 7} <= set(range(__import__('os').cpu_count())), 'CPU cores 4-7 required.'
output = ROOT/'hardware/lib'
output.mkdir(parents=True, exist_ok=True)
needed = ['/lib/aarch64-linux-gnu/libEGL_adreno.so.1',
          '/lib/aarch64-linux-gnu/libGLESv2_adreno.so.2',
          '/lib/aarch64-linux-gnu/libOpenCL_adreno.so.1',
          '/lib/aarch64-linux-gnu/libgbm.so.1',
          '/lib/aarch64-linux-gnu/libcdsprpc.so.1']
# Adreno loads its compiler and dispatch libraries dynamically.
needed += [p for p in subprocess.check_output(['dpkg', '-L', 'qcom-adreno1'], text=True).splitlines()
           if p.startswith('/usr/lib/aarch64-linux-gnu/') and '.so' in p and Path(p).is_file()]
skip = re.compile(r'^(libc\.|libm\.|libdl\.|libpthread\.|librt\.|libstdc\+\+\.|libgcc_s\.|libz\.|libglib-2\.0\.|libpcre2-8\.|libexpat\.)')
for item in needed:
    path = Path(item)
    assert path.exists(), f'Missing board driver: {path}'
    shutil.copy2(path.resolve(), output/path.name)
    # EGL's JSON names the real library rather than its soname.
    shutil.copy2(path.resolve(), output/path.resolve().name)
    deps = subprocess.check_output(['ldd', str(path)], text=True)
    assert 'not found' not in deps, deps
    for name, target in re.findall(r'\s+(\S+) => (/\S+)', deps):
        if not skip.match(name):
            shutil.copy2(Path(target).resolve(), output/name)
shutil.copy2('/usr/share/glvnd/egl_vendor.d/10_adreno.json', ROOT/'hardware/10_adreno.json')
shutil.copy2('/lib/aarch64-linux-gnu/libcdsprpc.so.1', output/'libcdsprpc.so')
(ROOT/'hardware/OpenCL/vendors').mkdir(parents=True, exist_ok=True)
(ROOT/'hardware/OpenCL/vendors/adreno.icd').write_text('/host-gpu/libOpenCL_adreno.so.1\n')
devices = ['/dev/dri/card0', '/dev/dri/renderD128', '/dev/fastrpc-cdsp']
assert all(Path(d).exists() for d in devices), 'GPU/NPU device missing.'
devices += [p for p in ['/dev/fastrpc-cdsp-secure', '/dev/ion', '/dev/kgsl-3d0'] if Path(p).exists()]
devices += sorted(glob.glob('/dev/dma_heap/*'))
volumes = [f'{p}:{p}:ro' for p in ['/usr/lib/rfsa', '/usr/share/libdrm'] if Path(p).exists()]
(ROOT/'compose.hardware.json').write_text(json.dumps({'services': {'app': {
    'devices': [f'{d}:{d}' for d in devices], 'volumes': volumes}}}, indent=2))
print('Generated local GPU/NPU mounts. No privileged container is required.')
