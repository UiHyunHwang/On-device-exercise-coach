"""Create a transfer archive with no mutable state or local driver copies."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent
os.sched_setaffinity(0, {4, 5, 6, 7})
members = ['Dockerfile', '.dockerignore', 'compose.yaml', 'container_app.py', 'smoke.py',
           'assemble.py', 'prepare_host.py', 'setup-board.sh', 'run.sh', 'install_camera.py',
           'AGENT_PROMPT.txt', 'README.txt', 'package.py', 'licenses', 'payload', 'models',
           'seed-runtime', 'calibration-archive', 'camera', 'source-packages.txt',
           'source-environment.json', 'venv-lock.txt', 'avatar-venv-lock.txt',
           'llm-model-manifest.json', 'validation.json', 'image.tar', 'image-id.txt', 'image-config-id.txt']
image_id = subprocess.check_output(['sudo', 'docker', 'image', 'inspect',
                '-f', '{{.Id}}', 'exercise-agent:rubikpi-20261129'], text=True).strip()
(ROOT/'image-id.txt').write_text(image_id+'\n')
subprocess.run(['sudo', 'docker', 'save', '-o', str(ROOT/'image.tar'),
                'exercise-agent:rubikpi-20261129'], check=True)
subprocess.run(['sudo', 'chown', f'{os.getuid()}:{os.getgid()}', str(ROOT/'image.tar')], check=True)
hashes = []
files = []
for name in members:
    entry = ROOT/name
    assert entry.exists(), entry
    for path in sorted(entry.rglob('*')) if entry.is_dir() else [entry]:
        if path.is_file() and not path.is_symlink() and '__pycache__' not in path.parts:
            digest = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
            relative = path.relative_to(ROOT).as_posix()
            hashes.append(f'{digest}  {relative}')
            files.append({'path': relative, 'bytes': path.stat().st_size, 'sha256': digest})
(ROOT/'SHA256SUMS').write_text('\n'.join(hashes)+'\n')
archive = ROOT.parent/'exercise-agent-rubikpi-20261129.tar.gz'
with tarfile.open(archive, 'w:gz', compresslevel=1, dereference=False) as tar:
    for name in members+['SHA256SUMS']:
        tar.add(ROOT/name, arcname=ROOT.name+'/'+name,
                filter=lambda item: None if '__pycache__' in Path(item.name).parts else item)
digest = hashlib.file_digest(archive.open('rb'), 'sha256').hexdigest()
archive.with_name(archive.name+'.sha256').write_text(f'{digest}  {archive.name}\n')
receipt = {'archive': str(archive), 'archive_bytes': archive.stat().st_size,
           'sha256': digest, 'file_count': len(files), 'personal_data_included': False,
           'excluded': ['state', 'hardware', 'logs', 'research', 'SSH keys', 'private videos'],
           'image_id': subprocess.check_output(['sudo', 'docker', 'image', 'inspect',
                        '-f', '{{.Id}}', 'exercise-agent:rubikpi-20261129'], text=True).strip()}
(ROOT/'transfer-receipt.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt, indent=2))
