"""Install a host camera service without taking over an occupied camera port."""
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parent
assert os.geteuid() == 0, 'Use sudo python3 install_camera.py'
subprocess.run(['gst-inspect-1.0', 'qtiqmmfsrc'], check=True, stdout=subprocess.DEVNULL)
subprocess.run(['/usr/bin/python3', '-c', 'import gi; gi.require_version("Gst","1.0"); from gi.repository import Gst'], check=True)
service = 'exercise-camera.service'
if subprocess.run(['systemctl', 'is-active', '--quiet', service]).returncode == 0:
    print('Exercise camera service already running. No changes made.')
    raise SystemExit(0)
with socket.socket() as sock:
    if sock.connect_ex(('127.0.0.1', 8080)) == 0:
        raise SystemExit('Port 8080 is occupied. Inspect its owner before stopping any existing camera service.')
override = Path('/var/cache/camera/camxoverridesettings.txt')
old = override.read_text() if override.exists() else ''
override.parent.mkdir(parents=True, exist_ok=True)
backup = override.with_name(override.name+'.before-exercise-'+str(int(time.time())))
if override.exists(): shutil.copy2(override, backup)
lines = [s for s in old.splitlines() if s.split('=', 1)[0].strip() not in ('enableNCSService', 'enableDualIFE')]
override.write_text('\n'.join(lines+['enableNCSService=FALSE', 'enableDualIFE=FALSE'])+'\n')
dest = Path('/opt/exercise-agent-camera')
dest.mkdir(parents=True, exist_ok=True)
shutil.copy2(ROOT/'camera/camera.py', dest/'camera.py')
Path('/etc/systemd/system/exercise-camera.service').write_text('''[Unit]
Description=Exercise stereo camera HTTP bridge
After=cam-server.service network.target
Requires=cam-server.service
[Service]
ExecStart=/usr/bin/python3 /opt/exercise-agent-camera/camera.py serve --stereo
Restart=on-failure
RestartSec=3
CPUAffinity=4 5 6 7
[Install]
WantedBy=multi-user.target
''')
dropin = Path('/etc/systemd/system/cam-server.service.d/90-exercise-camera.conf')
dropin.parent.mkdir(parents=True, exist_ok=True)
if dropin.exists(): shutil.copy2(dropin, dropin.with_suffix('.before-exercise-'+str(int(time.time()))))
dropin.write_text('[Service]\nCPUAffinity=4 5 6 7\n')
subprocess.run(['systemctl', 'daemon-reload'], check=True)
subprocess.run(['systemctl', 'restart', 'cam-server'], check=True)
subprocess.run(['systemctl', 'enable', '--now', service], check=True)
print('Camera installed. Verify both channels at http://127.0.0.1:8080/status.json')
