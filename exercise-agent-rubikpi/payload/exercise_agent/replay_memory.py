"""Wait for idle model memory before starting a board replay."""
import time
from pathlib import Path


def available_mib():
    values = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(values['MemAvailable'].split()[0])/1024


def wait_for_room(minimum_mib=3072, timeout=35):
    started = time.monotonic()
    initial = available_mib()
    available = initial
    while available < minimum_mib:
        if time.monotonic()-started >= timeout:
            raise RuntimeError('복기를 생성할 메모리를 확보하지 못했어요. 잠시 후 다시 시도해 주세요.')
        time.sleep(.5)
        available = available_mib()
    return dict(seconds=time.monotonic()-started,initial_available_mib=initial,available_mib=available)
