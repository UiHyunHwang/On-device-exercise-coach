"""Wait for idle model memory before starting a board replay."""
import math
import time
from pathlib import Path


def available_mib():
    values = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(values['MemAvailable'].split()[0])/1024


def required_mib(entries):
    # Reserve 2.5 GiB for model runtimes, child fit workers and board services.
    # The two float16 output arrays take 18439 * (3+2) * 2 bytes/frame;
    # budget 256 KiB/frame including joints, masks and serialization overhead.
    frames = 1
    for previous, current in zip(entries, entries[1:]):
        dt = current['t'] - previous['t']
        continuous = previous['epoch'] == current['epoch'] and 0 < dt <= .2
        frames += math.ceil(25 * dt) if continuous else 1
    # Long recordings keep the board's existing admission threshold.
    return min(3072, 2560 + math.ceil(frames / 4))


def wait_for_room(minimum_mib=3072, timeout=35):
    started = time.monotonic()
    initial = available_mib()
    available = initial
    while available < minimum_mib:
        if time.monotonic()-started >= timeout:
            raise RuntimeError(f'Replay needs {minimum_mib} MiB available; board has {available:.0f} MiB after {timeout}s.')
        time.sleep(.5)
        available = available_mib()
    return dict(seconds=time.monotonic()-started,initial_available_mib=initial,available_mib=available,
                required_mib=minimum_mib)
