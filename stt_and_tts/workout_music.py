"""Play the workout soundtrack on the board from the first Go through the rests between sets."""

from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen

TRACK = Path(__file__).resolve().parents[1] / 'sounds' / 'A2O, A2O LITE - NEON [가사Lyrics].mp3'


def should_play(state):
    workout = state.get('workout') or {}
    if state.get('mode') != 'workout' or not state.get('active') or workout.get('paused'):
        return False
    phase = workout.get('phase')
    if phase in ('exercising', 'rest'):
        return True
    return workout.get('completed_sets', 0) > 0 and phase in ('calibration', 'announcing', 'countdown')


def start_player():
    return subprocess.Popen([
        'ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
        '-stream_loop', '-1', '-threads', '1', '-i', str(TRACK), '-vn',
        '-af', 'volume=0.8', '-f', 'pulse',
        '-name', 'Workout Music', '-buffer_duration', '150', 'NEON',
    ])


@contextmanager
def quieter_during_count():
    """Attenuate only the soundtrack stream; preserve its channel balance."""
    saved = []
    try:
        result = subprocess.run(['pactl', '--format=json', 'list', 'sink-inputs'],
                                check=True, capture_output=True, text=True, timeout=1)
        for stream in json.loads(result.stdout):
            if stream['properties'].get('application.name') != 'Workout Music':
                continue
            index = str(stream['index'])
            volumes = [str(channel['value']) for channel in stream['volume'].values()]
            # PulseAudio volumes use a cubic scale. This gives 18% linear gain.
            quiet = [str(round(int(v) * 0.18**(1/3))) for v in volumes]
            subprocess.run(['pactl', 'set-sink-input-volume', index, *quiet],
                           check=True, capture_output=True, timeout=1)
            saved.append((index, volumes))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        logging.warning('Could not lower the soundtrack for this count')
    try:
        yield
    finally:
        for index, volumes in saved:
            try:
                subprocess.run(['pactl', 'set-sink-input-volume', index, *volumes],
                               capture_output=True, timeout=1)
            except (OSError, subprocess.SubprocessError):
                logging.warning('Could not restore the soundtrack volume')


def stop_player(player):
    if player is not None and player.poll() is None:
        player.terminate()
        try:
            player.wait(timeout=2)
        except subprocess.TimeoutExpired:
            player.kill()
            player.wait()


def main():
    url = 'http://127.0.0.1:' + os.environ.get('APP_PORT', '8090') + '/api/state'
    player = None
    retry_after = 0
    try:
        while True:
            try:
                with urlopen(url, timeout=1) as response:
                    playing = should_play(json.load(response))
            except (OSError, ValueError):
                playing = False
            if not playing:
                stop_player(player)
                player = None
                retry_after = 0
            elif player is None or player.poll() is not None:
                if time.monotonic() >= retry_after:
                    retry_after = time.monotonic() + 4
                    try:
                        player = start_player()
                    except OSError:
                        logging.exception('Could not start workout music')
            time.sleep(.5 if playing else .75)
    finally:
        stop_player(player)


if __name__ == '__main__':
    main()
