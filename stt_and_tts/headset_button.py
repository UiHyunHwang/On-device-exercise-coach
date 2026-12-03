"""Start a voice turn from the Rubik Pi analog headset's BTN_0 event."""

import select
import struct
import sys

from .exercise_voice import app_request


DEVICE = '/dev/input/by-path/platform-sound-event'
INPUT_EVENT = struct.Struct('@llHHi')
EV_KEY = 1
BTN_0 = 0x100


def is_headset_press(packet):
    _, _, event_type, code, value = INPUT_EVENT.unpack(packet)
    return (event_type, code, value) == (EV_KEY, BTN_0, 1)


def listen():
    with open(DEVICE, 'rb', buffering=0) as events:
        while packet := events.read(INPUT_EVENT.size):
            if not is_headset_press(packet):
                continue
            try:
                state = app_request('/api/state')
                if state['mode'] in ('home', 'summary'):
                    state = app_request('/api/action', {'action': 'consult'})
                if state['mode'] in ('consult', 'workout') and not state['llm_busy']:
                    app_request('/api/voice', {}, timeout=181)
            except (OSError, RuntimeError, ValueError) as error:
                print(f'Headset voice request failed: {error}', file=sys.stderr, flush=True)
            # Discard key events that accumulated during the voice turn.
            while select.select([events], [], [], 0)[0]:
                if not events.read(INPUT_EVENT.size):
                    return


if __name__ == '__main__':
    listen()
