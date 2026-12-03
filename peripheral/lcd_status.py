#!/usr/bin/env python3
"""Show exercise-agent status on the Rubik Pi ILI9341 LCD."""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from dataclasses import dataclass
from functools import lru_cache
from urllib.error import URLError
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageFont

from lcd_display import ILI9341


API = 'http://127.0.0.1:8090/api/state'
SIZE = (ILI9341.width, ILI9341.height)
BACKGROUND = '#101922'
PANEL = '#202F3A'
TEXT = '#F6FAFC'
MUTED = '#B8C9D5'
MODES = {
    'workout': ('WORKOUT', '#73E8BB'),
    'consult': ('COACH', '#81D3FF'),
    'setup': ('WORKOUT SETUP', '#73E8BB'),
    'summary': ('RESULTS', '#73E8BB'),
    'home': ('READY', '#81D3FF'),
    'offline': ('APP OFFLINE', '#FFCE78'),
}
EXERCISES = {'squat': 'Squat', 'pushup': 'Push-up'}
PHASES = {
    'calibration': 'Check starting position',
    'announcing': 'Get ready',
    'countdown': 'Starting soon',
    'exercising': 'In progress',
    'rest': 'Rest between sets',
    'complete': 'Workout complete',
}


@dataclass(frozen=True)
class Screen:
    mode: str
    title: str
    subtitle: str
    sets: str = ''
    reps: str = ''
    start_cue: str = ''


def count_text(current, total):
    if type(current) is int and type(total) is int and 0 <= current <= total and total > 0:
        return f'{current} / {total}'
    return '--'


def screen_from_state(state):
    mode = state.get('mode')
    if mode == 'workout':
        workout = state.get('workout') or {}
        exercise = (state.get('counter') or {}).get('rules', {}).get('exercise')
        active = state.get('active') and not workout.get('paused')
        stage = workout.get('phase')
        phase = PHASES.get(stage, 'In progress') if active else 'Paused'
        cue = ''
        seconds = workout.get('remaining_seconds')
        if active and stage == 'countdown' and seconds in (3, 2, 1):
            cue = str(seconds)
        elif active and stage == 'exercising' and workout.get('start_signal'):
            cue = 'START!'
        return Screen(mode, EXERCISES.get(exercise, 'Exercise'), phase,
                      count_text(workout.get('current_set'), workout.get('sets')),
                      count_text(workout.get('set_count'), workout.get('reps')), cue)
    if mode == 'consult':
        return Screen(mode, 'Consultation', 'Hold SPACE to speak')
    if mode == 'setup':
        return Screen(mode, 'Get ready', 'Set your goals in the app')
    if mode == 'summary':
        return Screen(mode, 'Workout ended', 'See results in the app')
    return Screen('home', 'Ready', 'Choose a mode in the app')


def read_screen(url):
    try:
        with urlopen(url, timeout=1) as response:
            state = json.load(response)
        if not isinstance(state, dict) or state.get('mode') not in MODES:
            raise ValueError('Invalid exercise app state')
        return screen_from_state(state)
    except (URLError, OSError, ValueError, AttributeError, TypeError):
        return Screen('offline', 'App offline', 'Start the exercise app')


@lru_cache(maxsize=8)
def font(size, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    try:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/'+name, size)
    except OSError:
        return ImageFont.load_default(size=size)


def render(screen, *, demo=False):
    image = Image.new('RGB', SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)
    label, accent = MODES[screen.mode]
    draw.rectangle((0, 0, SIZE[0]-1, 4), fill=accent)
    draw.text((16, 18), label, font=font(15, True), fill=accent)
    if demo:
        draw.text((224, 18), 'DEMO', anchor='ra', font=font(11), fill=MUTED)
    if screen.mode == 'workout':
        draw.text((16, 46), screen.title, font=font(34, True), fill=TEXT)
        if screen.start_cue:
            size = 50 if screen.start_cue == 'START!' else 112
            draw.text((SIZE[0]//2, SIZE[1]//2), screen.start_cue, anchor='mm',
                      font=font(size, True), fill=accent)
            return image
        draw.text((16, 92), screen.subtitle, font=font(15), fill=MUTED)
        for y, caption, value in ((121, 'SET', screen.sets), (211, 'REPS THIS SET', screen.reps)):
            draw.rounded_rectangle((14, y, 226, y+77), radius=8, fill=PANEL)
            draw.text((25, y+8), caption, font=font(14, True), fill=MUTED)
            draw.text((25, y+29), value, font=font(33, True), fill=TEXT)
    else:
        draw.text((120, 134), screen.title, anchor='mm', font=font(27, True), fill=TEXT)
        draw.text((120, 177), screen.subtitle, anchor='mm', font=font(15), fill=MUTED)
    return image


def notify_ready():
    address = os.environ.get('NOTIFY_SOCKET')
    if address:
        if address.startswith('@'):
            address = '\0'+address[1:]
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notifier:
            notifier.sendto(b'READY=1', address)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true', help='show sample modes without starting the app')
    parser.add_argument('--url', default=API, help='exercise app state endpoint')
    args = parser.parse_args()
    lcd = ILI9341()
    initialized = False
    try:
        lcd.initialize()
        initialized = True
        if args.demo:
            lcd.display(render(screen_from_state({'mode': 'consult'}), demo=True))
            print('LCD: consultation demo sent.', flush=True)
            time.sleep(4)
            workout = screen_from_state({'mode': 'workout', 'active': True,
                                         'counter': {'rules': {'exercise': 'squat'}},
                                         'workout': {'phase': 'exercising', 'current_set': 2, 'sets': 3,
                                                     'set_count': 7, 'reps': 12}})
            lcd.display(render(workout, demo=True))
            print('LCD: workout demo sent (Squat, set 2/3, reps 7/12).', flush=True)
            return
        previous = None
        while True:
            poll_started = time.monotonic()
            screen = read_screen(args.url)
            if screen != previous:
                lcd.display(render(screen))
                if previous is None:
                    notify_ready()
                previous = screen
            interval = .25 if screen.start_cue or screen.subtitle == PHASES['announcing'] else .75 if screen.mode == 'workout' else 1
            time.sleep(max(0, poll_started+interval-time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if initialized and not args.demo:
                lcd.command(0x28)
        finally:
            lcd.close()


if __name__ == '__main__':
    main()
