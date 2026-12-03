"""One local voice turn, started by the exercise app's socket request."""

import json
import os
import re
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .audio import AudioError, AudioRecorder, play_audio, playback_command, require_audible_wav
from .config import RUNTIME_DIR, Settings
from .workout_music import quieter_during_count
from .stt import STTError, WhisperCppSTT


APP = 'http://127.0.0.1:8090'
MAX_HOLD_SECONDS = 45


class CaptureCancelled(Exception):
    pass


def warm_consult_model():
    """Wake the local sleeping model without generating or changing chat history."""
    try:
        state = app_request('/api/state', timeout=2)
        if state['mode'] != 'consult' or state['llm_busy'] or state.get('replay_prefetch', {}).get('running'):
            return
        request = Request('http://127.0.0.1:8081/tokenize', data=b'{"content":" "}',
                          headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=8) as response:
            response.read()
    except (OSError, RuntimeError, ValueError):
        pass  # Normal chat will wake the model if the best-effort request fails.


def app_request(path, payload=None, timeout=5):
    body = None if payload is None else json.dumps(payload).encode()
    request = Request(APP + path, data=body, headers={'Content-Type': 'application/json'})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        with error:
            detail = json.load(error).get('error', 'The exercise app rejected the request.')
        raise RuntimeError(detail) from error


def ask_coach(transcript, mode, speak=None):
    state = app_request('/api/state')
    if state['mode'] != mode or state['llm_busy']:
        raise RuntimeError('The coach is busy or the conversation changed. Please try again.')
    state = app_request('/api/chat', {'text': transcript, 'reply_mode': 'normal',
                                      'delivery': 'speech', 'mode': mode})
    user = next((msg for msg in reversed(state['messages']) if msg['role'] == 'user'), None)
    if not user or user['text'] != transcript:
        raise RuntimeError('The coach did not accept this question.')
    user_id = user['id']
    epoch = state.get('voice_epoch')
    forwarded = ''
    first_snapshot = True
    deadline = time.monotonic() + 80
    while True:
        messages = state['messages']
        index = next((i for i, msg in enumerate(messages) if msg['id'] == user_id), None)
        if (index is None or state['mode'] != mode or state.get('voice_epoch') != epoch
                or any(msg['role'] == 'user' for msg in messages[index+1:])):
            raise RuntimeError('The conversation changed before the coach could reply.')
        replies = [msg for msg in messages[index+1:] if msg['role'] == 'assistant']
        answer = next((msg for msg in replies if msg['source'] in ('llm', 'error')), None)
        if not state['llm_busy']:
            if not answer and replies and first_snapshot:
                answer = replies[0]  # A synchronous workout command.
            if answer and answer['source'] != 'error':
                final = answer['text'].strip()
                if speak:
                    if not final.startswith(forwarded) and final != forwarded.rstrip():
                        raise RuntimeError('The spoken reply changed. Check the final text on screen.')
                    if len(final) > len(forwarded):
                        speak(final[len(forwarded):])
                return final
            raise RuntimeError('The coach did not finish this reply. Please try again.')
        if speak and answer and answer.get('speech_stream'):
            # The app marks only direct-answer text as speakable. Preserve spaces
            # across updates so Piper can distinguish a complete word from a token.
            partial = answer['text'].lstrip()
            if partial.startswith(forwarded) and len(partial) > len(forwarded) and not any(c in partial for c in '<[`'):
                speak(partial[len(forwarded):])
                forwarded = partial
        if time.monotonic() >= deadline:
            raise RuntimeError('The coach took too long to reply.')
        first_snapshot = False
        time.sleep(.07 if epoch is not None else .5)
        state = app_request('/api/chat/voice-state' if epoch is not None else '/api/state')


# Piper accepts IPA between double brackets. Flite uses the plain-text reading.
COUNT_READINGS = {
    1: ('wˈʌn', 'One'),
    2: ('tˈuːuː', 'Too'),
    3: ('θɹˈiː', 'Three'),
    4: ('fˈɔːɹ', 'Four'),
    5: ('fˈaɪv', 'Five'),
    6: ('sˈɪks', 'Six'),
    7: ('sˈɛvən', 'Seven'),
    8: ('ˈeɪt', 'Eight'),
    9: ('nˈaɪn', 'Nine'),
    10: ('tˈɛn', 'Ten'),
}


def piper_command():
    piper = RUNTIME_DIR / 'piper-python'
    model = RUNTIME_DIR / 'models/vits-piper-en_US-ryan-medium/en_US-ryan-medium.onnx'
    if (piper / 'piper').is_dir() and model.is_file() and model.with_suffix('.onnx.json').is_file():
        environment = dict(os.environ, PYTHONPATH=str(piper), PYTHONDONTWRITEBYTECODE='1',
                           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        worker = Path(__file__).with_name('piper_worker.py')
        return [sys.executable, str(worker), str(model)], environment
    return None


def synthesize(text, work, *, phonemes=None):
    text = ' '.join(text.split())
    output = work / 'answer.wav'
    piper = piper_command()
    if piper:
        command, environment = piper
        subprocess.run([*command, str(output)],
                       input=(f'[[{phonemes}]]' if phonemes else text)+'\n', text=True, env=environment, check=True, capture_output=True, timeout=30)
        if output.stat().st_size <= 44:
            raise RuntimeError('Piper produced no speech audio.')
        return output

    script = work / 'answer.txt'
    script.write_text(text, encoding='utf-8')
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-f', 'lavfi',
                    '-i', f'flite=textfile={script}:voice=slt', '-y', '-ac', '1', str(output)],
                   check=True, capture_output=True, timeout=10)
    return output


@contextmanager
def speech_worker(sink):
    piper = piper_command()
    if not piper:
        yield None
        return
    command, environment = piper
    with subprocess.Popen([*command, '--speak', *playback_command(sink)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, env=environment, start_new_session=True) as worker:
        try:
            yield worker
        finally:
            if worker.poll() is None:
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def repetition_loop(text, *, check_pairs=False):
    # Ignore case and punctuation so different sentence endings cannot hide a loop.
    words = ' '.join(re.findall(r"[a-z0-9]+", text.casefold()))
    if check_pairs and re.search(r'\b(\w+(?: \w+){4,}) \1\b', words):
        return True
    return bool(re.search(r'\b(\w+(?: \w+)+)(?: \1){2}\b|\b(\w+)(?: \2){5}\b', words))


def transcribe_question(whisper, recording):
    text = whisper.transcribe(recording, language='en', adaptive_context=True).text
    if len(text) <= 600 and not repetition_loop(text, check_pairs=True):
        return text
    # Decode the original audio again before anything is posted to chat.
    text = whisper.transcribe(recording, language='en', decode_timestamps=True).text
    if len(text) > 600:
        raise STTError('The recording produced too much text. Please ask a shorter question.')
    if repetition_loop(text):
        raise STTError('Speech recognition kept repeating. Please record the question again.')
    return text


def voice_turn(mode):
    settings = Settings.from_env()
    with tempfile.TemporaryDirectory(prefix='exercise-voice-') as temporary, ExitStack() as resources:
        work = Path(temporary)
        recording = work / 'question.wav'
        with AudioRecorder(settings.source).capture(recording):
            print(json.dumps({'recording': True, 'max_hold_seconds': MAX_HOLD_SECONDS}), flush=True)
            worker = resources.enter_context(speech_worker(settings.sink))
            if mode == 'consult':
                threading.Thread(target=warm_consult_model, daemon=True).start()
            if not select.select([sys.stdin], [], [], MAX_HOLD_SECONDS)[0]:
                raise AudioError('Recording timed out. Release Space, then hold it again.')
            if sys.stdin.readline(16).strip() != 'stop':
                raise CaptureCancelled
            released = time.monotonic()
        require_audible_wav(recording)
        whisper = WhisperCppSTT(settings.stt_binary, RUNTIME_DIR/'models/ggml-base.en-q5_1.bin', threads=2)
        stt_started = time.monotonic()
        transcript = transcribe_question(whisper, recording)
        submitted = time.monotonic()
        first_text = None
        def speak(text):
            nonlocal first_text
            if first_text is None:
                first_text = time.monotonic()
            worker.stdin.write(json.dumps(text)+'\n')
            worker.stdin.flush()
        answer = ask_coach(transcript, mode, speak if worker else None)
        answered = time.monotonic()
        if worker:
            output, _ = worker.communicate(timeout=110)
            if worker.returncode:
                raise AudioError('The voice synthesizer or board speaker failed.')
            first_pcm = json.loads(output)['first_pcm']
        else:
            wav = synthesize(answer, work)
            first_pcm = time.monotonic()
            play_audio(wav, sink=settings.sink)
        timings = dict(stt_s=round(submitted-stt_started, 3), coach_s=round(answered-submitted, 3),
                       release_to_playback_s=round(first_pcm-released, 3))
        if first_text is not None:
            timings['first_text_to_playback_s'] = round(first_pcm-first_text, 3)
        print(f'Voice latency {json.dumps(timings)}', file=sys.stderr, flush=True)
        return {'transcript': transcript, 'answer': answer, 'timings': timings}


def play_feedback(text, work, sink):
    # Engine.on_event emits "N." alone or before its final set announcement.
    count = re.fullmatch(r'([1-9][0-9]{0,2})\.(?: (Set .+))?', text)
    if count and int(count[1]) <= 200:
        number = int(count[1])
        phonemes, reading = COUNT_READINGS.get(number, (None, str(number)))
        source = synthesize(reading, work, phonemes=phonemes)
        output = work / 'count.wav'
        # Limit peaks after amplification, with no automatic make-up gain.
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-filter_threads', '1',
                        '-i', str(source), '-af',
                        'atempo=0.80,volume=1.5,alimiter=limit=0.98:level=0:latency=1',
                        str(output)], check=True, capture_output=True, timeout=10)
        with quieter_during_count():
            play_audio(output, sink=sink)
        text = count[2]
    if text:
        play_audio(synthesize(text, work), sink=sink)


def speak_feedback():
    text = json.loads(sys.stdin.readline(4096))
    if not isinstance(text, str) or not text.strip() or len(text) > 400:
        raise ValueError('Invalid workout feedback text.')
    settings = Settings.from_env()
    with tempfile.TemporaryDirectory(prefix='exercise-feedback-') as temporary:
        play_feedback(text, Path(temporary), settings.sink)
    return {'played': True}


def main():
    mode = sys.stdin.readline(32).strip()
    try:
        if mode == 'feedback':
            result = speak_feedback()
        elif mode in ('consult', 'workout'):
            result = voice_turn(mode)
        else:
            raise ValueError('Voice input requires the coach or workout screen.')
    except CaptureCancelled:
        result = {'cancelled': True}
    except (AudioError, STTError, RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
        print(f'Exercise voice: {error}', file=sys.stderr, flush=True)
        result = {'error': str(error) if isinstance(error, (AudioError, RuntimeError, ValueError))
                  else 'The local voice turn could not finish. Check the board microphone and speaker.'}
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
