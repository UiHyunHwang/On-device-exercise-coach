"""Synthesize a coach reply using a single ONNX Runtime thread."""

import json
import re
import subprocess
import sys
import time
import wave
from contextlib import ExitStack

def load_voice(model):
    import onnxruntime as ort
    from piper import PiperConfig, PiperVoice
    with open(model + '.json', encoding='utf-8') as config_file:
        config = PiperConfig.from_dict(json.load(config_file))

    # The default ONNX thread pool pins workers outside the voice service's CPU mask.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(model, sess_options=options, providers=['CPUExecutionProvider'])
    return PiperVoice(session=session, config=config)


def speech_chunks(deltas):
    pending = ''
    first = True
    for delta in deltas:
        pending += delta
        while True:
            # Whitespace confirms the preceding word, even when a token splits it.
            words = list(re.finditer(r'\S+(?=\s)', pending))
            boundary = None
            for index, word in enumerate(words, 1):
                if not any(c.isalnum() for c in pending[:word.end()]):
                    continue
                if first or index >= 6 or word.group().rstrip('"”’)').endswith(('.', '!', '?', ',', ';', ':')):
                    boundary = word.end()
                    break
            if boundary is None:
                break
            yield pending[:boundary].strip()
            pending = pending[boundary:].lstrip()
            first = False
    if pending.strip():
        yield pending.strip()


def speak(voice, playback):
    # Keep one playback stream open across sentences and drain the last samples on EOF.
    player = None
    first_pcm = None
    with ExitStack() as resources:
        for text in speech_chunks(json.loads(line) for line in sys.stdin):
            for chunk in voice.synthesize(text):
                if player is None:
                    cmd = [*playback, '--raw', '--format=s16le', '--channels=1',
                           f'--rate={chunk.sample_rate}', '--latency-msec=80']
                    player = resources.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE))
                    resources.callback(player.stdin.close)
                pcm = chunk.audio_int16_bytes
                if first_pcm is None:
                    first_pcm = time.monotonic()
                player.stdin.write(pcm)
                player.stdin.flush()
        if player is None:
            raise RuntimeError('Piper produced no speech audio.')
        player.stdin.close()
        if player.wait():
            raise RuntimeError('Board speaker playback failed.')
    print(json.dumps({'first_pcm': first_pcm}))


def main():
    model, output, *args = sys.argv[1:]
    voice = load_voice(model)
    if output == '--speak':
        speak(voice, args)
    else:
        with wave.open(output, 'wb') as wav:
            voice.synthesize_wav(sys.stdin.read().strip(), wav)


if __name__ == '__main__':
    main()
