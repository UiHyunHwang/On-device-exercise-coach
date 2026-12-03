"""Run one precision per fresh process. See results report for the environment."""
import json
import resource
import sys
import time
import wave
from pathlib import Path

import numpy as np
from stt_and_tts.benchmark_ptt import MODELS, SAMPLES, words, word_errors
from stt_and_tts.config import RUNTIME_DIR

family, variant = sys.argv[1:3]
rows = []
inputs = dict(SAMPLES)
models = RUNTIME_DIR / 'models/sherpa'
test = next(models.glob('*-20M-*/test_wavs'))
for line in (test/'trans.txt').read_text().splitlines():
    filename, text = line.split(' ', 1)
    inputs[filename] = (test/filename, text)
if family == 'whisper':
    from stt_and_tts.stt import WhisperCppSTT, STTError
    from stt_and_tts.exercise_voice import transcribe_question
    files = [MODELS[{'float':'base', 'quant':'base-q5'}[variant]]]
    engine = WhisperCppSTT(RUNTIME_DIR/'whisper.cpp/build/bin/whisper-cli', files[0], threads=2)
else:
    import sherpa_onnx
    from stt_and_tts.compare_streaming_models import MODELS as online
    folder = online[family]
    if family.startswith('x-asr') and variant == 'float':
        folder = Path(sys.argv[3]) / folder.name.replace('-int8-', '-')
    files = []
    for kind in ['encoder','decoder','joiner']:
        opts = sorted(folder.glob(kind+'*.onnx'))
        matched = [p for p in opts if ('int8' in p.name) == (variant=='quant')]
        if not matched and family.startswith('x-asr') and kind=='decoder' and variant=='quant':
            matched = [folder/'decoder.onnx']
        if len(matched)!=1 or not matched[0].is_file():
            raise ValueError(f'Unexpected {kind} files for {family} {variant}: {opts}')
        files.append(matched[0])
    engine = sherpa_onnx.OnlineRecognizer.from_transducer(tokens=str(folder/'tokens.txt'),
            encoder=str(files[0]), decoder=str(files[1]), joiner=str(files[2]),
            num_threads=1, provider='cpu', decoding_method='greedy_search')
for repeat in range(2):
    for name, (path, ref) in inputs.items():
        if family == 'whisper':
            start = time.perf_counter()
            try:
                actual = transcribe_question(engine, path)
            except STTError as exc:
                if 'no speech' not in str(exc):
                    raise
                actual = ''
        else:
            with wave.open(str(path)) as w:
                assert w.getnchannels()==1 and w.getsampwidth()==2
                rate = w.getframerate()
                samples = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype('f') / 32768
            start = time.perf_counter()
            stream = engine.create_stream()
            for offset in range(0, len(samples), rate//5):
                stream.accept_waveform(rate, samples[offset:offset+rate//5])
                while engine.is_ready(stream):
                    engine.decode_stream(stream)
            stream.accept_waveform(rate, np.zeros(round(rate*.8), np.float32))
            stream.input_finished()
            while engine.is_ready(stream):
                engine.decode_stream(stream)
            actual = engine.get_result(stream)
        rows.append(dict(repeat=repeat, sample=name, ms=1000*(time.perf_counter()-start),
                    reference=ref, actual=actual, errors=word_errors(ref, actual), words=len(words(ref))))
usage = resource.RUSAGE_CHILDREN if family=='whisper' else resource.RUSAGE_SELF
result = dict(files=[p.name for p in files], bytes=sum(p.stat().st_size for p in files),
              peak_rss_kib=resource.getrusage(usage).ru_maxrss, rows=rows)
Path(__file__).with_name(f'{family}-{variant}.json').write_text(json.dumps(result, indent=2))
