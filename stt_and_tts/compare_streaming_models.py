"""Compare online ASR candidates on the retained four-WAV suite."""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

from .benchmark_ptt import SAMPLES, word_errors, words
from .config import RUNTIME_DIR


ROOT = RUNTIME_DIR / "models" / "sherpa"
MODELS = {
    "zipformer-20m": ROOT / "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
    "zipformer-en": ROOT / "sherpa-onnx-streaming-zipformer-en-2023-06-26",
    "x-asr-160ms": ROOT / "sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05",
    "x-asr-480ms": ROOT / "sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05",
    "x-asr-960ms": ROOT / "sherpa-onnx-x-asr-960ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05",
    "x-asr-1920ms": ROOT / "sherpa-onnx-x-asr-1920ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05",
}


def model_file(directory: Path, kind: str) -> Path:
    choices = sorted(directory.glob(f"{kind}*.int8.onnx"))
    if kind == "decoder" and not choices:
        choices = sorted(directory.glob("decoder*.onnx"))
    if not choices:
        raise FileNotFoundError(f"no {kind} model in {directory}")
    return choices[0]


def make_recognizer(directory: Path, threads: int) -> object:
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(directory / "tokens.txt"),
        encoder=str(model_file(directory, "encoder")),
        decoder=str(model_file(directory, "decoder")),
        joiner=str(model_file(directory, "joiner")),
        num_threads=threads,
        decoding_method="greedy_search",
        provider="cpu",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2])
    parser.add_argument(
        "--output",
        type=Path,
        default=RUNTIME_DIR / "benchmark" / "results-online-models.json",
    )
    args = parser.parse_args()
    rows: list[dict[str, object]] = []
    for model_name in args.models:
        directory = MODELS[model_name]
        for threads in args.threads:
            load_started = time.perf_counter()
            recognizer = make_recognizer(directory, threads)
            load_seconds = time.perf_counter() - load_started
            print(f"\n{model_name} t={threads} load={load_seconds:.2f}s")
            for sample_name, (audio, expected) in SAMPLES.items():
                with wave.open(str(audio), "rb") as wav_file:
                    pcm = wav_file.readframes(wav_file.getnframes())
                    duration = wav_file.getnframes() / wav_file.getframerate()
                samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
                samples *= 1.0 / 32768.0
                stream = recognizer.create_stream()
                cpu_before = resource.getrusage(resource.RUSAGE_SELF)
                started = time.perf_counter()
                first_partial_seconds = None
                for offset in range(0, len(samples), 3200):
                    stream.accept_waveform(16000, samples[offset : offset + 3200])
                    while recognizer.is_ready(stream):
                        recognizer.decode_stream(stream)
                    if first_partial_seconds is None and recognizer.get_result(stream):
                        first_partial_seconds = offset / 16000.0
                finish_started = time.perf_counter()
                # The X-ASR right context needs 0.8 s to flush the last word on
                # short utterances. This is synthetic silence, not wall-clock wait.
                stream.accept_waveform(16000, np.zeros(12800, dtype=np.float32))
                stream.input_finished()
                while recognizer.is_ready(stream):
                    recognizer.decode_stream(stream)
                finalize_ms = (time.perf_counter() - finish_started) * 1000
                elapsed = time.perf_counter() - started
                cpu_after = resource.getrusage(resource.RUSAGE_SELF)
                cpu_seconds = (cpu_after.ru_utime + cpu_after.ru_stime) - (
                    cpu_before.ru_utime + cpu_before.ru_stime
                )
                details = recognizer.get_result_all(stream)
                probabilities = [math.exp(value) for value in details.ys_probs]
                confidence = sum(probabilities) / len(probabilities) if probabilities else 0
                actual = " ".join(details.text.split())
                corrected = actual.lower().replace("rubic pie", "rubik pi")
                row = {
                    "model": model_name,
                    "threads": threads,
                    "sample": sample_name,
                    "duration_seconds": round(duration, 3),
                    "compute_ms": round(elapsed * 1000, 1),
                    "finalize_ms": round(finalize_ms, 1),
                    "rtf": round(elapsed / duration, 3),
                    "cpu_ms": round(cpu_seconds * 1000, 1),
                    "confidence": round(confidence, 3),
                    "first_partial_audio_seconds": first_partial_seconds,
                    "errors": word_errors(expected, actual),
                    "corrected_errors": word_errors(expected, corrected),
                    "expected_words": len(words(expected)),
                    "transcript": actual,
                    "load_seconds": round(load_seconds, 2),
                }
                rows.append(row)
                print(
                    f"  {sample_name:7} compute={elapsed*1000:6.1f}ms "
                    f"final={finalize_ms:5.1f}ms err={row['errors']}: {actual}"
                )
            del recognizer
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nsaved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
