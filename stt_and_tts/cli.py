"""Command-line entry point for recording, STT, TTS, and round-trip tests."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Protocol

from .audio import AudioError, AudioRecorder, available_audio_devices, play_audio
from .config import RUNTIME_DIR, Settings
from .stt import STTError, WhisperCppSTT
from .tts import EdgeTTS, PiperTTS, TTSError


class TTSBackend(Protocol):
    def synthesize(self, text: str, output: str | Path) -> Path: ...


def _stt(settings: Settings) -> WhisperCppSTT:
    return WhisperCppSTT(settings.stt_binary, settings.stt_model, threads=settings.stt_threads)


def _tts(settings: Settings) -> TTSBackend:
    if settings.tts_backend == "edge":
        return EdgeTTS(settings.tts_voice)
    if settings.piper_model is None:
        raise TTSError("PIPER_MODEL must be set when TTS_BACKEND=piper")
    return PiperTTS(settings.piper_model, settings.piper_binary)


def _record(settings: Settings, output: Path, seconds: float) -> None:
    stats = AudioRecorder(settings.source).record(output, seconds)
    print(
        f"recorded {stats.duration_seconds:.2f}s, {stats.sample_rate} Hz, "
        f"peak={stats.peak}, rms={stats.rms_dbfs:.1f} dBFS -> {output.resolve()}"
    )


def _speak(settings: Settings, text: str, output: Path | None, no_play: bool) -> None:
    if output is not None:
        generated = _tts(settings).synthesize(text, output)
        if not no_play:
            play_audio(generated, sink=settings.sink)
        print(f"synthesized -> {generated}")
        return
    if no_play:
        raise ValueError("--no-play requires --output so the generated audio is not discarded")
    with tempfile.TemporaryDirectory(prefix="rubikpi-speak-") as temporary:
        generated = _tts(settings).synthesize(text, Path(temporary) / "speech.wav")
        play_audio(generated, sink=settings.sink)


def _doctor(settings: Settings) -> int:
    checks: list[tuple[str, bool, str]] = []
    for command in ("parecord", "paplay", "pactl", "ffmpeg"):
        path = shutil.which(command)
        checks.append((command, path is not None, path or "not found"))
    checks.extend(
        [
            ("whisper.cpp", settings.stt_binary.is_file(), str(settings.stt_binary)),
            ("STT model", settings.stt_model.is_file(), str(settings.stt_model)),
            (
                "fast whisper-server",
                (RUNTIME_DIR / "whisper.cpp" / "build-fast" / "bin" / "whisper-server").is_file(),
                str(RUNTIME_DIR / "whisper.cpp" / "build-fast" / "bin" / "whisper-server"),
            ),
            (
                "fast STT model",
                (RUNTIME_DIR / "models" / "ggml-base.en-q5_1.bin").is_file(),
                str(RUNTIME_DIR / "models" / "ggml-base.en-q5_1.bin"),
            ),
        ]
    )
    if settings.tts_backend == "edge":
        try:
            import edge_tts  # noqa: F401

            edge_status = True
        except ImportError:
            edge_status = False
        checks.append(("edge-tts", edge_status, settings.tts_voice))
    else:
        piper_ok = settings.piper_binary is not None and settings.piper_binary.is_file()
        model_ok = settings.piper_model is not None and settings.piper_model.is_file()
        checks.append(("Piper", piper_ok, str(settings.piper_binary or "not configured")))
        checks.append(("Piper model", model_ok, str(settings.piper_model or "not configured")))
    try:
        sources, sinks = available_audio_devices()
        source_ok = settings.source in sources
        sink_ok = settings.sink is None or settings.sink in sinks
        checks.append(("audio source", source_ok, settings.source))
        checks.append(("audio sink", sink_ok, settings.sink or "system default"))
    except AudioError as exc:
        checks.append(("audio devices", False, str(exc)))

    for name, ok, detail in checks:
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")
    failed = [name for name, ok, _detail in checks if not ok]
    if failed:
        print(f"\n{len(failed)} check(s) failed. Run ./stt_and_tts/setup.sh if runtime files are missing.")
        return 1
    print("\nAll checks passed.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m stt_and_tts")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("doctor", help="check dependencies and audio devices")
    record = subparsers.add_parser("record", help="record a 16 kHz mono WAV")
    record.add_argument("output", type=Path)
    record.add_argument("--seconds", type=float, default=5.0)

    transcribe = subparsers.add_parser("transcribe", help="transcribe an audio file")
    transcribe.add_argument("audio", type=Path)
    transcribe.add_argument("--language")
    transcribe.add_argument("--json", action="store_true")

    speak = subparsers.add_parser("speak", help="synthesize and play text")
    speak.add_argument("text")
    speak.add_argument("--output", type=Path)
    speak.add_argument("--no-play", action="store_true")

    listen = subparsers.add_parser("listen", help="record and transcribe once")
    listen.add_argument("--seconds", type=float, default=5.0)
    listen.add_argument("--language")

    roundtrip = subparsers.add_parser("roundtrip", help="record, transcribe, and speak it back")
    roundtrip.add_argument("--seconds", type=float, default=5.0)
    roundtrip.add_argument("--language")

    ptt = subparsers.add_parser(
        "ptt", help="run the browser push-to-talk latency tester"
    )
    ptt.add_argument("--host", default="0.0.0.0")
    ptt.add_argument("--port", type=int, default=8765)
    ptt.add_argument("--prompt", default="Rubik Pi")
    ptt.add_argument("--profile", choices=("fast", "base"), default="fast")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = Settings.from_env()
        if args.command == "doctor":
            return _doctor(settings)
        if args.command == "record":
            _record(settings, args.output, args.seconds)
            return 0
        if args.command == "transcribe":
            result = _stt(settings).transcribe(args.audio, language=args.language or settings.language)
            print(result.to_json() if args.json else result.text)
            return 0
        if args.command == "speak":
            _speak(settings, args.text, args.output, args.no_play)
            return 0
        if args.command == "ptt":
            from .ptt import run_ptt_server

            return run_ptt_server(
                settings,
                host=args.host,
                port=args.port,
                prompt=args.prompt,
                profile=args.profile,
            )

        with tempfile.TemporaryDirectory(prefix="rubikpi-listen-") as temporary:
            recording = Path(temporary) / "recording.wav"
            _record(settings, recording, args.seconds)
            result = _stt(settings).transcribe(
                recording, language=args.language or settings.language
            )
            print(result.text)
            print(
                f"STT {result.processing_seconds:.2f}s "
                f"(real-time factor {result.realtime_factor:.2f}x)"
            )
            if args.command == "roundtrip":
                _speak(settings, result.text, None, False)
        return 0
    except (AudioError, STTError, TTSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
