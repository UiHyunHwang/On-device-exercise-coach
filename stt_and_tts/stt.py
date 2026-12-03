"""Optimized local speech recognition through whisper.cpp."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path


class STTError(RuntimeError):
    """Speech recognition could not be completed."""


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    language: str
    duration_seconds: float
    processing_seconds: float

    @property
    def realtime_factor(self) -> float:
        return self.processing_seconds / self.duration_seconds if self.duration_seconds else 0.0

    def as_dict(self) -> dict[str, str | float]:
        return {
            "text": self.text,
            "language": self.language,
            "duration_seconds": round(self.duration_seconds, 3),
            "processing_seconds": round(self.processing_seconds, 3),
            "realtime_factor": round(self.realtime_factor, 3),
        }

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), ensure_ascii=False)


class WhisperCppSTT:
    def __init__(self, binary: str | Path, model: str | Path, *, threads: int = 4) -> None:
        self.binary = Path(binary).expanduser().resolve()
        self.model = Path(model).expanduser().resolve()
        if threads < 1:
            raise ValueError("threads must be at least 1")
        self.threads = threads

    def _validate_runtime(self) -> None:
        if not self.binary.is_file():
            raise STTError(f"whisper.cpp executable is missing: {self.binary}; run setup.sh")
        if not self.model.is_file():
            raise STTError(f"Whisper model is missing: {self.model}; run setup.sh")

    @staticmethod
    def _duration(path: Path) -> float:
        try:
            with wave.open(str(path), "rb") as wav_file:
                return wav_file.getnframes() / wav_file.getframerate()
        except (wave.Error, OSError) as exc:
            raise STTError(f"input must be a readable WAV file: {exc}") from exc

    @staticmethod
    def _is_whisper_wav(path: Path) -> bool:
        try:
            with wave.open(str(path), "rb") as wav_file:
                return (
                    wav_file.getnchannels() == 1
                    and wav_file.getsampwidth() == 2
                    and wav_file.getframerate() == 16_000
                    and wav_file.getnframes() > 0
                )
        except (wave.Error, OSError):
            return False

    @staticmethod
    def _normalize(source: Path, destination: Path) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise STTError("ffmpeg is required to normalize this audio file")
        command = [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(destination),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=300)
        except subprocess.TimeoutExpired as exc:
            raise STTError("audio normalization timed out") from exc
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.decode(errors="replace").strip()
            raise STTError(f"audio normalization failed: {detail}") from exc

    def transcribe(self, audio: str | Path, *, language: str = "en", adaptive_context: bool = False,
                   decode_timestamps: bool = False) -> Transcript:
        self._validate_runtime()
        source = Path(audio).expanduser().resolve()
        if not source.is_file():
            raise STTError(f"audio file does not exist: {source}")
        with tempfile.TemporaryDirectory(prefix="rubikpi-stt-") as temporary:
            work_dir = Path(temporary)
            normalized = source if self._is_whisper_wav(source) else work_dir / "input.wav"
            if normalized != source:
                self._normalize(source, normalized)
            duration = self._duration(normalized)
            output_prefix = work_dir / "transcript"
            command = [
                str(self.binary),
                "--model",
                str(self.model),
                "--file",
                str(normalized),
                "--language",
                language,
                "--threads",
                str(self.threads),
                "--processors",
                "1",
                "--beam-size",
                "3",
                "--output-txt",
                "--output-file",
                str(output_prefix),
            ]
            if not decode_timestamps:
                command.append("--no-timestamps")
            if adaptive_context:
                # Whisper uses 50 encoder frames/s. Leave a margin for the end of speech.
                frames = 64 * math.ceil((duration * 50 + 32) / 64)
                command.extend(["--audio-ctx", str(min(1500, max(384, frames)))])
            started = time.perf_counter()
            try:
                result = subprocess.run(
                    command,
                    check=True,
                    text=True,
                    capture_output=True,
                    timeout=max(120.0, duration * 20.0),
                )
            except subprocess.TimeoutExpired as exc:
                raise STTError("speech recognition timed out") from exc
            except subprocess.CalledProcessError as exc:
                detail = (exc.stderr or exc.stdout).strip()
                raise STTError(f"speech recognition failed: {detail}") from exc
            elapsed = time.perf_counter() - started
            transcript_path = output_prefix.with_suffix(".txt")
            if not transcript_path.is_file():
                raise STTError(f"whisper.cpp did not create a transcript: {result.stderr.strip()}")
            text = " ".join(transcript_path.read_text(encoding="utf-8").split())
            if not text:
                raise STTError("no speech was recognized")
            return Transcript(text, language, duration, elapsed)
