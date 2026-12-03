"""PulseAudio/PipeWire recording, playback, and input validation."""

from __future__ import annotations

import array
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import wave
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


class AudioError(RuntimeError):
    """Audio capture, validation, or playback failed."""


@dataclass(frozen=True, slots=True)
class AudioStats:
    duration_seconds: float
    peak: int
    rms_dbfs: float
    sample_rate: int
    channels: int

    @property
    def is_silent(self) -> bool:
        return self.peak < 64 or self.rms_dbfs < -60.0


def analyze_wav(path: str | Path) -> AudioStats:
    audio_path = Path(path).expanduser().resolve()
    try:
        with wave.open(str(audio_path), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_rate = wav_file.getframerate()
            sample_width = wav_file.getsampwidth()
            frame_count = wav_file.getnframes()
            frames = wav_file.readframes(frame_count)
    except (FileNotFoundError, wave.Error, OSError) as exc:
        raise AudioError(f"cannot read WAV file {audio_path}: {exc}") from exc
    if sample_width != 2:
        raise AudioError("audio must use signed 16-bit PCM samples")
    if channels not in (1, 2) or sample_rate <= 0 or not frames:
        raise AudioError("audio has an unsupported or empty WAV format")

    samples = array.array("h")
    samples.frombytes(frames)
    if sys.byteorder != "little":
        samples.byteswap()
    peak = max(abs(value) for value in samples)
    rms = math.sqrt(sum(value * value for value in samples) / len(samples))
    rms_dbfs = 20.0 * math.log10(max(rms, 1.0) / 32768.0)
    return AudioStats(frame_count / sample_rate, peak, rms_dbfs, sample_rate, channels)


def _require_command(name: str) -> str:
    command = shutil.which(name)
    if command is None:
        raise AudioError(f"required command is missing: {name}")
    return command


def require_audible_wav(path: str | Path) -> AudioStats:
    stats = analyze_wav(path)
    if stats.is_silent:
        raise AudioError(
            f"recording is effectively silent ({stats.rms_dbfs:.1f} dBFS); "
            "check the headset connection and capture route"
        )
    return stats


class AudioRecorder:
    def __init__(self, source: str, *, sample_rate: int = 16_000) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.source = source
        self.sample_rate = sample_rate

    @contextmanager
    def capture(self, output: str | Path):
        """Record until the caller leaves the context, discarding partial audio on failure."""
        output_path = Path(output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.unlink(missing_ok=True)
        command = [
            _require_command("parecord"),
            f"--device={self.source}",
            "--file-format=wav",
            "--format=s16le",
            f"--rate={self.sample_rate}",
            "--channels=1",
            "--latency-msec=40",
            "--process-time-msec=20",
            "--client-name=stt-and-tts",
            str(output_path),
        ]
        process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            yield
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            _stdout, stderr = process.communicate(timeout=5)
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            output_path.unlink(missing_ok=True)
            raise
        if process.returncode not in (0, -signal.SIGINT):
            output_path.unlink(missing_ok=True)
            raise AudioError(f"recording failed: {(stderr or '').strip()}")
    def record(self, output: str | Path, seconds: float) -> AudioStats:
        if not 0.2 <= seconds <= 300.0:
            raise ValueError("recording duration must be between 0.2 and 300 seconds")
        with self.capture(output):
            time.sleep(seconds)
        return require_audible_wav(output)


def playback_command(sink: str | None) -> list[str]:
    # Keep the device's master level; generic paplay clients may have saved a zero stream level.
    command = [_require_command("paplay"), "--client-name=Exercise Coach", "--stream-name=Coach speech",
               "--property=application.id=exercise-agent.voice", "--volume=65536"]
    if sink:
        command.append(f"--device={sink}")
    return command


def play_audio(path: str | Path, *, sink: str | None = None) -> None:
    audio_path = Path(path).expanduser().resolve()
    if not audio_path.is_file():
        raise AudioError(f"audio file does not exist: {audio_path}")
    command = [*playback_command(sink), str(audio_path)]
    try:
        subprocess.run(command, check=True, timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise AudioError("audio playback timed out") from exc
    except subprocess.CalledProcessError as exc:
        raise AudioError(f"audio playback failed with exit code {exc.returncode}") from exc


def available_audio_devices() -> tuple[list[str], list[str]]:
    pactl = _require_command("pactl")

    def names(kind: str) -> list[str]:
        try:
            result = subprocess.run(
                [pactl, "list", "short", kind],
                check=True,
                text=True,
                capture_output=True,
                timeout=5,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise AudioError(f"could not list audio {kind}") from exc
        return [row.split("\t")[1] for row in result.stdout.splitlines() if "\t" in row]

    sources = [name for name in names("sources") if not name.endswith(".monitor")]
    return sources, names("sinks")


def atomic_replace(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(source, destination)
