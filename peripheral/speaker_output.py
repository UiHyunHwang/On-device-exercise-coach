#!/usr/bin/env python3
"""RUBIK Pi 3 speaker tests and future PCM audio output.

Hardware path
-------------
Current LM386-only wiring supports a GPIO square-wave beep test:
  physical pin 40 (GPIO104) -> preferably 10 kohm series resistor -> LM386 IN
  physical pin 4 (5 V)      -> LM386 VCC
  physical pin 9 (GND)      -> LM386 GND
  LM386 SPK+/-               -> speaker

This test produces a buzzy square wave only. It cannot reproduce WAV or TTS
audio. Proper PCM/TTS output requires the following DAC path:
  RUBIK Pi I2S header -> PCM5102A DAC -> LM386 module -> speaker

Non-overlapping 40-pin header wiring:
  PCM5102 BCK     -> physical pin 12 (I2S1_CLK)
  PCM5102 LCK     -> physical pin 35 (I2S1_WS)
  PCM5102 DIN     -> physical pin 40 (I2S1_DOUT)
  PCM5102 SCK     -> physical pin 7 (I2S1_MCLK), only if the module requires it
  PCM5102 VCC     -> physical pin 17 (3.3 V)
  PCM5102 GND     -> physical pin 39 (GND)
  PCM5102 LOUT    -> LM386 IN / IN+
  LM386 VCC / V+ -> physical pin 4 (5 V)
  LM386 GND / V- -> physical pin 9 (GND)
  LM386 SPK+/-    -> speaker terminals

If the LCD LED currently occupies pin 4, power LCD VCC and LED from pin 2
through one breadboard 5 V rail, then reserve pin 4 for the amplifier. This
keeps the 3.5 mm connector free for a microphone.

Pin 40 is temporarily switched from its I2S alternate function to GPIO104 by
the square-wave test. Do not use this direct GPIO path for PCM/TTS playback.
Follow the actual module terminal labels.

The public functions ``play_wav`` and ``play_pcm_s16le`` are intended for later
TTS integration. PCM input is signed 16-bit little-endian data.
"""

from __future__ import annotations

import argparse
import math
import shutil
import struct
import subprocess
import tempfile
import time
import wave
from pathlib import Path


I2S_SINK_KEYWORDS = ("pcm5102", "i2s", "mi2s")
GPIO_CHIP = "gpiochip4"
GPIO_LINE = 104  # RUBIK Pi physical pin 40


class AudioOutputError(RuntimeError):
    """Raised when the analog output cannot be selected or played."""


def play_gpio_square_tone(
    *,
    frequency_hz: float = 440.0,
    duration_seconds: float = 0.4,
    duty_cycle: float = 0.25,
) -> None:
    """Toggle physical pin 40 for a short LM386-only wiring test."""
    if not 20.0 <= frequency_hz <= 2_000.0:
        raise ValueError("GPIO test frequency must be between 20 and 2000 Hz")
    if not 0.05 <= duration_seconds <= 2.0:
        raise ValueError("GPIO test duration must be between 0.05 and 2 seconds")
    if not 0.05 <= duty_cycle <= 0.5:
        raise ValueError("GPIO duty cycle must be between 0.05 and 0.5")

    try:
        import gpiod
    except ImportError as exc:
        raise AudioOutputError("python3-libgpiod is not installed") from exc

    chip = gpiod.Chip(GPIO_CHIP)
    line = chip.get_line(GPIO_LINE)
    requested = False
    try:
        line.request(
            consumer="lm386-square-tone",
            type=gpiod.LINE_REQ_DIR_OUT,
            default_vals=[0],
        )
        requested = True
        period = 1.0 / frequency_hz
        high_time = period * duty_cycle
        low_time = period - high_time
        deadline = time.perf_counter() + duration_seconds
        while time.perf_counter() < deadline:
            line.set_value(1)
            time.sleep(high_time)
            line.set_value(0)
            time.sleep(low_time)
    except OSError as exc:
        raise AudioOutputError(
            f"cannot control physical pin 40 ({GPIO_CHIP} line {GPIO_LINE}): {exc}"
        ) from exc
    finally:
        if requested:
            line.set_value(0)
            line.release()
        chip.close()


def _run(command: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            check=True,
            text=True,
            capture_output=capture,
        )
    except FileNotFoundError as exc:
        raise AudioOutputError(f"required command not found: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise AudioOutputError(f"command failed: {' '.join(command)}: {detail}") from exc


def list_sinks() -> list[tuple[str, str]]:
    """Return available PulseAudio/PipeWire sink names and states."""
    result = _run(["pactl", "list", "short", "sinks"], capture=True)
    sinks: list[tuple[str, str]] = []
    for row in result.stdout.splitlines():
        fields = row.split("\t")
        if len(fields) >= 5:
            sinks.append((fields[1], fields[4]))
    return sinks


def find_i2s_sink() -> str:
    """Locate an external I2S DAC sink without falling back to headphones."""
    sinks = list_sinks()
    for name, _state in sinks:
        lowered = name.lower()
        if any(keyword in lowered for keyword in I2S_SINK_KEYWORDS):
            return name
    available = ", ".join(name for name, _state in sinks) or "none"
    raise AudioOutputError(
        "external I2S DAC sink not found; enable the PCM5102A sound card first; "
        f"available sinks: {available}"
    )


def play_wav(path: str | Path, *, sink: str | None = None) -> None:
    """Play a WAV/audio file through the external I2S DAC."""
    audio_path = Path(path).expanduser().resolve()
    if not audio_path.is_file():
        raise AudioOutputError(f"audio file not found: {audio_path}")
    if shutil.which("paplay") is None:
        raise AudioOutputError("paplay is not installed")
    selected_sink = sink or find_i2s_sink()
    _run(["paplay", f"--device={selected_sink}", str(audio_path)])


def play_pcm_s16le(
    pcm: bytes,
    *,
    sample_rate: int = 24_000,
    channels: int = 1,
    sink: str | None = None,
) -> None:
    """Play TTS-style signed 16-bit little-endian PCM bytes."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if channels not in (1, 2):
        raise ValueError("channels must be 1 or 2")
    frame_size = channels * 2
    if not pcm or len(pcm) % frame_size:
        raise ValueError("PCM length must contain complete non-empty 16-bit frames")

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="rubikpi-tts-", suffix=".wav", delete=False) as output:
            temporary_path = Path(output.name)
        with wave.open(str(temporary_path), "wb") as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm)
        play_wav(temporary_path, sink=sink)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def make_tone_pcm(
    *,
    frequency_hz: float = 440.0,
    duration_seconds: float = 1.0,
    sample_rate: int = 48_000,
    amplitude: float = 0.08,
) -> bytes:
    """Create a quiet mono sine wave for initial wiring tests."""
    if not 20.0 <= frequency_hz <= 20_000.0:
        raise ValueError("frequency_hz must be between 20 and 20000")
    if not 0.05 <= duration_seconds <= 10.0:
        raise ValueError("duration_seconds must be between 0.05 and 10")
    if not 0.0 < amplitude <= 0.25:
        raise ValueError("amplitude must be greater than 0 and at most 0.25")

    frame_count = int(sample_rate * duration_seconds)
    peak = int(32767 * amplitude)
    samples = bytearray(frame_count * 2)
    for index in range(frame_count):
        value = int(peak * math.sin(2.0 * math.pi * frequency_hz * index / sample_rate))
        struct.pack_into("<h", samples, index * 2, value)
    return bytes(samples)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--file", type=Path, help="play a WAV/audio file")
    action.add_argument("--list-sinks", action="store_true", help="show available audio outputs")
    action.add_argument(
        "--gpio-square",
        action="store_true",
        help="play a short square-wave beep on physical pin 40",
    )
    parser.add_argument("--frequency", type=float, default=440.0, help="test-tone frequency in Hz")
    parser.add_argument("--duration", type=float, default=1.0, help="test-tone duration in seconds")
    parser.add_argument("--amplitude", type=float, default=0.08, help="test-tone amplitude, max 0.25")
    parser.add_argument("--sink", help="override the detected I2S DAC sink")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.list_sinks:
            for name, state in list_sinks():
                marker = " (I2S candidate)" if any(
                    keyword in name.lower() for keyword in I2S_SINK_KEYWORDS
                ) else ""
                print(f"{name}\t{state}{marker}")
            return 0

        if args.gpio_square:
            play_gpio_square_tone(
                frequency_hz=args.frequency,
                duration_seconds=args.duration,
            )
            print(
                f"Played {args.frequency:g} Hz GPIO square-wave tone for "
                f"{args.duration:g} s on physical pin 40"
            )
            return 0

        if args.file:
            play_wav(args.file, sink=args.sink)
            print(f"Played {args.file} through the external I2S DAC")
            return 0

        tone = make_tone_pcm(
            frequency_hz=args.frequency,
            duration_seconds=args.duration,
            amplitude=args.amplitude,
        )
        play_pcm_s16le(tone, sample_rate=48_000, channels=1, sink=args.sink)
        print(
            f"Played {args.frequency:g} Hz test tone for {args.duration:g} s "
            f"at amplitude {args.amplitude:g}"
        )
        return 0
    except (AudioOutputError, ValueError) as exc:
        print(f"Audio output error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
