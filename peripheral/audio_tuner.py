#!/usr/bin/env python3
"""Interactive CLI microphone/DSP/Bluetooth audio tuner for RUBIK Pi 3.

This tool records the 3.5 mm headset microphone, keeps the untouched input
WAV, applies adjustable voice processing, shows terminal waveforms and level
statistics, and plays either file through the selected sink (normally a
Bluetooth speaker).

Run interactively:

    python3 audio_tuner.py

Useful first commands:

    status
    preset voice
    test 6
    set gate_threshold_db -45
    set highpass_hz 120
    process
    wave both
    compare
"""

from __future__ import annotations

import argparse
import cmd
import dataclasses
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent
WORK_DIR = BASE_DIR / "audio_workspace"
INPUT_WAV = WORK_DIR / "input.wav"
OUTPUT_WAV = WORK_DIR / "output.wav"
NOISE_WAV = WORK_DIR / "noise.wav"
CONFIG_PATH = WORK_DIR / "audio_tuner.json"

DEFAULT_SOURCE = "alsa_input.platform-sound.HiFi__hw_qcs6490rubikpi3_2__source"
DEFAULT_SINK = "bluez_output.BF_96_43_96_B0_9F.1"
SAMPLE_RATE = 48_000


class AudioTunerError(RuntimeError):
    pass


@dataclasses.dataclass
class Settings:
    # Device routing and hardware capture controls.
    source: str = DEFAULT_SOURCE
    sink: str = DEFAULT_SINK
    adc: int = 176
    boost: bool = True
    source_volume: int = 100
    sink_volume: int = 30

    # Digital processing.
    input_gain_db: float = 0.0
    highpass_hz: float = 100.0
    lowpass_hz: float = 8_000.0
    filter_order: int = 2

    gate_enabled: bool = True
    gate_threshold_db: float = -48.0
    gate_floor_db: float = -60.0
    gate_attack_ms: float = 5.0
    gate_release_ms: float = 150.0

    comp_enabled: bool = True
    comp_threshold_db: float = -18.0
    comp_ratio: float = 3.0
    comp_attack_ms: float = 10.0
    comp_release_ms: float = 120.0
    makeup_db: float = 2.0

    output_gain_db: float = -3.0
    limiter_db: float = -1.0


SPECS: dict[str, tuple[str, float | None, float | None]] = {
    "source": ("str", None, None),
    "sink": ("str", None, None),
    "adc": ("int", 0, 192),
    "boost": ("bool", None, None),
    "source_volume": ("int", 0, 150),
    "sink_volume": ("int", 0, 100),
    "input_gain_db": ("float", -60, 40),
    "highpass_hz": ("float", 0, 10_000),
    "lowpass_hz": ("float", 0, 23_000),
    "filter_order": ("int", 1, 4),
    "gate_enabled": ("bool", None, None),
    "gate_threshold_db": ("float", -100, 0),
    "gate_floor_db": ("float", -100, 0),
    "gate_attack_ms": ("float", 0.1, 1_000),
    "gate_release_ms": ("float", 1, 5_000),
    "comp_enabled": ("bool", None, None),
    "comp_threshold_db": ("float", -80, 0),
    "comp_ratio": ("float", 1, 30),
    "comp_attack_ms": ("float", 0.1, 1_000),
    "comp_release_ms": ("float", 1, 5_000),
    "makeup_db": ("float", -20, 30),
    "output_gain_db": ("float", -60, 30),
    "limiter_db": ("float", -20, 0),
}


def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, check=check, text=True, capture_output=True)
    except FileNotFoundError as exc:
        raise AudioTunerError(f"required command not found: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise AudioTunerError(f"command failed: {' '.join(command)}: {detail}") from exc


def db_to_gain(db: float) -> float:
    return 10.0 ** (db / 20.0)


def gain_to_db(value: float) -> float:
    return 20.0 * math.log10(max(float(value), 1.0e-12))


def parse_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"1", "on", "true", "yes", "y"}:
        return True
    if lowered in {"0", "off", "false", "no", "n"}:
        return False
    raise ValueError("expected on/off, true/false, or 1/0")


def load_settings() -> Settings:
    if not CONFIG_PATH.is_file():
        return Settings()
    try:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        valid = {field.name for field in dataclasses.fields(Settings)}
        return Settings(**{key: value for key, value in raw.items() if key in valid})
    except (OSError, ValueError, TypeError) as exc:
        print(f"Warning: ignoring invalid config {CONFIG_PATH}: {exc}")
        return Settings()


def save_settings(settings: Settings) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(
        json.dumps(dataclasses.asdict(settings), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    if not path.is_file():
        raise AudioTunerError(f"WAV file does not exist: {path}")
    try:
        with wave.open(str(path), "rb") as wav_file:
            channels = wav_file.getnchannels()
            width = wav_file.getsampwidth()
            rate = wav_file.getframerate()
            frames = wav_file.readframes(wav_file.getnframes())
    except (wave.Error, OSError) as exc:
        raise AudioTunerError(f"cannot read WAV {path}: {exc}") from exc
    if width != 2:
        raise AudioTunerError(f"only signed 16-bit WAV is supported; got {width * 8}-bit")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if samples.size == 0:
        raise AudioTunerError(f"WAV is empty: {path}")
    return samples, rate


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes(pcm.tobytes())


def one_pole_highpass(samples: np.ndarray, rate: int, cutoff: float) -> np.ndarray:
    if cutoff <= 0:
        return samples.copy()
    rc = 1.0 / (2.0 * math.pi * cutoff)
    dt = 1.0 / rate
    alpha = rc / (rc + dt)
    output = np.empty_like(samples)
    previous_input = float(samples[0])
    previous_output = 0.0
    for index, current in enumerate(samples):
        value = alpha * (previous_output + float(current) - previous_input)
        output[index] = value
        previous_input = float(current)
        previous_output = value
    return output


def one_pole_lowpass(samples: np.ndarray, rate: int, cutoff: float) -> np.ndarray:
    if cutoff <= 0 or cutoff >= rate / 2:
        return samples.copy()
    rc = 1.0 / (2.0 * math.pi * cutoff)
    dt = 1.0 / rate
    alpha = dt / (rc + dt)
    output = np.empty_like(samples)
    previous = float(samples[0])
    for index, current in enumerate(samples):
        previous += alpha * (float(current) - previous)
        output[index] = previous
    return output


def apply_gate(samples: np.ndarray, rate: int, settings: Settings) -> np.ndarray:
    if not settings.gate_enabled:
        return samples.copy()
    threshold = db_to_gain(settings.gate_threshold_db)
    floor = db_to_gain(settings.gate_floor_db)
    attack = math.exp(-1.0 / (rate * settings.gate_attack_ms / 1000.0))
    release = math.exp(-1.0 / (rate * settings.gate_release_ms / 1000.0))
    output = np.empty_like(samples)
    envelope = 0.0
    gate_gain = floor
    for index, sample in enumerate(samples):
        magnitude = abs(float(sample))
        coefficient = attack if magnitude > envelope else release
        envelope = coefficient * envelope + (1.0 - coefficient) * magnitude
        target = 1.0 if envelope >= threshold else floor
        gain_coefficient = attack if target > gate_gain else release
        gate_gain = gain_coefficient * gate_gain + (1.0 - gain_coefficient) * target
        output[index] = float(sample) * gate_gain
    return output


def apply_compressor(samples: np.ndarray, rate: int, settings: Settings) -> np.ndarray:
    if not settings.comp_enabled:
        return samples.copy()
    attack = math.exp(-1.0 / (rate * settings.comp_attack_ms / 1000.0))
    release = math.exp(-1.0 / (rate * settings.comp_release_ms / 1000.0))
    output = np.empty_like(samples)
    envelope = 0.0
    smoothed_gain = 1.0
    for index, sample in enumerate(samples):
        magnitude = abs(float(sample))
        coefficient = attack if magnitude > envelope else release
        envelope = coefficient * envelope + (1.0 - coefficient) * magnitude
        level_db = gain_to_db(envelope)
        if level_db > settings.comp_threshold_db:
            compressed_db = settings.comp_threshold_db + (
                level_db - settings.comp_threshold_db
            ) / settings.comp_ratio
            target_gain = db_to_gain(compressed_db - level_db)
        else:
            target_gain = 1.0
        gain_coefficient = attack if target_gain < smoothed_gain else release
        smoothed_gain = (
            gain_coefficient * smoothed_gain + (1.0 - gain_coefficient) * target_gain
        )
        output[index] = float(sample) * smoothed_gain
    return output


def process_samples(samples: np.ndarray, rate: int, settings: Settings) -> np.ndarray:
    output = samples.astype(np.float64, copy=True) * db_to_gain(settings.input_gain_db)
    for _ in range(settings.filter_order):
        output = one_pole_highpass(output, rate, settings.highpass_hz)
    for _ in range(settings.filter_order):
        output = one_pole_lowpass(output, rate, settings.lowpass_hz)
    output = apply_gate(output, rate, settings)
    output = apply_compressor(output, rate, settings)
    output *= db_to_gain(settings.makeup_db + settings.output_gain_db)

    ceiling = db_to_gain(settings.limiter_db)
    peak = float(np.max(np.abs(output)))
    if peak > ceiling:
        output *= ceiling / peak
    return np.clip(output, -1.0, 1.0)


def block_levels(samples: np.ndarray, rate: int, block_ms: float = 50.0) -> np.ndarray:
    block = max(1, round(rate * block_ms / 1000.0))
    usable = samples[: samples.size - samples.size % block]
    if usable.size == 0:
        usable = samples
        block = samples.size
    frames = usable.reshape(-1, block)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1.0e-12))


def metrics(samples: np.ndarray, rate: int) -> dict[str, float]:
    absolute = np.abs(samples)
    rms = math.sqrt(float(np.mean(samples * samples)))
    peak = float(np.max(absolute))
    levels = block_levels(samples, rate)
    return {
        "duration": samples.size / rate,
        "peak_db": gain_to_db(peak),
        "rms_db": gain_to_db(rms),
        "dc": float(np.mean(samples)),
        "clipped_pct": float(np.mean(absolute >= 0.9999) * 100.0),
        "noise_p10_db": float(np.percentile(levels, 10)),
        "noise_p50_db": float(np.percentile(levels, 50)),
        "active_p90_db": float(np.percentile(levels, 90)),
        "crest_db": gain_to_db(peak / max(rms, 1.0e-12)),
    }


def print_metrics(label: str, samples: np.ndarray, rate: int) -> None:
    data = metrics(samples, rate)
    print(
        f"{label}: {data['duration']:.2f}s  peak={data['peak_db']:.1f} dBFS  "
        f"RMS={data['rms_db']:.1f} dBFS  clipped={data['clipped_pct']:.3f}%"
    )
    print(
        f"  block levels: p10={data['noise_p10_db']:.1f}  "
        f"median={data['noise_p50_db']:.1f}  p90={data['active_p90_db']:.1f} dBFS  "
        f"crest={data['crest_db']:.1f} dB  DC={data['dc']:+.5f}"
    )


def waveform(samples: np.ndarray, *, width: int, height: int = 17) -> str:
    width = max(30, width)
    height = max(9, height | 1)
    edges = np.linspace(0, samples.size, width + 1, dtype=int)
    minima = np.zeros(width)
    maxima = np.zeros(width)
    for column in range(width):
        section = samples[edges[column] : edges[column + 1]]
        if section.size:
            minima[column] = float(np.min(section))
            maxima[column] = float(np.max(section))
    scale = max(float(np.max(np.abs(minima))), float(np.max(np.abs(maxima))), 1.0e-9)
    minima /= scale
    maxima /= scale
    center = height // 2
    canvas = [[" " for _ in range(width)] for _ in range(height)]
    for column in range(width):
        top = int(round(center - maxima[column] * center))
        bottom = int(round(center - minima[column] * center))
        top = max(0, min(height - 1, top))
        bottom = max(0, min(height - 1, bottom))
        if top > bottom:
            top, bottom = bottom, top
        for row in range(top, bottom + 1):
            canvas[row][column] = "│"
        canvas[top][column] = "┬" if top != bottom else "•"
        canvas[bottom][column] = "┴" if top != bottom else "•"
    for column in range(width):
        if canvas[center][column] == " ":
            canvas[center][column] = "─"
    lines = [f"normalized display scale: ±{scale:.4f} ({gain_to_db(scale):.1f} dBFS)"]
    lines.extend("".join(row) for row in canvas)
    return "\n".join(lines)


def spectrum_bands(samples: np.ndarray, rate: int) -> list[tuple[str, float]]:
    if samples.size < 256:
        return []
    length = min(samples.size, 131_072)
    # Analyze the loudest contiguous region rather than startup silence.
    if samples.size > length:
        block = length
        step = max(1, block // 4)
        starts = range(0, samples.size - block + 1, step)
        start = max(starts, key=lambda pos: float(np.mean(samples[pos : pos + block] ** 2)))
        selected = samples[start : start + block]
    else:
        selected = samples
    windowed = selected * np.hanning(selected.size)
    power = np.abs(np.fft.rfft(windowed)) ** 2
    frequencies = np.fft.rfftfreq(selected.size, 1.0 / rate)
    ranges = [
        ("20-60", 20, 60),
        ("60-100", 60, 100),
        ("100-200", 100, 200),
        ("200-400", 200, 400),
        ("400-800", 400, 800),
        ("0.8-1.5k", 800, 1_500),
        ("1.5-3k", 1_500, 3_000),
        ("3-5k", 3_000, 5_000),
        ("5-8k", 5_000, 8_000),
        ("8-12k", 8_000, 12_000),
        ("12-16k", 12_000, 16_000),
        ("16-24k", 16_000, min(24_000, rate / 2)),
    ]
    total = max(float(np.sum(power[1:])), 1.0e-24)
    result = []
    for label, low, high in ranges:
        mask = (frequencies >= low) & (frequencies < high)
        fraction = float(np.sum(power[mask])) / total
        result.append((label, 10.0 * math.log10(max(fraction, 1.0e-12))))
    return result


def print_spectrum(label: str, samples: np.ndarray, rate: int) -> None:
    bands = spectrum_bands(samples, rate)
    print(f"{label} spectrum (band energy relative to total):")
    for name, db in bands:
        count = max(0, min(40, round((db + 60.0) / 1.5)))
        print(f"  {name:>8} Hz {db:7.1f} dB  {'█' * count}")


def record_to(path: Path, seconds: float, source: str) -> None:
    if not 1.0 <= seconds <= 120.0:
        raise AudioTunerError("recording duration must be between 1 and 120 seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    command = [
        "parecord",
        f"--device={source}",
        "--file-format=wav",
        "--format=s16le",
        f"--rate={SAMPLE_RATE}",
        "--channels=1",
        "--latency-msec=20",
        "--process-time-msec=20",
        "--client-name=rubikpi-audio-tuner",
        str(path),
    ]
    try:
        process = subprocess.Popen(
            command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
        )
    except FileNotFoundError as exc:
        raise AudioTunerError("parecord is not installed") from exc
    try:
        time.sleep(seconds)
        process.send_signal(signal.SIGINT)
        _, stderr = process.communicate(timeout=5)
    except Exception:
        process.kill()
        process.wait()
        raise
    if process.returncode not in (0, -signal.SIGINT):
        raise AudioTunerError(f"recording failed: {(stderr or '').strip()}")
    if not path.is_file() or path.stat().st_size <= 44:
        raise AudioTunerError("recording produced no audio samples")


def current_amixer_value(numid: int) -> str:
    result = run(["amixer", "-c", "0", "cget", f"numid={numid}"])
    matches = re.findall(r": values=([^\n]+)", result.stdout)
    return matches[-1].strip() if matches else "unknown"


class AudioTuner(cmd.Cmd):
    prompt = "audio> "
    intro = (
        "RUBIK Pi audio tuner. Type 'help' for commands.\n"
        "Start with: status, preset voice, test 6"
    )

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__()
        self.settings = settings or load_settings()
        WORK_DIR.mkdir(parents=True, exist_ok=True)

    def _guard(self, function, *args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (AudioTunerError, OSError, ValueError) as exc:
            print(f"ERROR: {exc}")
            return None

    def _apply_hardware(self) -> None:
        run(["amixer", "-c", "0", "cset", "numid=14", str(self.settings.adc)])
        run(
            [
                "amixer",
                "-c",
                "0",
                "cset",
                "numid=13",
                "on" if self.settings.boost else "off",
            ]
        )
        run(["pactl", "set-default-source", self.settings.source], check=False)
        run(
            [
                "pactl",
                "set-source-volume",
                self.settings.source,
                f"{self.settings.source_volume}%",
            ]
        )

    def _resolve_sink(self) -> str:
        result = run(["pactl", "list", "short", "sinks"])
        sinks = [row.split("\t")[1] for row in result.stdout.splitlines() if "\t" in row]
        if self.settings.sink in sinks:
            return self.settings.sink
        bluetooth = next((name for name in sinks if name.startswith("bluez_output.")), None)
        if bluetooth:
            print(f"Using detected Bluetooth sink: {bluetooth}")
            self.settings.sink = bluetooth
            save_settings(self.settings)
            return bluetooth
        raise AudioTunerError(
            f"configured sink is unavailable: {self.settings.sink}; run 'devices'"
        )

    def _set_sink(self) -> str:
        sink = self._resolve_sink()
        run(["pactl", "set-default-sink", sink])
        run(["pactl", "set-sink-volume", sink, f"{self.settings.sink_volume}%"])
        return sink

    def _process(self) -> None:
        samples, rate = read_wav(INPUT_WAV)
        output = process_samples(samples, rate, self.settings)
        write_wav(OUTPUT_WAV, output, rate)
        print_metrics("INPUT ", samples, rate)
        print_metrics("OUTPUT", output, rate)
        print(f"saved: {OUTPUT_WAV}")

    def _record(self, seconds: float) -> bool:
        self._apply_hardware()
        print(
            f"Recording {seconds:.1f}s: speak normally. "
            f"ADC={self.settings.adc}, boost={self.settings.boost}"
        )
        record_to(INPUT_WAV, seconds, self.settings.source)
        print(f"saved untouched input: {INPUT_WAV}")
        self._process()
        return True

    def _select(self, target: str) -> list[tuple[str, Path]]:
        target = target.strip().lower() or "both"
        if target in {"in", "input", "raw"}:
            return [("INPUT", INPUT_WAV)]
        if target in {"out", "output", "processed"}:
            return [("OUTPUT", OUTPUT_WAV)]
        if target == "both":
            return [("INPUT", INPUT_WAV), ("OUTPUT", OUTPUT_WAV)]
        raise AudioTunerError("target must be input, output, or both")

    def do_status(self, arg: str) -> None:
        """status: show devices, jack state, hardware gain, and files."""
        def action():
            sources = run(["pactl", "list", "short", "sources"]).stdout
            sinks = run(["pactl", "list", "short", "sinks"]).stdout
            source_ok = self.settings.source in sources
            sink_ok = self.settings.sink in sinks
            source_details = run(["pactl", "list", "sources"]).stdout
            source_block = next(
                (block for block in source_details.split("Source #") if self.settings.source in block),
                "",
            )
            jack = "not available" if "[In] Mic:" in source_block and "not available" in source_block else "available/unknown"
            print(f"source: {self.settings.source} ({'OK' if source_ok else 'MISSING'})")
            print(f"headset mic port: {jack}")
            print(f"sink:   {self.settings.sink} ({'OK' if sink_ok else 'MISSING'})")
            print(f"hardware ADC: {current_amixer_value(14)} / 192")
            print(f"mic boost:    {current_amixer_value(13)}")
            source_volume = run(
                ["pactl", "get-source-volume", self.settings.source]
            ).stdout.strip()
            print(f"source volume: {source_volume}")
            print(
                f"configured ADC={self.settings.adc}, boost={self.settings.boost}, "
                f"source_volume={self.settings.source_volume}%"
            )
            print(f"input WAV:  {INPUT_WAV if INPUT_WAV.exists() else 'none'}")
            print(f"output WAV: {OUTPUT_WAV if OUTPUT_WAV.exists() else 'none'}")
        self._guard(action)

    def do_devices(self, arg: str) -> None:
        """devices: list PipeWire/PulseAudio input and output names."""
        def action():
            print("Sources:")
            print(run(["pactl", "list", "short", "sources"]).stdout.rstrip())
            print("\nSinks:")
            print(run(["pactl", "list", "short", "sinks"]).stdout.rstrip())
        self._guard(action)

    def do_get(self, arg: str) -> None:
        """get [name]: print one setting or all settings."""
        name = arg.strip()
        values = dataclasses.asdict(self.settings)
        if name:
            if name not in values:
                print(f"Unknown setting: {name}")
                return
            print(f"{name} = {values[name]}")
            return
        for key, value in values.items():
            print(f"{key:22} = {value}")

    def do_set(self, arg: str) -> None:
        """set NAME VALUE: change and persist any setting shown by 'get'."""
        try:
            parts = shlex.split(arg)
            if len(parts) < 2:
                raise ValueError("usage: set NAME VALUE")
            name = parts[0]
            value_text = " ".join(parts[1:])
            if name not in SPECS:
                raise ValueError(f"unknown setting: {name}; run 'get'")
            kind, minimum, maximum = SPECS[name]
            if kind == "bool":
                value = parse_bool(value_text)
            elif kind == "int":
                value = int(value_text)
            elif kind == "float":
                value = float(value_text)
            else:
                value = value_text
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if minimum is not None and value < minimum:
                    raise ValueError(f"{name} must be >= {minimum}")
                if maximum is not None and value > maximum:
                    raise ValueError(f"{name} must be <= {maximum}")
            previous = getattr(self.settings, name)
            setattr(self.settings, name, value)
            try:
                if (
                    self.settings.lowpass_hz
                    and self.settings.highpass_hz
                    and self.settings.highpass_hz >= self.settings.lowpass_hz
                ):
                    raise ValueError("highpass_hz must be lower than lowpass_hz")
            except ValueError:
                setattr(self.settings, name, previous)
                raise
            save_settings(self.settings)
            print(f"{name} = {getattr(self.settings, name)}")
            if name in {"adc", "boost", "source_volume"}:
                self._apply_hardware()
            elif name == "sink_volume":
                self._set_sink()
        except (AudioTunerError, OSError, ValueError) as exc:
            print(f"ERROR: {exc}")

    def complete_set(self, text, line, begidx, endidx):
        prefix = line[:begidx].split()
        if len(prefix) <= 1:
            return [name for name in SPECS if name.startswith(text)]
        return []

    def do_preset(self, arg: str) -> None:
        """preset raw|voice|low_noise: load a starting configuration."""
        name = arg.strip().lower()
        if name == "raw":
            self.settings = Settings(
                source=self.settings.source,
                sink=self.settings.sink,
                adc=192,
                boost=False,
                source_volume=100,
                sink_volume=self.settings.sink_volume,
                highpass_hz=0,
                lowpass_hz=0,
                filter_order=1,
                gate_enabled=False,
                comp_enabled=False,
                makeup_db=0,
                output_gain_db=0,
            )
        elif name == "voice":
            self.settings = Settings(
                source=self.settings.source,
                sink=self.settings.sink,
                sink_volume=self.settings.sink_volume,
            )
        elif name == "low_noise":
            self.settings = Settings(
                source=self.settings.source,
                sink=self.settings.sink,
                adc=192,
                boost=False,
                source_volume=100,
                sink_volume=self.settings.sink_volume,
                highpass_hz=120,
                lowpass_hz=6_500,
                filter_order=2,
                gate_threshold_db=-52,
                gate_floor_db=-80,
                comp_threshold_db=-24,
                comp_ratio=2.0,
                makeup_db=3,
                output_gain_db=-3,
            )
        else:
            print("usage: preset raw|voice|low_noise")
            return
        save_settings(self.settings)
        self._guard(self._apply_hardware)
        print(f"preset loaded: {name}")
        self.do_get("")

    def do_apply(self, arg: str) -> None:
        """apply: apply configured ADC, boost, sink, and sink volume."""
        def action():
            self._apply_hardware()
            sink = self._set_sink()
            print(
                f"applied: ADC={self.settings.adc}, boost={self.settings.boost}, "
                f"source_volume={self.settings.source_volume}%, sink={sink}, "
                f"sink_volume={self.settings.sink_volume}%"
            )
        self._guard(action)

    def do_record(self, arg: str) -> None:
        """record [SECONDS]: record raw mic audio and automatically process it."""
        def action():
            seconds = float(arg.strip() or "6")
            return self._record(seconds)
        self._guard(action)

    def do_process(self, arg: str) -> None:
        """process: reprocess the existing input.wav using current settings."""
        self._guard(self._process)

    def do_analyze(self, arg: str) -> None:
        """analyze [input|output|both]: show levels, noise estimates, and clipping."""
        def action():
            for label, path in self._select(arg):
                samples, rate = read_wav(path)
                print_metrics(label, samples, rate)
        self._guard(action)

    def do_wave(self, arg: str) -> None:
        """wave [input|output|both]: draw normalized terminal waveforms."""
        def action():
            width = max(40, min(160, shutil.get_terminal_size((110, 24)).columns - 2))
            for label, path in self._select(arg):
                samples, rate = read_wav(path)
                print(f"\n{label} waveform — {path.name}")
                print(waveform(samples, width=width))
                print_metrics(label, samples, rate)
        self._guard(action)

    def do_spectrum(self, arg: str) -> None:
        """spectrum [input|output|both]: show terminal frequency-band energy."""
        def action():
            for label, path in self._select(arg):
                samples, rate = read_wav(path)
                print_spectrum(label, samples, rate)
        self._guard(action)

    def do_play(self, arg: str) -> None:
        """play [input|output]: play a WAV through the configured sink."""
        def action():
            target = arg.strip().lower() or "output"
            choices = self._select(target)
            if len(choices) != 1:
                raise AudioTunerError("play target must be input or output")
            label, path = choices[0]
            if not path.exists():
                raise AudioTunerError(f"file does not exist: {path}")
            sink = self._set_sink()
            print(f"Playing {label} through {sink} at {self.settings.sink_volume}%...")
            run(["paplay", f"--device={sink}", str(path)])
        self._guard(action)

    def do_compare(self, arg: str) -> None:
        """compare: play untouched input, then processed output."""
        def action():
            sink = self._set_sink()
            for label, path in (("INPUT", INPUT_WAV), ("OUTPUT", OUTPUT_WAV)):
                if not path.exists():
                    raise AudioTunerError(f"file does not exist: {path}")
                print(f"Playing {label}...")
                run(["paplay", f"--device={sink}", str(path)])
                time.sleep(0.5)
        self._guard(action)

    def do_calibrate(self, arg: str) -> None:
        """calibrate [SECONDS]: record silence and set gate threshold above noise."""
        def action():
            seconds = float(arg.strip() or "4")
            self._apply_hardware()
            print(f"Stay silent for {seconds:.1f}s while ambient noise is measured...")
            record_to(NOISE_WAV, seconds, self.settings.source)
            samples, rate = read_wav(NOISE_WAV)
            data = metrics(samples, rate)
            threshold = min(-8.0, max(-90.0, data["active_p90_db"] + 6.0))
            self.settings.gate_enabled = True
            self.settings.gate_threshold_db = round(threshold, 1)
            save_settings(self.settings)
            print_metrics("NOISE", samples, rate)
            print(
                f"gate_threshold_db set to {self.settings.gate_threshold_db:.1f} dBFS "
                "(noise p90 + 6 dB)"
            )
        self._guard(action)

    def do_test(self, arg: str) -> None:
        """test [SECONDS]: record, process, show both waveforms, then play output."""
        try:
            seconds = float(arg.strip() or "6")
        except ValueError as exc:
            print(f"ERROR: {exc}")
            return
        if self._guard(self._record, seconds):
            self.do_wave("both")
            self.do_play("output")

    def do_save(self, arg: str) -> None:
        """save: write current settings to audio_tuner.json."""
        def action():
            save_settings(self.settings)
            print(f"saved: {CONFIG_PATH}")
        self._guard(action)

    def do_reload(self, arg: str) -> None:
        """reload: reload settings from audio_tuner.json."""
        self.settings = load_settings()
        print(f"reloaded: {CONFIG_PATH}")
        self.do_get("")

    def do_paths(self, arg: str) -> None:
        """paths: print config and WAV file locations."""
        print(f"config: {CONFIG_PATH}")
        print(f"input:  {INPUT_WAV}")
        print(f"output: {OUTPUT_WAV}")
        print(f"noise:  {NOISE_WAV}")

    def do_quit(self, arg: str) -> bool:
        """quit: exit the tuner."""
        return True

    do_exit = do_quit

    def do_EOF(self, arg: str) -> bool:
        print()
        return True

    def emptyline(self) -> None:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--command",
        "-c",
        action="append",
        default=[],
        help="run one tuner command; repeat for a batch",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tuner = AudioTuner()
    if args.command:
        for command in args.command:
            if tuner.onecmd(command):
                break
        return 0
    try:
        tuner.cmdloop()
    except KeyboardInterrupt:
        print("\nInterrupted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
