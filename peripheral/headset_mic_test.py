#!/usr/bin/env python3
"""Detect and test the RUBIK Pi 3 3.5 mm headset microphone."""

from __future__ import annotations

import argparse
import array
import math
import signal
import subprocess
import sys
import time
import wave
from pathlib import Path


SOURCE = "alsa_input.platform-sound.HiFi__hw_qcs6490rubikpi3_2__source"
MIXER_ROUTE = "MultiMedia3 Mixer PRIMARY_MI2S_TX"
DEFAULT_OUTPUT = Path(__file__).with_name("headset_mic_test.wav")


class TestError(RuntimeError):
    pass


def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, check=check, text=True, capture_output=True)
    except FileNotFoundError as exc:
        raise TestError(f"required command is missing: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise TestError(f"command failed: {' '.join(command)}: {detail}") from exc


def source_block() -> str:
    result = run(["pactl", "list", "sources"])
    blocks = result.stdout.split("Source #")
    for block in blocks:
        if f"Name: {SOURCE}" in block:
            return block
    raise TestError(f"headset microphone source is not registered: {SOURCE}")


def connection_state() -> str:
    block = source_block()
    for line in block.splitlines():
        if "[In] Mic:" in line:
            if "not available" in line:
                return "disconnected"
            if "available" in line:
                return "connected"
            return "unknown"
    return "unknown"


def wait_for_connection(wait_seconds: float) -> str:
    deadline = time.monotonic() + wait_seconds
    while True:
        state = connection_state()
        if state != "disconnected" or time.monotonic() >= deadline:
            return state
        time.sleep(0.5)


def enable_capture_route() -> None:
    result = run(
        ["amixer", "-c", "0", "cset", f"name={MIXER_ROUTE}", "1"],
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise TestError(f"could not enable headset capture route: {detail}")


def record(output: Path, seconds: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    command = [
        "parecord",
        f"--device={SOURCE}",
        "--file-format=wav",
        "--format=s16le",
        "--rate=48000",
        "--channels=1",
        "--latency-msec=20",
        "--process-time-msec=20",
        "--client-name=rubikpi-headset-test",
        str(output),
    ]
    try:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    except FileNotFoundError as exc:
        raise TestError("required command is missing: parecord") from exc

    try:
        time.sleep(seconds)
        process.send_signal(signal.SIGINT)
        _, stderr = process.communicate(timeout=3)
    except Exception:
        process.kill()
        process.wait()
        raise

    if process.returncode not in (0, -signal.SIGINT):
        raise TestError(f"recording failed: {(stderr or '').strip()}")
    if not output.is_file() or output.stat().st_size <= 44:
        raise TestError("recording produced no audio data")


def analyze(output: Path) -> tuple[float, int, float]:
    with wave.open(str(output), "rb") as wav_file:
        if wav_file.getsampwidth() != 2:
            raise TestError("unexpected recording format; expected signed 16-bit PCM")
        frames = wav_file.readframes(wav_file.getnframes())
        duration = wav_file.getnframes() / wav_file.getframerate()
    if not frames:
        raise TestError("recording is empty")
    samples = array.array("h")
    samples.frombytes(frames)
    if sys.byteorder != "little":
        samples.byteswap()
    peak = max(abs(sample) for sample in samples)
    rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples))
    dbfs = 20.0 * math.log10(max(rms, 1) / 32768.0)
    return duration, peak, dbfs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=5.0, help="recording duration")
    parser.add_argument(
        "--wait-seconds",
        type=float,
        default=0.0,
        help="wait this long for the headset jack to become available",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--status", action="store_true", help="only report jack status")
    args = parser.parse_args()

    if not 1.0 <= args.seconds <= 30.0:
        parser.error("--seconds must be between 1 and 30")
    if not 0.0 <= args.wait_seconds <= 300.0:
        parser.error("--wait-seconds must be between 0 and 300")

    state = wait_for_connection(args.wait_seconds)
    print(f"headset jack: {state}")
    if args.status:
        return 0
    if state == "disconnected":
        raise TestError("microphone headset is not detected; use a 4-pole CTIA headset")

    enable_capture_route()
    run(["pactl", "set-default-source", SOURCE], check=False)
    output = args.output.expanduser().resolve()
    print(f"recording {args.seconds:.1f} seconds; speak into the headset microphone...")
    record(output, args.seconds)
    duration, peak, dbfs = analyze(output)
    print(f"saved: {output}")
    print(f"duration={duration:.2f}s peak={peak}/32767 rms={dbfs:.1f} dBFS")
    if peak < 64 or dbfs < -60.0:
        print("result: FAIL - practically silent; check headset type and jack detection")
        return 2
    if dbfs < -45.0:
        print("result: WEAK - input exists but the microphone level is very low")
        return 3
    print("result: PASS - microphone signal was captured")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TestError as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1)
