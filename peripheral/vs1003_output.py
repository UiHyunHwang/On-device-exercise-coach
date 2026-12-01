#!/usr/bin/env python3
"""VS1003B analog audio output for RUBIK Pi 3.

The LCD and VS1003B share SPI12 MOSI/MISO/SCLK.  Chip selects are manual
GPIOs so the LCD hardware CS on physical pin 24 is never asserted by this
driver.

Wiring used by this project (XCS/XDCS are intentionally swapped from the
earlier proposal to match the soldered hardware):

    VS1003 P1-1  XCS    -> physical 26, GPIO55
    VS1003 P1-3  SCLK   -> physical 23, SPI12_SCLK (shared with LCD)
    VS1003 P1-4  XDCS   -> physical 37, GPIO35
    VS1003 P1-5  MOSI   -> physical 19, SPI12_MOSI (shared with LCD)
    VS1003 P1-6  XRESET -> physical 18, GPIO27
    VS1003 P1-7  MISO   -> physical 21, SPI12_MISO (shared with LCD)
    VS1003 P1-8  DREQ   -> physical 22, GPIO44
    VS1003 P1-9/10 GND  -> physical 20, GND
    VS1003 P1-11/12 3V3 -> physical 17, 3.3 V

Analog path:

    VS1003 P3-1 MP3  -> LM386 IN
    VS1003 P3-2 AGND -> LM386 GND
    LM386 VCC        -> 5 V
    LM386 output     -> speaker

Never connect the headphone GBUF signal to system ground.  Use P3 AGND.
"""

from __future__ import annotations

import argparse
import fcntl
import io
import math
import struct
import time
import wave
from pathlib import Path
from typing import BinaryIO

import gpiod
import spidev


SPI_BUS = 12
SPI_DEVICE = 0
SPI_INITIAL_HZ = 1_000_000
GPIO_CHIP = "gpiochip4"

# Actual soldered mapping: XCS and XDCS are reversed from the first proposal.
XCS_LINE = 55       # physical pin 26
XDCS_LINE = 35      # physical pin 37
XRESET_LINE = 27    # physical pin 18
DREQ_LINE = 44      # physical pin 22
LCD_CS_LINE = 51    # physical pin 24; held HIGH while VS1003 uses shared SPI

LOCK_PATH = "/tmp/rubikpi-spi12.lock"

# SCI register addresses.
SCI_MODE = 0x00
SCI_STATUS = 0x01
SCI_CLOCKF = 0x03
SCI_VOL = 0x0B

# SCI_MODE bits.
SM_RESET = 0x0004
SM_SDINEW = 0x0800

SCI_WRITE = 0x02
SCI_READ = 0x03


class VS1003Error(RuntimeError):
    """Raised for wiring, communication, or decoder failures."""


class VS1003:
    def __init__(self, *, volume_db: float = -24.0) -> None:
        if not -127.5 <= volume_db <= 0.0:
            raise ValueError("volume_db must be between -127.5 and 0")
        self.volume_db = volume_db
        self.chip = None
        self.xcs = None
        self.xdcs = None
        self.xreset = None
        self.dreq = None
        self.lcd_cs = None
        self.spi = None
        self.lock_file: BinaryIO | None = None

    def __enter__(self) -> "VS1003":
        self.open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def open(self) -> None:
        if self.chip is not None:
            return

        self.lock_file = open(LOCK_PATH, "a+b")
        fcntl.flock(self.lock_file.fileno(), fcntl.LOCK_EX)

        try:
            self.chip = gpiod.Chip(GPIO_CHIP)
            self.xcs = self.chip.get_line(XCS_LINE)
            self.xdcs = self.chip.get_line(XDCS_LINE)
            self.xreset = self.chip.get_line(XRESET_LINE)
            self.dreq = self.chip.get_line(DREQ_LINE)
            self.lcd_cs = self.chip.get_line(LCD_CS_LINE)

            # Select lines must be inactive before reset is released.
            self.xcs.request(
                consumer="vs1003-xcs",
                type=gpiod.LINE_REQ_DIR_OUT,
                default_vals=[1],
            )
            self.xdcs.request(
                consumer="vs1003-xdcs",
                type=gpiod.LINE_REQ_DIR_OUT,
                default_vals=[1],
            )
            # This controller rejects SPI_NO_CS.  Requesting the SPI12 CS pad
            # as GPIO51 keeps physical pin 24 HIGH, so the controller's
            # internal CS activity cannot select the LCD during VS transfers.
            self.lcd_cs.request(
                consumer="vs1003-lcd-cs-hold",
                type=gpiod.LINE_REQ_DIR_OUT,
                default_vals=[1],
            )
            self.xreset.request(
                consumer="vs1003-reset",
                type=gpiod.LINE_REQ_DIR_OUT,
                default_vals=[0],
            )
            self.dreq.request(consumer="vs1003-dreq", type=gpiod.LINE_REQ_DIR_IN)

            self.spi = spidev.SpiDev()
            self.spi.open(SPI_BUS, SPI_DEVICE)
            self.spi.mode = 0
            self.spi.bits_per_word = 8
            self.spi.max_speed_hz = SPI_INITIAL_HZ
            self.spi.no_cs = False
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self.xcs is not None:
            try:
                self.xcs.set_value(1)
            except OSError:
                pass
        if self.xdcs is not None:
            try:
                self.xdcs.set_value(1)
            except OSError:
                pass
        if self.lcd_cs is not None:
            try:
                self.lcd_cs.set_value(1)
            except OSError:
                pass

        if self.spi is not None:
            self.spi.close()
            self.spi = None

        for name in ("dreq", "xreset", "lcd_cs", "xdcs", "xcs"):
            line = getattr(self, name)
            if line is not None:
                try:
                    line.release()
                except OSError:
                    pass
                setattr(self, name, None)

        if self.chip is not None:
            self.chip.close()
            self.chip = None

        if self.lock_file is not None:
            fcntl.flock(self.lock_file.fileno(), fcntl.LOCK_UN)
            self.lock_file.close()
            self.lock_file = None

    def wait_dreq(self, timeout: float = 1.0) -> None:
        deadline = time.monotonic() + timeout
        while not self.dreq.get_value():
            if time.monotonic() >= deadline:
                raise VS1003Error(
                    "DREQ did not become HIGH; check 3.3 V, GND, XRESET, and DREQ wiring"
                )
            time.sleep(0.0002)

    def hardware_reset(self) -> None:
        self.xcs.set_value(1)
        self.xdcs.set_value(1)
        self.xreset.set_value(0)
        time.sleep(0.002)
        self.xreset.set_value(1)
        self.wait_dreq(timeout=1.0)

    def sci_read(self, register: int) -> int:
        self.wait_dreq()
        self.xdcs.set_value(1)
        self.xcs.set_value(0)
        try:
            response = self.spi.xfer2([SCI_READ, register & 0x0F, 0xFF, 0xFF])
        finally:
            self.xcs.set_value(1)
        self.wait_dreq()
        return (response[2] << 8) | response[3]

    def sci_write(self, register: int, value: int) -> None:
        self.wait_dreq()
        self.xdcs.set_value(1)
        self.xcs.set_value(0)
        try:
            self.spi.xfer2(
                [SCI_WRITE, register & 0x0F, (value >> 8) & 0xFF, value & 0xFF]
            )
        finally:
            self.xcs.set_value(1)
        self.wait_dreq()

    def set_volume(self, volume_db: float) -> None:
        if not -127.5 <= volume_db <= 0.0:
            raise ValueError("volume_db must be between -127.5 and 0")
        attenuation = min(255, max(0, round(-2.0 * volume_db)))
        self.sci_write(SCI_VOL, (attenuation << 8) | attenuation)
        self.volume_db = volume_db

    def initialize(self) -> dict[str, int]:
        self.hardware_reset()

        mode_before = self.sci_read(SCI_MODE)
        status_before = self.sci_read(SCI_STATUS)
        if mode_before in (0x0000, 0xFFFF) and status_before in (0x0000, 0xFFFF):
            raise VS1003Error(
                "SCI returned invalid register values; check XCS/XDCS/MISO/MOSI/SCLK"
            )

        self.sci_write(SCI_MODE, SM_SDINEW | SM_RESET)
        self.wait_dreq(timeout=1.0)
        mode_after = self.sci_read(SCI_MODE)
        status_after = self.sci_read(SCI_STATUS)
        if not mode_after & SM_SDINEW or mode_after & SM_RESET:
            raise VS1003Error(
                f"software reset verification failed: SCI_MODE=0x{mode_after:04X}"
            )

        self.set_volume(self.volume_db)
        volume = self.sci_read(SCI_VOL)
        return {
            "mode_before": mode_before,
            "status_before": status_before,
            "mode": mode_after,
            "status": status_after,
            "clockf": self.sci_read(SCI_CLOCKF),
            "volume": volume,
        }

    def send_sdi(self, data: bytes) -> None:
        offset = 0
        while offset < len(data):
            self.wait_dreq(timeout=2.0)
            block = data[offset : offset + 32]
            # SCI and SDI chip selects must never be active together.
            self.xcs.set_value(1)
            self.xdcs.set_value(0)
            try:
                self.spi.xfer2(list(block))
            finally:
                self.xdcs.set_value(1)
            offset += len(block)

    def play_bytes(self, encoded_audio: bytes) -> None:
        if not encoded_audio:
            raise ValueError("audio data is empty")
        # Start each file from a known decoder state.
        self.sci_write(SCI_MODE, SM_SDINEW | SM_RESET)
        self.wait_dreq(timeout=1.0)
        self.set_volume(self.volume_db)
        self.send_sdi(encoded_audio)
        self.wait_dreq(timeout=2.0)
        time.sleep(0.2)


def make_tone_wav(
    *, frequency_hz: float = 440.0, duration: float = 1.5, sample_rate: int = 16_000
) -> bytes:
    if not 20.0 <= frequency_hz <= 5_000.0:
        raise ValueError("frequency must be between 20 and 5000 Hz")
    if not 0.1 <= duration <= 10.0:
        raise ValueError("duration must be between 0.1 and 10 seconds")

    frame_count = round(duration * sample_rate)
    amplitude = round(32767 * 0.20)
    pcm = bytearray(frame_count * 2)
    for index in range(frame_count):
        sample = round(
            amplitude * math.sin(2.0 * math.pi * frequency_hz * index / sample_rate)
        )
        struct.pack_into("<h", pcm, index * 2, sample)

    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)
    return output.getvalue()


def print_probe(registers: dict[str, int]) -> None:
    version = (registers["status"] >> 4) & 0x0F
    print("VS1003B communication: PASS")
    print(f"SCI_MODE   = 0x{registers['mode']:04X}")
    print(f"SCI_STATUS = 0x{registers['status']:04X} (version field {version})")
    print(f"SCI_CLOCKF = 0x{registers['clockf']:04X}")
    print(f"SCI_VOL    = 0x{registers['volume']:04X}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--probe", action="store_true", help="reset and verify SCI registers")
    action.add_argument("--tone", action="store_true", help="play a low 440 Hz WAV tone")
    action.add_argument("--file", type=Path, help="stream an MP3 or PCM WAV file")
    parser.add_argument("--volume-db", type=float, default=-24.0)
    parser.add_argument("--frequency", type=float, default=440.0)
    parser.add_argument("--duration", type=float, default=1.5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with VS1003(volume_db=args.volume_db) as decoder:
        registers = decoder.initialize()
        print_probe(registers)
        if args.tone:
            print(
                f"Playing {args.frequency:.0f} Hz for {args.duration:.1f}s "
                f"at {args.volume_db:.1f} dB..."
            )
            decoder.play_bytes(
                make_tone_wav(frequency_hz=args.frequency, duration=args.duration)
            )
            print("Tone stream complete")
        elif args.file is not None:
            path = args.file.expanduser().resolve()
            if not path.is_file():
                raise VS1003Error(f"audio file not found: {path}")
            print(f"Streaming {path} at {args.volume_db:.1f} dB...")
            decoder.play_bytes(path.read_bytes())
            print("Audio stream complete")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, VS1003Error, ValueError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1)
