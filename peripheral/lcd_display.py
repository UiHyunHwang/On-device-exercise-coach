#!/usr/bin/env python3
"""ILI9341 test: physical CS24, DC16/GPIO26, RESET18/GPIO27.

Power: VCC->5V pin2, GND->pin6, LED->3.3V pin1.
SPI12: MOSI19, MISO21 (optional), SCK23, hardware CS24.
"""

from __future__ import annotations

import argparse
import time

import gpiod
import spidev
from PIL import Image, ImageDraw, ImageFont


class ILI9341:
    width = 240
    height = 320

    def __init__(self, speed: int = 1_000_000) -> None:
        self.chip = gpiod.Chip("gpiochip4")
        self.lines = []
        self.spi = spidev.SpiDev()
        try:
            self.dc = self.chip.get_line(26)
            self.reset = self.chip.get_line(27)
            for line, name in ((self.dc, "lcd-dc-pin16"), (self.reset, "lcd-reset-pin18")):
                line.request(consumer=name, type=gpiod.LINE_REQ_DIR_OUT, default_vals=[1])
                self.lines.append(line)
            self.spi.open(12, 0)
            self.spi.mode = 0
            self.spi.max_speed_hz = speed
            self.spi.bits_per_word = 8
        except Exception:
            self.close()
            raise

    def command(self, command: int, data: tuple[int, ...] = ()) -> None:
        self.dc.set_value(0)
        self.spi.writebytes([command])
        if data:
            self.dc.set_value(1)
            self.spi.writebytes(list(data))

    def initialize(self) -> None:
        self.reset.set_value(1)
        time.sleep(0.01)
        self.reset.set_value(0)
        time.sleep(0.02)
        self.reset.set_value(1)
        time.sleep(0.15)
        self.command(0x01)
        time.sleep(0.15)
        for command, data in (
            (0x28, ()),
            (0xEF, (0x03, 0x80, 0x02)),
            (0xCF, (0x00, 0xC1, 0x30)),
            (0xED, (0x64, 0x03, 0x12, 0x81)),
            (0xE8, (0x85, 0x00, 0x78)),
            (0xCB, (0x39, 0x2C, 0x00, 0x34, 0x02)),
            (0xF7, (0x20,)),
            (0xEA, (0x00, 0x00)),
            (0xC0, (0x23,)),
            (0xC1, (0x10,)),
            (0xC5, (0x3E, 0x28)),
            (0xC7, (0x86,)),
            (0x36, (0x48,)),
            (0x3A, (0x55,)),
            (0xB1, (0x00, 0x18)),
            (0xB6, (0x08, 0x82, 0x27)),
            (0xF2, (0x00,)),
            (0x26, (0x01,)),
            (0xE0, (0x0F, 0x31, 0x2B, 0x0C, 0x0E, 0x08, 0x4E, 0xF1,
                    0x37, 0x07, 0x10, 0x03, 0x0E, 0x09, 0x00)),
            (0xE1, (0x00, 0x0E, 0x14, 0x03, 0x11, 0x07, 0x31, 0xC1,
                    0x48, 0x08, 0x0F, 0x0C, 0x31, 0x36, 0x0F)),
        ):
            self.command(command, data)
        self.command(0x11)
        time.sleep(0.15)
        self.command(0x29)
        time.sleep(0.05)

    def display(self, image: Image.Image) -> None:
        image = image.convert("RGB").resize((self.width, self.height))
        data = bytearray(self.width * self.height * 2)
        for index, (red, green, blue) in enumerate(image.getdata()):
            pixel = ((red & 0xF8) << 8) | ((green & 0xFC) << 3) | (blue >> 3)
            data[index * 2] = pixel >> 8
            data[index * 2 + 1] = pixel & 0xFF
        self.command(0x2A, (0, 0, 0, self.width - 1))
        self.command(0x2B, (0, 0, (self.height - 1) >> 8, (self.height - 1) & 0xFF))
        self.command(0x2C)
        self.dc.set_value(1)
        for offset in range(0, len(data), 4096):
            self.spi.writebytes(list(data[offset : offset + 4096]))

    def close(self) -> None:
        self.spi.close()
        for line in self.lines:
            line.release()
        self.lines.clear()
        self.chip.close()


def test_pattern() -> Image.Image:
    image = Image.new("RGB", (240, 320), "#101820")
    draw = ImageDraw.Draw(image)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try:
        title = ImageFont.truetype(font_path, 25)
        small = ImageFont.truetype(font_path, 17)
    except OSError:
        title = small = ImageFont.load_default()
    draw.rectangle((0, 0, 239, 319), outline="white", width=2)
    draw.text((18, 20), "RUBIK Pi 3", font=title, fill="white")
    draw.text((18, 58), "LCD TEST", font=title, fill="#55ddff")
    draw.text((18, 99), "ILI9341 / 240 x 320", font=small, fill="white")
    for index, color in enumerate(("red", "#00ff00", "blue", "yellow", "cyan", "magenta")):
        draw.rectangle((12 + index * 36, 140, 47 + index * 36, 220), fill=color)
    draw.text((18, 240), "SPI12  RGB565", font=small, fill="white")
    draw.text((18, 271), "CS24 DC16 RST18", font=small, fill="white")
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=int, default=1_000_000)
    args = parser.parse_args()
    lcd = ILI9341(args.speed)
    try:
        lcd.initialize()
        for name, color in (("RED", "red"), ("GREEN", "#00ff00"), ("BLUE", "blue")):
            print(f"Sending {name} screen", flush=True)
            lcd.display(Image.new("RGB", (240, 320), color))
            time.sleep(0.6)
        lcd.display(test_pattern())
        print("Test pattern sent. LCD should retain text and six color bars.", flush=True)
        print("SPI writes succeeded; visible output must be checked on the panel.", flush=True)
    finally:
        lcd.close()


if __name__ == "__main__":
    main()
