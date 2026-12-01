from __future__ import annotations

import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from stt_and_tts.audio import AudioError, analyze_wav


def write_tone(path: Path, *, rate: int = 16_000, seconds: float = 0.1) -> None:
    samples = bytearray()
    for index in range(int(rate * seconds)):
        samples.extend(struct.pack("<h", int(4_000 * math.sin(2 * math.pi * 440 * index / rate))))
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(samples)


class AudioTests(unittest.TestCase):
    def test_analyze_wav(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tone.wav"
            write_tone(path)
            stats = analyze_wav(path)
            self.assertAlmostEqual(stats.duration_seconds, 0.1, places=2)
            self.assertEqual(stats.sample_rate, 16_000)
            self.assertFalse(stats.is_silent)
            self.assertGreater(stats.peak, 3_900)

    def test_invalid_file_has_clear_error(self) -> None:
        with self.assertRaises(AudioError):
            analyze_wav("does-not-exist.wav")
