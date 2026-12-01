from __future__ import annotations

import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from stt_and_tts.stt import STTError, WhisperCppSTT
from stt_and_tts.tests.test_audio import write_tone


class STTTests(unittest.TestCase):
    def test_fake_whisper_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary = root / "whisper-cli"
            binary.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import pathlib, sys
                    output = sys.argv[sys.argv.index('--output-file') + 1]
                    pathlib.Path(output + '.txt').write_text(' Hello,   world. ', encoding='utf-8')
                    """
                ),
                encoding="utf-8",
            )
            binary.chmod(binary.stat().st_mode | 0o111)
            model = root / "model.bin"
            model.write_bytes(b"model")
            audio = root / "audio.wav"
            write_tone(audio)
            result = WhisperCppSTT(binary, model, threads=2).transcribe(audio)
            self.assertEqual(result.text, "Hello, world.")
            self.assertEqual(result.language, "en")
            self.assertGreater(result.duration_seconds, 0)

    def test_missing_runtime(self) -> None:
        backend = WhisperCppSTT("missing-binary", "missing-model")
        with self.assertRaises(STTError):
            backend.transcribe("missing.wav")
