from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

from stt_and_tts.tts import PiperTTS, TTSError


class TTSTests(unittest.TestCase):
    def test_fake_piper_runtime_and_atomic_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary = root / "piper"
            binary.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import pathlib, sys
                    output = sys.argv[sys.argv.index('--output_file') + 1]
                    pathlib.Path(output).write_bytes(b'RIFF' + b'x' * 100)
                    """
                ),
                encoding="utf-8",
            )
            binary.chmod(binary.stat().st_mode | 0o111)
            model = root / "voice.onnx"
            model.write_bytes(b"model")
            output = root / "speech.wav"
            result = PiperTTS(model, binary).synthesize("테스트", output)
            self.assertEqual(result, output)
            self.assertGreater(output.stat().st_size, 44)

    def test_empty_text_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PiperTTS("missing").synthesize("   ", "out.wav")

    def test_missing_binary_has_clear_error(self) -> None:
        with self.assertRaises(TTSError):
            PiperTTS("missing-model", "missing-binary").synthesize("test", "out.wav")
