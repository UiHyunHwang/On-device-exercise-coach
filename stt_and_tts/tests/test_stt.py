from __future__ import annotations

import json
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
                    import json, pathlib, sys
                    pathlib.Path(__file__).with_suffix('.args').write_text(json.dumps(sys.argv[1:]))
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
            backend = WhisperCppSTT(binary, model, threads=2)
            result = backend.transcribe(audio)
            self.assertEqual(result.text, "Hello, world.")
            self.assertEqual(result.language, "en")
            self.assertGreater(result.duration_seconds, 0)
            args = binary.with_suffix('.args')
            self.assertNotIn('--audio-ctx', args.read_text())
            backend.transcribe(audio, adaptive_context=True)
            command = json.loads(args.read_text())
            self.assertEqual(command[command.index('--audio-ctx') + 1], '384')

    def test_missing_runtime(self) -> None:
        backend = WhisperCppSTT("missing-binary", "missing-model")
        with self.assertRaises(STTError):
            backend.transcribe("missing.wav")
