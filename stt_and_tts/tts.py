"""High-quality online English TTS and configurable offline Piper TTS."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import tempfile
from pathlib import Path

from .audio import atomic_replace


class TTSError(RuntimeError):
    """Speech synthesis could not be completed."""


def _validate_text(text: str) -> str:
    cleaned = " ".join(text.split())
    if not cleaned:
        raise ValueError("text must not be empty")
    if len(cleaned) > 5_000:
        raise ValueError("text must contain at most 5000 characters")
    return cleaned


class EdgeTTS:
    """Microsoft Edge TTS backend. It requires an internet connection, not an API key."""

    def __init__(self, voice: str = "en-US-JennyNeural") -> None:
        self.voice = voice

    async def _save_mp3(self, text: str, output: Path) -> None:
        try:
            import edge_tts
        except ImportError as exc:
            raise TTSError("edge-tts is not installed; run setup.sh") from exc
        try:
            await edge_tts.Communicate(text, self.voice).save(str(output))
        except Exception as exc:
            raise TTSError(f"Edge TTS request failed: {exc}") from exc

    def synthesize(self, text: str, output: str | Path) -> Path:
        cleaned = _validate_text(text)
        destination = Path(output).expanduser().resolve()
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise TTSError("ffmpeg is required for Edge TTS audio conversion")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="rubikpi-tts-") as temporary:
            work_dir = Path(temporary)
            mp3_path = work_dir / "speech.mp3"
            wav_path = work_dir / "speech.wav"
            try:
                asyncio.run(self._save_mp3(cleaned, mp3_path))
            except RuntimeError as exc:
                if "asyncio.run()" in str(exc):
                    raise TTSError("synthesize() cannot run inside an active asyncio event loop") from exc
                raise
            command = [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(mp3_path),
                "-ar",
                "24000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ]
            try:
                subprocess.run(command, check=True, capture_output=True, timeout=120)
            except subprocess.TimeoutExpired as exc:
                raise TTSError("TTS audio conversion timed out") from exc
            except subprocess.CalledProcessError as exc:
                detail = exc.stderr.decode(errors="replace").strip()
                raise TTSError(f"TTS audio conversion failed: {detail}") from exc
            atomic_replace(wav_path, destination)
        return destination


class PiperTTS:
    """Offline Piper backend; a compatible voice model must be supplied."""

    def __init__(self, model: str | Path, binary: str | Path | None = None) -> None:
        self.model = Path(model).expanduser().resolve()
        resolved = Path(binary).expanduser().resolve() if binary else None
        command = str(resolved) if resolved else shutil.which("piper")
        self.binary = Path(command).resolve() if command else None

    def synthesize(self, text: str, output: str | Path) -> Path:
        cleaned = _validate_text(text)
        if self.binary is None or not self.binary.is_file():
            raise TTSError("Piper executable is missing; set PIPER_BINARY")
        if not self.model.is_file():
            raise TTSError(f"Piper voice model is missing: {self.model}")
        destination = Path(output).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix="rubikpi-piper-", suffix=".wav", dir=destination.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
        command = [
            str(self.binary),
            "--model",
            str(self.model),
            "--output_file",
            str(temporary_path),
        ]
        try:
            subprocess.run(
                command,
                input=cleaned + "\n",
                text=True,
                check=True,
                capture_output=True,
                timeout=120,
            )
            if not temporary_path.is_file() or temporary_path.stat().st_size <= 44:
                raise TTSError("Piper produced no audio")
            atomic_replace(temporary_path, destination)
        except subprocess.TimeoutExpired as exc:
            raise TTSError("Piper synthesis timed out") from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout).strip()
            raise TTSError(f"Piper synthesis failed: {detail}") from exc
        finally:
            temporary_path.unlink(missing_ok=True)
        return destination
