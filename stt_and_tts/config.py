"""Configuration defaults and environment-variable overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = PACKAGE_DIR / ".runtime"
DEFAULT_SOURCE = "alsa_input.platform-sound.HiFi__hw_qcs6490rubikpi3_2__source"
DEFAULT_EDGE_VOICE = "en-US-JennyNeural"


def _env_path(name: str, default: Path | None = None) -> Path | None:
    raw = os.environ.get(name)
    if raw:
        return Path(raw).expanduser().resolve()
    return default.resolve() if default is not None else None


@dataclass(frozen=True, slots=True)
class Settings:
    source: str = DEFAULT_SOURCE
    sink: str | None = None
    language: str = "en"
    stt_binary: Path = RUNTIME_DIR / "whisper.cpp" / "build" / "bin" / "whisper-cli"
    stt_model: Path = RUNTIME_DIR / "models" / "ggml-base.en.bin"
    stt_threads: int = min(4, os.cpu_count() or 1)
    tts_backend: str = "edge"
    tts_voice: str = DEFAULT_EDGE_VOICE
    piper_binary: Path | None = None
    piper_model: Path | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        try:
            threads = int(os.environ.get("STT_THREADS", min(4, os.cpu_count() or 1)))
        except ValueError as exc:
            raise ValueError("STT_THREADS must be an integer") from exc
        if threads < 1:
            raise ValueError("STT_THREADS must be at least 1")

        backend = os.environ.get("TTS_BACKEND", "edge").lower()
        if backend not in {"edge", "piper"}:
            raise ValueError("TTS_BACKEND must be 'edge' or 'piper'")
        return cls(
            source=os.environ.get("AUDIO_SOURCE", DEFAULT_SOURCE),
            sink=os.environ.get("AUDIO_SINK") or None,
            language=os.environ.get("STT_LANGUAGE", "en"),
            stt_binary=_env_path(
                "STT_BINARY", RUNTIME_DIR / "whisper.cpp" / "build" / "bin" / "whisper-cli"
            ),
            stt_model=_env_path("STT_MODEL", RUNTIME_DIR / "models" / "ggml-base.en.bin"),
            stt_threads=threads,
            tts_backend=backend,
            tts_voice=os.environ.get("TTS_VOICE", DEFAULT_EDGE_VOICE),
            piper_binary=_env_path("PIPER_BINARY"),
            piper_model=_env_path("PIPER_MODEL"),
        )
