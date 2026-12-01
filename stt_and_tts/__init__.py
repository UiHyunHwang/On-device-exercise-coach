"""Speech-to-text and text-to-speech support for the RUBIK Pi project."""

from .audio import AudioError, AudioRecorder, AudioStats, analyze_wav, play_audio
from .stt import STTError, Transcript, WhisperCppSTT
from .tts import EdgeTTS, PiperTTS, TTSError

__all__ = [
    "AudioError",
    "AudioRecorder",
    "AudioStats",
    "EdgeTTS",
    "PiperTTS",
    "STTError",
    "TTSError",
    "Transcript",
    "WhisperCppSTT",
    "analyze_wav",
    "play_audio",
]
