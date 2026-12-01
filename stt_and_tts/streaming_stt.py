"""Low-latency, stateful English speech recognition for push-to-talk."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class StreamingResult:
    text: str
    decode_seconds: float
    confidence: float


class StreamingSTTError(RuntimeError):
    pass


class StreamingSession:
    """One online recognizer stream fed with signed 16-bit, 16 kHz mono PCM."""

    def __init__(self, recognizer: object) -> None:
        self.recognizer = recognizer
        self.stream = recognizer.create_stream()
        self.decode_seconds = 0.0
        self.text = ""
        self.finished = False

    def accept_pcm16(self, pcm: bytes) -> str:
        if self.finished:
            raise StreamingSTTError("cannot feed a finished streaming session")
        usable = len(pcm) - (len(pcm) % 2)
        if not usable:
            return self.text
        samples = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32)
        samples *= 1.0 / 32768.0
        self.stream.accept_waveform(16000, samples)
        self._decode_ready()
        return self.text

    def _decode_ready(self) -> None:
        started = time.perf_counter()
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        self.decode_seconds += time.perf_counter() - started
        self.text = " ".join(self.recognizer.get_result(self.stream).split())

    def finish(self) -> StreamingResult:
        if not self.finished:
            # Flush final encoder frames; this padding is not replayed audio.
            self.stream.accept_waveform(16000, np.zeros(12800, dtype=np.float32))
            self.stream.input_finished()
            self._decode_ready()
            self.finished = True
        details = self.recognizer.get_result_all(self.stream)
        probabilities = [math.exp(value) for value in details.ys_probs]
        confidence = sum(probabilities) / len(probabilities) if probabilities else 0.0
        return StreamingResult(self.text, self.decode_seconds, confidence)


class StreamingEnglishSTT:
    """Resident int8 Zipformer transducer with persistent per-utterance state."""

    def __init__(self, model_dir: str | Path, threads: int = 1) -> None:
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise StreamingSTTError("sherpa-onnx is missing; run setup.sh") from exc

        model_dir = Path(model_dir)
        files = {
            "tokens": model_dir / "tokens.txt",
            "encoder": next(model_dir.glob("encoder*.int8.onnx"), Path()),
            "decoder": next(
                model_dir.glob("decoder-*.int8.onnx"),
                next(model_dir.glob("decoder*.onnx"), Path()),
            ),
            "joiner": next(model_dir.glob("joiner*.int8.onnx"), Path()),
        }
        missing = [str(path) for path in files.values() if not path.is_file()]
        if missing:
            raise StreamingSTTError(
                "streaming STT model is incomplete; run setup.sh (missing: "
                + ", ".join(missing)
                + ")"
            )
        hotwords = model_dir / "hotwords.txt"
        decoding_method = "modified_beam_search" if hotwords.is_file() else "greedy_search"
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(files["tokens"]),
            encoder=str(files["encoder"]),
            decoder=str(files["decoder"]),
            joiner=str(files["joiner"]),
            num_threads=threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method=decoding_method,
            max_active_paths=4,
            hotwords_file=str(hotwords) if hotwords.is_file() else "",
            hotwords_score=1.5,
            provider="cpu",
        )

    def create_session(self) -> StreamingSession:
        return StreamingSession(self.recognizer)
