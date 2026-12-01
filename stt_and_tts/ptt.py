"""Browser push-to-talk latency tester with resident Whisper inference."""

from __future__ import annotations

import asyncio
import json
import math
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .config import RUNTIME_DIR, Settings
from .tts import EdgeTTS


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rubik Pi Push-to-Talk</title>
<style>
body { margin: 0; min-height: 100vh; display: grid; place-items: center;
       background: #10151d; color: #eef4ff; font: 18px system-ui, sans-serif; }
main { width: min(760px, 88vw); padding: 32px; border-radius: 18px;
       background: #192230; box-shadow: 0 18px 60px #0008; }
h1 { margin-top: 0; } #state { font-size: 30px; font-weight: 700; color: #77d5ff; }
body.recording #state { color: #ff6b78; } body.processing #state { color: #ffd166; }
kbd { padding: 5px 12px; border: 1px solid #8fa3bb; border-radius: 7px;
      background: #263548; box-shadow: 0 3px #61738a; }
pre { white-space: pre-wrap; line-height: 1.5; background: #0d1219; padding: 18px;
      min-height: 150px; border-radius: 10px; }
.hint { color: #b9c7d8; }
</style>
</head>
<body tabindex="0">
<main>
  <h1>Push-to-Talk latency test</h1>
  <p id="state">READY</p>
  <p>Hold <kbd>SPACE</kbd> while speaking. Release it to run STT and TTS.</p>
  <p class="hint">Keep this page focused. TTS plays on the Rubik Pi speaker.</p>
  <pre id="result">Waiting for the first test...</pre>
</main>
<script>
let held = false;
let startRequest = null;
let statusTimer = null;
const state = document.querySelector('#state');
const result = document.querySelector('#result');

async function post(path) {
  const response = await fetch(path, {method: 'POST'});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

document.addEventListener('keydown', (event) => {
  if (event.code !== 'Space' || event.repeat || held) return;
  event.preventDefault();
  held = true;
  document.body.className = 'recording';
  state.textContent = 'RECORDING';
  result.textContent = 'Speak now...';
  statusTimer = setInterval(async () => {
    try {
      const response = await fetch('/status', {cache: 'no-store'});
      const data = await response.json();
      if (held && data.partial_transcript) {
        result.textContent = `Live STT: ${data.partial_transcript}`;
      }
    } catch (_) {}
  }, 150);
  startRequest = post('/start').catch(error => {
    held = false;
    document.body.className = '';
    state.textContent = 'ERROR';
    result.textContent = error.message;
    throw error;
  });
});

document.addEventListener('keyup', async (event) => {
  if (event.code !== 'Space' || !held) return;
  event.preventDefault();
  held = false;
  clearInterval(statusTimer);
  statusTimer = null;
  const keyUpAt = performance.now();
  document.body.className = 'processing';
  state.textContent = 'PROCESSING';
  result.textContent = 'Running STT, then TTS...';
  try {
    await startRequest;
    const data = await post('/stop');
    const browserRoundtripMs = performance.now() - keyUpAt;
    document.body.className = '';
    state.textContent = 'READY';
    result.textContent =
      `Transcript: ${data.transcript}\n` +
      `TTS: ${data.spoken_text}\n\n` +
      `Profile: ${data.profile} (audio context ${data.audio_ctx})\n` +
      `Streaming STT: ${data.streaming ? 'yes' : 'no'}\n` +
      `Recording: ${data.recording_seconds.toFixed(3)} s\n` +
      `Audio finalize: ${data.finalize_ms.toFixed(1)} ms\n` +
      `STT work done during recording: ${data.stt_preprocessed_ms.toFixed(1)} ms\n` +
      `STT after key-up: ${data.release_to_stt_ms.toFixed(1)} ms\n` +
      `TTS first audio: ${data.tts_first_audio_ms.toFixed(1)} ms\n` +
      `TTS generation complete: ${data.tts_ms.toFixed(1)} ms\n` +
      `Pi stop received -> first TTS audio: ${data.release_to_play_ms.toFixed(1)} ms\n` +
      `Browser key-up -> result received: ${browserRoundtripMs.toFixed(1)} ms`;
  } catch (error) {
    document.body.className = '';
    state.textContent = 'ERROR';
    result.textContent = error.message;
  }
});

window.addEventListener('blur', () => {
  if (held) document.dispatchEvent(new KeyboardEvent('keyup', {code: 'Space'}));
});
window.focus();
</script>
</body>
</html>
"""


class PTTError(RuntimeError):
    pass


def _multipart(audio: Path, fields: dict[str, str]) -> tuple[bytes, str]:
    boundary = f"----rubikpi-{uuid.uuid4().hex}"
    pieces: list[bytes] = []
    for name, value in fields.items():
        pieces.extend(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                value.encode("utf-8"),
                b"\r\n",
            ]
        )
    pieces.extend(
        [
            f"--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="file"; filename="recording.wav"\r\n',
            b"Content-Type: audio/wav\r\n\r\n",
            audio.read_bytes(),
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    return b"".join(pieces), boundary


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _lan_address() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("1.1.1.1", 80))
            return str(probe.getsockname()[0])
    except OSError:
        return "127.0.0.1"


class PTTEngine:
    def __init__(self, settings: Settings, prompt: str, profile: str = "fast") -> None:
        self.settings = settings
        self.prompt = prompt
        self.profile = profile
        if profile == "fast":
            self.online_model = None
            self.model = RUNTIME_DIR / "models" / "ggml-base.en-q5_1.bin"
            self.server_binary = (
                RUNTIME_DIR / "whisper.cpp" / "build-fast" / "bin" / "whisper-server"
            )
            self.threads = 4
            self.cpu_affinity = "4-7"
            self.streaming_tts = True
            self.online = False
        elif profile == "base":
            self.online_model = None
            self.model = self.settings.stt_model
            self.server_binary = self.settings.stt_binary.with_name("whisper-server")
            self.threads = 8
            self.cpu_affinity = None
            self.streaming_tts = False
            self.online = False
        else:
            raise ValueError("profile must be fast or base")
        self.workspace = RUNTIME_DIR / "ptt"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.recording_path = self.workspace / "last_recording.wav"
        self.tts_path = self.workspace / "last_tts.wav"
        self.tts_stream_path = self.workspace / "last_tts.mp3"
        self.result_path = self.workspace / "last_result.json"
        self.lock = threading.Lock()
        self.state = "idle"
        self.recorder: subprocess.Popen[str] | None = None
        self.record_started = 0.0
        self.whisper_process: subprocess.Popen[str] | None = None
        self.whisper_log = None
        self.whisper_port = _free_port()
        self.audio_queue: queue.Queue[bytes | None] | None = None
        self.audio_buffer = bytearray()
        self.audio_lock = threading.Lock()
        self.capture_thread: threading.Thread | None = None
        self.decode_thread: threading.Thread | None = None
        self.online_session: Any = None
        self.online_result: Any = None
        self.online_error: Exception | None = None
        self.online_confidence = 0.0
        self.partial_transcript = ""
        self.stt_preprocessed_ms = 0.0
        self.stt_finalize_compute_ms = 0.0
        self.online_stt: Any = None
        if self.online:
            # Two of eight logical CPUs cap the whole process and all children at
            # 25% host CPU, even if a dependency starts helper threads.
            try:
                os.sched_setaffinity(0, {6, 7})
            except (AttributeError, OSError) as exc:
                raise PTTError(f"cannot enforce the 30% CPU cap: {exc}") from exc
            from .streaming_stt import StreamingEnglishSTT

            started = time.perf_counter()
            self.online_stt = StreamingEnglishSTT(self.online_model, threads=1)
            print(
                "Streaming English STT resident and ready in "
                f"{time.perf_counter() - started:.2f}s (CPU affinity 6-7, max 25%)"
            )
        else:
            self._start_whisper()

    def _start_whisper(self) -> None:
        binary = self.server_binary
        if not binary.is_file():
            raise PTTError(f"whisper-server is missing: {binary}; run setup.sh")
        if not self.model.is_file():
            raise PTTError(f"STT model is missing: {self.model}; run setup.sh")
        log_path = self.workspace / "whisper-server.log"
        self.whisper_log = log_path.open("w", encoding="utf-8")
        command = [
            str(binary),
            "--model",
            str(self.model),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.whisper_port),
            "--threads",
            str(self.threads),
            "--language",
            "en",
            "--no-timestamps",
            "--no-gpu",
            "--prompt",
            self.prompt,
            "--best-of",
            "1",
            "--no-fallback",
            "--public",
            str(binary.parents[2] / "examples" / "server" / "public"),
        ]
        if self.cpu_affinity:
            command = ["taskset", "--cpu-list", self.cpu_affinity, *command]
        started = time.perf_counter()
        self.whisper_process = subprocess.Popen(
            command, stdout=self.whisper_log, stderr=subprocess.STDOUT, text=True
        )
        while time.perf_counter() - started < 90:
            if self.whisper_process.poll() is not None:
                self.whisper_log.flush()
                detail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise PTTError(f"whisper-server failed to start:\n{detail}")
            try:
                with socket.create_connection(("127.0.0.1", self.whisper_port), 0.2):
                    print(
                        f"Whisper model resident and ready in "
                        f"{time.perf_counter() - started:.2f}s"
                    )
                    return
            except OSError:
                time.sleep(0.1)
        raise PTTError("whisper-server startup timed out")

    def start_recording(self) -> dict[str, Any]:
        with self.lock:
            if self.state != "idle":
                raise PTTError(f"cannot start while state is {self.state}")
            parecord = shutil.which("parecord")
            if parecord is None:
                raise PTTError("parecord is not installed")
            self.recording_path.unlink(missing_ok=True)
            if self.online:
                return self._start_online_recording(parecord)
            command = [
                parecord,
                f"--device={self.settings.source}",
                "--file-format=wav",
                "--format=s16le",
                "--rate=16000",
                "--channels=1",
                "--latency-msec=20",
                "--process-time-msec=10",
                "--client-name=rubikpi-ptt",
                str(self.recording_path),
            ]
            self.recorder = subprocess.Popen(
                command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
            )
            self.record_started = time.perf_counter()
            self.state = "recording"
            print("[PTT] recording started")
            return {"state": self.state}

    def _start_online_recording(self, parecord: str) -> dict[str, Any]:
        command = [
            parecord,
            f"--device={self.settings.source}",
            "--raw",
            "--format=s16le",
            "--rate=16000",
            "--channels=1",
            "--latency-msec=20",
            "--process-time-msec=10",
            "--client-name=rubikpi-ptt-streaming",
        ]
        self.audio_queue = queue.Queue(maxsize=100)
        self.audio_buffer = bytearray()
        self.online_session = self.online_stt.create_session()
        self.online_result = None
        self.online_error = None
        self.online_confidence = 0.0
        self.partial_transcript = ""
        self.stt_preprocessed_ms = 0.0
        self.stt_finalize_compute_ms = 0.0
        self.recorder = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.capture_thread = threading.Thread(
            target=self._capture_online_audio,
            name="ptt-audio-capture",
            daemon=True,
        )
        self.decode_thread = threading.Thread(
            target=self._decode_online_audio,
            name="ptt-streaming-stt",
            daemon=True,
        )
        self.record_started = time.perf_counter()
        self.state = "recording"
        self.capture_thread.start()
        self.decode_thread.start()
        print("[PTT] streaming recording and STT started")
        return {"state": self.state, "streaming": True}

    def _capture_online_audio(self) -> None:
        recorder = self.recorder
        audio_queue = self.audio_queue
        if recorder is None or recorder.stdout is None or audio_queue is None:
            return
        try:
            while True:
                chunk = recorder.stdout.read(3200)  # 100 ms at 16 kHz, s16 mono
                if not chunk:
                    break
                with self.audio_lock:
                    self.audio_buffer.extend(chunk)
                audio_queue.put(chunk)
        except Exception as exc:
            self.online_error = exc
        finally:
            audio_queue.put(None)

    def _decode_online_audio(self) -> None:
        audio_queue = self.audio_queue
        session = self.online_session
        if audio_queue is None or session is None:
            return
        try:
            while True:
                chunk = audio_queue.get()
                if chunk is None:
                    break
                partial = session.accept_pcm16(chunk)
                if partial:
                    self.partial_transcript = self._clean_online_text(partial)
            before_finish = session.decode_seconds
            finish_started = time.perf_counter()
            self.online_result = session.finish()
            self.online_confidence = self.online_result.confidence
            self.stt_finalize_compute_ms = (time.perf_counter() - finish_started) * 1000
            self.stt_preprocessed_ms = before_finish * 1000
            if self.online_result.text:
                self.partial_transcript = self._clean_online_text(self.online_result.text)
        except Exception as exc:
            self.online_error = exc

    @staticmethod
    def _clean_online_text(text: str) -> str:
        text = " ".join(text.split()).lower()
        text = re.sub(r"\brubic (?:pye|pie|pi)\b", "Rubik Pi", text)
        if text and not text.startswith("Rubik Pi"):
            text = text[0].upper() + text[1:]
        return text

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "partial_transcript": self.partial_transcript,
            "streaming": self.online,
        }

    def _audio_context(self) -> int:
        if self.profile == "base":
            return 0
        with wave.open(str(self.recording_path), "rb") as wav_file:
            duration = wav_file.getnframes() / wav_file.getframerate()
        required = math.ceil(duration * 50.0 + 32.0)
        return min(1500, max(256, math.ceil(required / 64.0) * 64))

    def _transcribe(self, audio_ctx: int | None = None) -> str:
        if audio_ctx is None:
            audio_ctx = self._audio_context()
        payload, boundary = _multipart(
            self.recording_path,
            {
                "response_format": "json",
                "language": "en",
                "temperature": "0.0",
                "temperature_inc": "0.0",
                "best_of": "1",
                "audio_ctx": str(audio_ctx),
                "no_timestamps": "true",
                "prompt": self.prompt,
            },
        )
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.whisper_port}/inference",
            data=payload,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, json.JSONDecodeError) as exc:
            raise PTTError(f"STT request failed: {exc}") from exc
        text = " ".join(str(result.get("text", "")).split())
        if not text:
            raise PTTError("STT returned no speech")
        return text

    async def _stream_tts(self, text: str) -> tuple[float, float]:
        try:
            import edge_tts
        except ImportError as exc:
            raise PTTError("edge-tts is not installed; run setup.sh") from exc
        ffmpeg = shutil.which("ffmpeg")
        pacat = shutil.which("pacat")
        if ffmpeg is None or pacat is None:
            raise PTTError("ffmpeg and pacat are required for streaming TTS")

        decoder = subprocess.Popen(
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-f",
                "s16le",
                "-ar",
                "24000",
                "-ac",
                "1",
                "pipe:1",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        play_command = [
            pacat,
            "--playback",
            "--format=s16le",
            "--rate=24000",
            "--channels=1",
            "--latency-msec=40",
            "--client-name=rubikpi-ptt-tts",
        ]
        if self.settings.sink:
            play_command.append(f"--device={self.settings.sink}")
        assert decoder.stdout is not None
        player = subprocess.Popen(
            play_command,
            stdin=decoder.stdout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        decoder.stdout.close()
        first_audio = 0.0
        try:
            assert decoder.stdin is not None
            self.tts_stream_path.unlink(missing_ok=True)
            with self.tts_stream_path.open("wb") as saved:
                communicate = edge_tts.Communicate(text, self.settings.tts_voice)
                async for chunk in communicate.stream():
                    if chunk["type"] != "audio":
                        continue
                    is_first_audio = not first_audio
                    data = chunk["data"]
                    saved.write(data)
                    decoder.stdin.write(data)
                    decoder.stdin.flush()
                    if is_first_audio:
                        first_audio = time.perf_counter()
            decoder.stdin.close()
            decoder.wait(timeout=30)
            completed = time.perf_counter()
            threading.Thread(target=player.wait, daemon=True).start()
            if not first_audio:
                raise PTTError("TTS returned no audio")
            return first_audio, completed
        except Exception:
            decoder.kill()
            player.kill()
            raise

    def stop_and_process(self) -> dict[str, Any]:
        released = time.perf_counter()
        with self.lock:
            if self.state != "recording" or self.recorder is None:
                raise PTTError("recording is not active")
            recorder = self.recorder
            recording_seconds = released - self.record_started
            self.recorder = None
            self.state = "processing"
        try:
            recorder.send_signal(signal.SIGINT)
            if self.online:
                try:
                    recorder.wait(timeout=5)
                except subprocess.TimeoutExpired as exc:
                    recorder.kill()
                    raise PTTError("streaming recorder did not stop") from exc
                if self.capture_thread:
                    self.capture_thread.join(timeout=5)
                    if self.capture_thread.is_alive():
                        raise PTTError("audio capture thread did not stop")
                finalized = time.perf_counter()
                if self.decode_thread:
                    self.decode_thread.join(timeout=5)
                    if self.decode_thread.is_alive():
                        raise PTTError("streaming STT did not finish")
                stt_done = time.perf_counter()
                stderr_bytes = recorder.stderr.read() if recorder.stderr else b""
                stderr = stderr_bytes.decode("utf-8", errors="replace")
                if recorder.returncode not in (0, -signal.SIGINT):
                    raise PTTError(f"recording failed: {stderr.strip()}")
                if self.online_error:
                    raise PTTError(f"streaming STT failed: {self.online_error}")
                with self.audio_lock:
                    pcm = bytes(self.audio_buffer)
                if not pcm:
                    raise PTTError("recording produced no audio")
                with wave.open(str(self.recording_path), "wb") as wav_file:
                    wav_file.setnchannels(1)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(16000)
                    wav_file.writeframes(pcm)
                transcript = self.partial_transcript
                if not transcript:
                    raise PTTError("STT returned no speech")
                audio_ctx: int | str = "stateful-online"
                fallback_used = False
                stt_done = time.perf_counter()
            else:
                _stdout, stderr = recorder.communicate(timeout=5)
                if recorder.returncode not in (0, -signal.SIGINT):
                    raise PTTError(f"recording failed: {(stderr or '').strip()}")
                if (
                    not self.recording_path.is_file()
                    or self.recording_path.stat().st_size <= 44
                ):
                    raise PTTError("recording produced no audio")
                finalized = time.perf_counter()
                audio_ctx = self._audio_context()
                transcript = self._transcribe(audio_ctx)
                stt_done = time.perf_counter()
                fallback_used = False

            spoken_text = f'You said, "{transcript}"'
            if self.streaming_tts:
                playback_started, tts_done = asyncio.run(self._stream_tts(spoken_text))
            else:
                EdgeTTS(self.settings.tts_voice).synthesize(spoken_text, self.tts_path)
                tts_done = time.perf_counter()
                paplay = shutil.which("paplay")
                if paplay is None:
                    raise PTTError("paplay is not installed")
                play_command = [paplay]
                if self.settings.sink:
                    play_command.append(f"--device={self.settings.sink}")
                play_command.append(str(self.tts_path))
                playback = subprocess.Popen(
                    play_command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
                playback_started = time.perf_counter()
                threading.Thread(target=playback.wait, daemon=True).start()

            result: dict[str, Any] = {
                "transcript": transcript,
                "spoken_text": spoken_text,
                "profile": self.profile,
                "audio_ctx": audio_ctx,
                "streaming": self.online,
                "cpu_limit_percent": 25 if self.online else None,
                "online_confidence": self.online_confidence if self.online else None,
                "whisper_fallback": fallback_used,
                "recording_seconds": recording_seconds,
                "finalize_ms": (finalized - released) * 1000,
                "stt_ms": (stt_done - finalized) * 1000,
                "stt_preprocessed_ms": self.stt_preprocessed_ms if self.online else 0.0,
                "stt_finalize_compute_ms": (
                    self.stt_finalize_compute_ms if self.online else (stt_done - finalized) * 1000
                ),
                "release_to_stt_ms": (stt_done - released) * 1000,
                "tts_ms": (tts_done - stt_done) * 1000,
                "tts_first_audio_ms": (playback_started - stt_done) * 1000,
                "release_to_play_ms": (playback_started - released) * 1000,
            }
            self.result_path.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"[PTT] {transcript}")
            print(
                f"[LATENCY] finalize={result['finalize_ms']:.1f}ms, "
                f"STT-during-recording={result['stt_preprocessed_ms']:.1f}ms, "
                f"release->STT={result['release_to_stt_ms']:.1f}ms, "
                f"TTS-first={result['tts_first_audio_ms']:.1f}ms, "
                f"TTS-total={result['tts_ms']:.1f}ms, "
                f"stop->first-audio={result['release_to_play_ms']:.1f}ms"
            )
            return result
        finally:
            with self.lock:
                self.state = "idle"

    def close(self) -> None:
        with self.lock:
            recorder = self.recorder
            self.recorder = None
            self.state = "closed"
        if recorder and recorder.poll() is None:
            recorder.send_signal(signal.SIGINT)
            try:
                recorder.wait(timeout=2)
            except subprocess.TimeoutExpired:
                recorder.kill()
        if self.whisper_process and self.whisper_process.poll() is None:
            self.whisper_process.terminate()
            try:
                self.whisper_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.whisper_process.kill()
        if self.whisper_log:
            self.whisper_log.close()


class PTTHandler(BaseHTTPRequestHandler):
    engine: PTTEngine

    def _json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/status":
            self._json(HTTPStatus.OK, self.engine.status())
            return
        if self.path != "/":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = PAGE.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        try:
            if self.path == "/start":
                self._json(HTTPStatus.OK, self.engine.start_recording())
            elif self.path == "/stop":
                self._json(HTTPStatus.OK, self.engine.stop_and_process())
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except PTTError as exc:
            self._json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except Exception as exc:  # Keep the tester alive and surface unexpected errors.
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def log_message(self, format: str, *args: Any) -> None:
        return


def run_ptt_server(
    settings: Settings,
    *,
    host: str = "0.0.0.0",
    port: int = 8765,
    prompt: str = "Rubik Pi",
    profile: str = "fast",
) -> int:
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    engine = PTTEngine(settings, prompt, profile)
    handler = type("ConfiguredPTTHandler", (PTTHandler,), {"engine": engine})
    server = ThreadingHTTPServer((host, port), handler)
    address = _lan_address() if host in {"0.0.0.0", "::"} else host
    print(f"Profile: {profile}")
    print(f"Open this URL in a browser: http://{address}:{port}")
    print("Hold SPACE to record; release SPACE to run STT and TTS.")
    print("Press Ctrl+C here to stop the tester.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping push-to-talk tester...")
    finally:
        server.server_close()
        engine.close()
    return 0
