"""Benchmark resident Whisper models and short-utterance audio contexts."""

from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from .config import RUNTIME_DIR
from .ptt import _multipart


MODELS = {
    "base": RUNTIME_DIR / "models" / "ggml-base.en.bin",
    "base-q5": RUNTIME_DIR / "models" / "ggml-base.en-q5_1.bin",
    "tiny-q5": RUNTIME_DIR / "models" / "ggml-tiny.en-q5_1.bin",
}

SAMPLES = {
    "mic": (RUNTIME_DIR / "benchmark" / "mic.wav", "I'm fine thank you and you"),
    "quick": (
        RUNTIME_DIR / "benchmark" / "quick-16k.wav",
        "The quick brown fox jumps over the lazy dog",
    ),
    "kitchen": (
        RUNTIME_DIR / "benchmark" / "kitchen-16k.wav",
        "Please turn on the kitchen light at seven thirty",
    ),
    "rubik": (
        RUNTIME_DIR / "benchmark" / "rubik-16k.wav",
        "Rubik Pi is ready for an English speech recognition test",
    ),
}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))


def word_errors(expected: str, actual: str) -> int:
    left, right = words(expected), words(actual)
    previous = list(range(len(right) + 1))
    for row, source in enumerate(left, 1):
        current = [row]
        for column, target in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (source != target),
                )
            )
        previous = current
    return previous[-1]


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def wait_ready(process: subprocess.Popen[bytes], port: int) -> None:
    started = time.perf_counter()
    while time.perf_counter() - started < 90:
        if process.poll() is not None:
            raise RuntimeError(f"whisper-server exited with {process.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), 0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError("whisper-server did not become ready")


def transcribe(port: int, audio: Path, audio_ctx: int) -> tuple[str, float]:
    payload, boundary = _multipart(
        audio,
        {
            "response_format": "json",
            "language": "en",
            "temperature": "0.0",
            "temperature_inc": "0.0",
            "best_of": "1",
            "audio_ctx": str(audio_ctx),
            "no_timestamps": "true",
            "prompt": "Rubik Pi",
        },
    )
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/inference",
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.loads(response.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - started) * 1000
    return " ".join(str(result.get("text", "")).split()), elapsed_ms


def benchmark(
    model_name: str,
    model: Path,
    threads: int,
    contexts: list[int],
    affinity: str | None,
    binary: Path,
) -> list[dict]:
    port = free_port()
    command = [
        str(binary),
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--threads",
        str(threads),
        "--language",
        "en",
        "--no-timestamps",
        "--no-gpu",
        "--best-of",
        "1",
        "--no-fallback",
    ]
    if affinity:
        command = ["taskset", "--cpu-list", affinity, *command]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_ready(process, port)
        # Warm CPU allocations and caches; this measurement is intentionally discarded.
        transcribe(port, SAMPLES["mic"][0], contexts[0])
        rows = []
        for audio_ctx in contexts:
            for sample_name, (audio, expected) in SAMPLES.items():
                actual, elapsed_ms = transcribe(port, audio, audio_ctx)
                errors = word_errors(expected, actual)
                row = {
                    "model": model_name,
                    "threads": threads,
                    "affinity": affinity,
                    "audio_ctx": audio_ctx,
                    "sample": sample_name,
                    "elapsed_ms": round(elapsed_ms, 1),
                    "errors": errors,
                    "expected_words": len(words(expected)),
                    "transcript": actual,
                }
                rows.append(row)
                print(
                    f"{model_name:8} t={threads} ctx={audio_ctx:4} {sample_name:7} "
                    f"{elapsed_ms:7.1f} ms err={errors}: {actual}"
                )
        return rows
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--threads", nargs="+", type=int, default=[8])
    parser.add_argument("--contexts", nargs="+", type=int, default=[0, 256, 384, 512])
    parser.add_argument("--affinity")
    parser.add_argument(
        "--binary",
        type=Path,
        default=RUNTIME_DIR / "whisper.cpp" / "build" / "bin" / "whisper-server",
    )
    parser.add_argument(
        "--output", type=Path, default=RUNTIME_DIR / "benchmark" / "results.json"
    )
    args = parser.parse_args()
    rows = []
    for model_name in args.models:
        model = MODELS[model_name]
        if not model.is_file():
            raise FileNotFoundError(model)
        for threads in args.threads:
            rows.extend(
                benchmark(
                    model_name,
                    model,
                    threads,
                    args.contexts,
                    args.affinity,
                    args.binary,
                )
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
