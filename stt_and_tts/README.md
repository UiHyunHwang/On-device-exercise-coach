# STT and TTS

RUBIK Pi 3에서 헤드셋 마이크 음성을 텍스트로 바꾸고(STT), 텍스트를 음성으로
재생하는(TTS) 독립 모듈입니다.

## 설치

```bash
cd /home/ubuntu/final_project
chmod +x stt_and_tts/setup.sh stt_and_tts/run.sh
./stt_and_tts/setup.sh
./stt_and_tts/run.sh doctor
```

설치 스크립트는 ARM CPU에 최적화한 `whisper.cpp`, 영어 전용 `base.en` 모델, Edge TTS
클라이언트를 `stt_and_tts/.runtime` 아래에만 설치합니다. API 키는 필요하지
않습니다. Edge TTS 합성 시에는 인터넷 연결이 필요합니다.

## 사용법

```bash
# 7초 녹음 후 영어 STT
./stt_and_tts/run.sh listen --seconds 7

# 기존 음성 파일 STT
./stt_and_tts/run.sh transcribe recording.wav --json

# 영어 TTS 재생
./stt_and_tts/run.sh speak "Hello. This is an English text to speech test."

# WAV만 생성
./stt_and_tts/run.sh speak "Save this English test." --output speech.wav --no-play

# 녹음 -> STT -> 같은 문장을 TTS로 재생
./stt_and_tts/run.sh roundtrip --seconds 5

# 스페이스바 push-to-talk 지연시간 테스터
./stt_and_tts/run.sh ptt                 # 최적화 fast 프로필
./stt_and_tts/run.sh ptt --profile base  # 보존한 기준선
```

`ptt`를 실행하면 터미널에 표시된 `http://<RUBIK_PI_IP>:8765`를 다른
PC의 브라우저에서 엽니다. 페이지에 포커스한 뒤 스페이스바를 누르면 녹음이
시작되고 떼면 즉시 STT를 실행합니다. 인식한 문장은
`You said, "..."`로 TTS 재생하며, 녹음 종료·STT·TTS·재생 시작까지의
지연시간을 구간별로 표시합니다.

`fast` 프로필은 `base.en-q5_1`, 4개 Cortex-A78 코어 고정, ARMv8.2
FP16/dot-product, 발화 길이에 맞춘 동적 audio context, 스트리밍 TTS를
사용합니다. `base` 프로필은 최적화 전 `base.en` 기준선을 그대로
재현합니다. 세부 측정값은 `OPTIMIZATION.md`에 있습니다.

## 설정

모든 설정은 환경 변수로 바꿀 수 있습니다.

| 변수 | 기본값 | 설명 |
|---|---|---|
| `AUDIO_SOURCE` | RUBIK Pi 헤드셋 마이크 | PulseAudio/PipeWire source |
| `AUDIO_SINK` | 시스템 기본 출력 | PulseAudio/PipeWire sink |
| `STT_LANGUAGE` | `en` | Whisper 언어 (`auto`도 가능) |
| `STT_THREADS` | 최대 4 | CPU 추론 스레드 수 |
| `STT_BINARY` | 로컬 whisper-cli | 별도 whisper.cpp 실행 파일 |
| `STT_MODEL` | 로컬 `base.en` 모델 | GGML 모델 경로 |
| `TTS_BACKEND` | `edge` | `edge` 또는 `piper` |
| `TTS_VOICE` | `en-US-JennyNeural` | Edge 음성 이름 |
| `PIPER_BINARY` | 없음 | Piper 실행 파일 경로 |
| `PIPER_MODEL` | 없음 | 오프라인 Piper ONNX 음성 모델 |

완전 오프라인 TTS가 필요하면 호환되는 Piper 음성 모델을 준비하고
`TTS_BACKEND=piper`, `PIPER_BINARY`, `PIPER_MODEL`을 설정합니다. 출력 장치가 여러
개라면 `pactl list short sinks` 결과 중 하나를 `AUDIO_SINK`에 지정합니다.

## 설계 메모

- 녹음은 STT가 바로 처리할 수 있는 16 kHz/mono/16-bit WAV로 생성합니다.
- 무음 입력은 추론 전에 차단하여 CPU 시간을 절약합니다.
- Whisper 모델은 CLI 프로세스에서 필요할 때만 로드됩니다.
- 외부 명령은 shell 없이 인자 배열로 실행하며 시간 제한과 오류 메시지를 제공합니다.
- 임시 녹음/합성 파일은 성공과 실패 모두 자동으로 삭제됩니다.
