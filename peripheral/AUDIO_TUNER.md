# RUBIK Pi CLI 오디오 튜너

헤드셋 마이크 입력을 녹음하고, 원본을 보존한 채 필터·노이즈 게이트·컴프레서·게인을 적용해 Bluetooth 스피커로 비교 재생하는 도구다.

## 실행

```bash
cd /home/ubuntu/final_project/peripheral
./audio_tuner.py
```

프롬프트가 `audio>`로 바뀌면 명령을 입력한다. `help`는 전체 명령, `help set`처럼 입력하면 개별 도움말을 표시한다.

## 권장 진단 순서

```text
status
preset raw
record 6
wave both
spectrum both
play input
```

`record 6`을 실행한 뒤 6초 동안 평소 크기로 말한다. `raw` 프리셋은 숨은 필터 없이 입력 자체를 확인하기 위한 설정이다.

말소리 피크가 대략 -12~-6 dBFS이고 `clipped=0%`가 되도록 먼저 입력단을 조절한다.

```text
set adc 176
set boost off
set source_volume 100
record 6
analyze input
```

- 목소리가 너무 작으면 `adc`를 올리고, 그래도 작을 때만 `boost on`을 시험한다.
- 노이즈도 같이 커지면 ADC/boost를 더 올리지 말고 접점·마이크 규격·배선을 먼저 확인한다.
- `source_volume`은 100%를 기준으로 하며 100% 초과는 디지털 증폭이라 노이즈와 왜곡도 커진다.
- 피크가 0 dBFS 부근이거나 `clipped`가 0보다 크면 ADC, boost 또는 source volume을 낮춘다.

입력단을 맞춘 다음 음성 처리 프리셋과 무음 측정을 사용한다.

```text
preset voice
calibrate 4
record 6
compare
wave both
spectrum both
```

`calibrate 4` 동안에는 말하지 않는다. 측정된 주변 노이즈보다 6 dB 높은 값으로 게이트 문턱을 설정한다. `compare`는 원본, 처리본 순서로 재생한다.

## 주요 설정

```text
get
set input_gain_db 3
set highpass_hz 120
set lowpass_hz 6500
set filter_order 2
set gate_enabled on
set gate_threshold_db -45
set gate_floor_db -70
set gate_attack_ms 5
set gate_release_ms 150
set comp_enabled on
set comp_threshold_db -18
set comp_ratio 3
set comp_attack_ms 10
set comp_release_ms 120
set makeup_db 2
set output_gain_db -3
set limiter_db -1
set sink_volume 30
process
play output
```

- `highpass_hz`: 이 값 아래의 저주파 진동·웅웅거림을 감쇠한다. 음성은 보통 80~150 Hz부터 시험한다.
- `lowpass_hz`: 이 값 위의 고주파 히스 노이즈를 감쇠한다. 음성은 보통 6,000~8,000 Hz부터 시험한다.
- `gate_threshold_db`: 이 값보다 조용한 구간을 줄인다. 너무 높으면 말 앞뒤가 잘린다.
- `comp_threshold_db`, `comp_ratio`: 큰 음성을 누르는 시작점과 비율이다. 음성은 -24~-12 dBFS, 2:1~4:1부터 시험한다.
- `makeup_db`: 컴프레서로 줄어든 크기를 보상한다.
- `output_gain_db`: 처리 파일의 최종 음량이다.
- `limiter_db`: 최종 피크 상한이며 보통 -1 dBFS가 안전하다.
- `sink_volume`: Bluetooth 스피커 재생 음량이며 DSP 출력 게인과 별개다.

설정을 바꾼 뒤 `process`를 실행하면 재녹음하지 않고 같은 원본에 다시 적용된다. 따라서 한 변수씩 바꿔 `compare`하는 것이 가장 빠르다.

## 파일

- `audio_workspace/input.wav`: 손대지 않은 녹음 원본
- `audio_workspace/output.wav`: 현재 설정으로 처리한 결과
- `audio_workspace/noise.wav`: 무음 보정 녹음
- `audio_workspace/audio_tuner.json`: 저장된 설정

단일 명령도 실행할 수 있다.

```bash
./audio_tuner.py -c status -c 'set highpass_hz 120' -c process -c 'play output'
```
