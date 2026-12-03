# On-device Exercise Coach

RUBIK Pi 3 한 대로 스쿼트와 푸시업을 코칭한다. 운동 중에는 관절각으로 반복 횟수와 깊이를 판정하고, 세트가 끝나면 자신의 동작을 3D로 돌려 볼 수 있다. “How many reps did I do?”라고 물으면 보드가 방금 기록한 세트에서 횟수를 읽어 영어 음성으로 답한다.

[![운동 코치 시연 영상 보기](docs/demo/preview.jpg)](docs/demo/workout-coach.mp4)

**[데모 영상 보기 · 1분 46초 · 1080p MP4](docs/demo/workout-coach.mp4)**

## 보드와 가속기

| 구성 | 사양 | 프로젝트에서 맡은 일 |
|---|---|---|
| 보드 | Thundercomm RUBIK Pi 3 · Qualcomm QCS6490 · Ubuntu 24.04.5 LTS ARM64 | 카메라, 운동 서버, 웹 UI, 음성 서비스를 한 보드에서 실행 |
| CPU | Kryo 670 8코어 · Cortex-A78 1×2.7 GHz + 3×2.4 GHz · Cortex-A55 4×1.9 GHz | RTMPose-L 정밀 추론, 관절각 판정, 3D 자세 헤드, 음성·언어 모델 |
| NPU | Qualcomm Hexagon HTP v68 · QNN 런타임 | YOLOX-Tiny 인물 검출, HRNet 자세 검증, InstantHMR 특징 추출 |
| GPU | Adreno 643 · OpenCL / OpenGL ES | 인체 메시 스키닝과 리플레이 렌더링 |
| 메모리·저장장치 | 8 GB LPDDR4x · 128 GB UFS 2.2 | 모델, 세트별 영상과 메시 저장 |
| 입출력 | IMX708 CSI 카메라 2대 · 2.2인치 SPI LCD · 헤드셋 마이크와 오디오 출력 | 1280×720 영상 수집, 횟수 표시, 음성 질의응답 |

제조사가 제시한 QCS6490 플랫폼 AI 성능은 12 TOPS다. 실제 보드의 카메라 스모크 테스트에서는 좌우 채널이 각각 12.88, 13.06 fps였고 Adreno에서 18,439개 정점의 메시를 렌더링했다. [제조사 사양](https://www.thundercomm.com/rubik-pi-3/en/docs/rubik-pi-3-user-manual/1.1.2/get-started/) · [보드 검증 기록](reproduction/board-inference.json)

## 동작 방식

```mermaid
flowchart TB
    cam["듀얼 CSI 카메라"] --> detect["YOLOX-Tiny · HTP"]
    detect --> pose["정밀 모드 · RTMPose-L CPU + HRNet HTP<br/>빠른 모드 · HRNet HTP"]
    pose --> rep["관절각 + 촬영 시각<br/>반복·깊이 판정"]
    rep --> live["웹 · LCD · 횟수 안내"]
    cam --> record["세트별 영상·관절 기록"]
    pose --> record
    record --> mesh["InstantHMR · HTP 백본 + CPU 헤드<br/>MHR 인체 메시"]
    mesh --> replay["Adreno · 3D 리플레이"]
    mic["마이크 · Whisper STT"] --> coach["횟수는 기록 조회<br/>일반 상담은 Qwen3.5-2B"]
    rep -. 세트 기록 .-> coach
    coach --> voice["Piper TTS · 스피커"]
    classDef input fill:#e4f3ff,stroke:#3579a8,color:#12344a
    classDef compute fill:#e5f5ed,stroke:#38785a,color:#173f2b
    classDef output fill:#fff0d7,stroke:#ad7925,color:#503811
    class cam,mic input
    class detect,pose,rep,mesh,coach compute
    class live,replay,voice output
```

스쿼트는 무릎, 푸시업은 팔꿈치 각도가 하강·최저점·복귀 단계를 통과할 때 한 번을 기록한다. 정밀 모드는 같은 인물 영역을 CPU와 HTP에서 병렬로 확인하고 두 결과가 크게 다를 때 좌우 반전 검증을 추가한다. 3D 워커는 세트 기록을 별도로 처리하며, 좌우 영상의 시간차와 대응점 검사를 통과한 관절에만 스테레오 깊이 보정을 적용한다. [자세 추론](exercise-agent-rubikpi/payload/exercise_agent/precision.py) · [반복 판정](exercise-agent-rubikpi/payload/exercise_agent/movement.py) · [3D 워커](exercise-agent-rubikpi/payload/exercise_agent/instanthmr_worker.py)

## 최적화와 보드 실측

| 모듈 | 적용하거나 비교한 방법 | 처리 시간 | 측정 단위·품질 |
|---|---|---:|---|
| 사람 검출 | YOLOX-Tiny 공개 CPU 경로 → W8A8 HTP 경로 | 442.4 → **12.8 ms** | COCO8-pose 8장, 두 경로 모두 21명 중 14명 검출·오검출 0 |
| 자세 검증 | HRNet-W32 공개 FP32 CPU → W8A16 HTP | 956.7 → **21.0 ms** | 정답 인물 상자 입력, PCK@0.1은 93.27 → 92.79%. 가중치 동일성은 미확인 |
| 정밀 자세 | RTMPose-L과 HRNet 직렬·CPU 3스레드 → 병렬·4스레드 | 308.6 → **266.6 ms** | 푸시업 42시점 × 2회, p95 384.0 → 359.6 ms. 관절 좌표와 반복 이벤트 일치 |
| 반복 판정 | 관절각과 시각만 상태 머신에 입력 | **0.99 / 0.95 µs** | 스쿼트 / 푸시업 각도 1회 판정. 실제 스쿼트 두 세트의 유효 각도 갱신률은 2.44 / 3.15 Hz |
| 3D 추론 | InstantHMR CPU 그래프 → W8A16 HTP 백본 + 선택적 INT8 CPU 헤드 | 223.25 → **55.64 ms** | 공통 크롭 13개, MHR body 제외. 헤드만 비교하면 80.32 → 36.85 ms |
| 3D 렌더 | 메시를 재사용하고 Adreno GLES에서 래스터화 | **27.84 ms** | 저장 메시 25프레임, JPEG 반환까지. p95 28.77 ms |
| 음성 인식 | Whisper base.en → Q5_1 | 2.32 → **1.85 s** | 영어 WAV 7개 × 2회, 두 모델의 단어 오류율 3.60% |
| 언어 모델 | Qwen3.5-2B BF16 → Q5_K_M | 186.16 → **5.97 s** | 입력 96·생성 16토큰, BF16 1회·Q5 3회. 생성 0.33 → 6.37 tok/s |
| 음성 합성 | Piper Ryan 원본 → 양자화 비교본 | 381.75 → **225.78 ms** | 코칭 문장 3개, WAV 쓰기 포함 |

각 행은 같은 실험 안의 중앙값 또는 명시한 단일 측정이다. 검출·HRNet 비교에는 실행 장치와 그래프 변경이 함께 들어간다. RTMPose-L은 보정한 INT8 후보가 빨라졌지만 검증 이미지 4장에서 PCK가 88.79%에서 42.24%로 떨어져 정밀 경로에 FP32를 유지했다. [모델별 결과 CSV](submission/quantization-results/summary.csv) · [입력과 측정 조건](submission/quantization-results/methods.txt)

**사용자가 기다리는 시간.** 짧은 발화에 맞춰 Whisper의 입력 문맥을 줄이자 같은 WAV 5개에서 전사 시간이 4.96 → 1.39초로 줄었고 10쌍의 전사가 일치했다. 음성 상담은 이력을 직전 질답 한 쌍으로 줄이고 공통 프롬프트를 대기 중 미리 계산했다. 동일 질문에서 키를 놓은 뒤 첫 음성 데이터까지 20.27 → 8.07 → **2.84초**가 걸렸다. 조건당 1회 측정이며 마지막 조건은 질문 전에 8.61초를 준비에 썼다. [음성 최적화 측정](docs/optimization-evidence.md)

**세트 전체 리플레이.** 휴식 중 관측을 미리 처리하고 영상 모델을 해제한 뒤 메시 모델을 로드해 메모리 사용이 겹치는 구간을 줄였다. 완성된 세트 7개의 생성 시간은 41.12~153.95초, 중앙값 **61.88초**였다. 이 7개는 모두 단안 기반 인체 추정으로 완성됐다. [세트별 프레임 수와 시간](reproduction/reference-summary.json)

## 실행과 검증

새 보드에는 별도 오프라인 배포 묶음의 가중치, QNN 컨텍스트·라이브러리, ARM64 컨테이너 이미지와 음성 런타임이 필요하다. 이 Git 저장소에는 앱 소스, 모델 명세, 설치 스크립트, 벤치마크와 최종 영상을 담았다. 보드 설치 위치는 `/home/ubuntu/final_project`다. [설치·배선·보정 매뉴얼](docs/board-manual.md) · [모델 출처](exercise-agent-rubikpi/payload/THIRD_PARTY.md)

배포가 끝난 보드에서는 다음 명령으로 세션을 시작한다. 브라우저에서 `http://<보드-IP>:8090`을 열고 운동을 선택한다. 종료 시 같은 스크립트에 `stop`을 전달한다.

```bash
bash exercise-agent-rubikpi/local/session.sh start
```

카메라 없이 반복 판정을 확인하려면 저장소 루트에서 실행한다.

```bash
python3 reproduction/check_counts.py
```
