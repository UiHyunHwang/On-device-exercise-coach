# Rubik Pi 3 발표 슬라이드 개정안

첨부 슬라이드 6쪽 *Everything on the Rubik Pi Board*의 표 8행, 기술 카드 4개, 수치 카드 5개와 각주를 검토했다. 기준일은 2026-12-02 UTC다. Rubik Pi 3에서 현재 작업 트리의 코드·가중치·런타임으로 측정했다. 발표와 데모를 합쳐 10분이므로 §1은 화면에 넣을 영문 원고로, §2–4는 발표자 노트와 재현 자료로 구성했다. 과제 공지

## 1. PPT에 옮길 원고

**제목**　On-device workout coaching on Rubik Pi 3
**부제**　Live rep counting, 3D replay and spoken coaching on one board

### 왼쪽 표 · Model, precision and processor

| Task | Deployed model or algorithm | Precision | Processor |
|---|---|---|---|
| Person detection | YOLOX-Tiny | W8A8 · QNN | Hexagon HTP |
| Live pose · balanced | RTMPose-L + HRNet-W32 check | FP32 + W8A16 | CPU · 4 threads + HTP |
| Live pose · realtime | HRNet-W32 | W8A16 · QNN | HTP |
| Rep decision | Filtered elbow/knee angle + state machine | Floating-point geometry | CPU |
| Replay observations / registration | RTMW whole-body / PPHumanSeg | FP32 · ONNX Runtime | CPU · on demand |
| 3D reconstruction | InstantHMR-M backbone → fit head → MHR | W8A16 → selective INT8 → FP32 | HTP → CPU → CPU |
| Mesh and display | Skinning / rasterization | FP32 OpenCL / GLES shaders | Adreno 643 + CPU preparation |
| AI coach | Qwen3.5-2B | Q5_K_M · GGUF | CPU · 2 threads |
| Speech input / output | Whisper base.en / Piper Ryan medium | q5_1 / FP32 | CPU · 2 / 1 threads¹ |

¹ Piper의 1은 ORT intra-op 스레드 설정이다. 두 CPU 스레드 수를 더해 시스템 전체 스레드 수로 해석하지 않는다. HTP는 이 보드에서 QNN이 사용하는 Hexagon 가속기다.

### 오른쪽 카드 · Edge-AI techniques

| 제목 | 영문 본문 |
|---|---|
| Parallel pose checks | CPU pose and HTP validation share a crop. A second FP32 pass checks disagreements. |
| Reuse across frames and stages | Reuse boxes and verified live keypoints. Track detail between keyframes. |
| Schedule work around the workout | Record during exercise. Precompute set 1 replay observations during rest and after the workout. |
| Split reconstruction across processors | Pipeline HTP features and a selective-INT8 CPU head. Batch skinning on Adreno. |
| Start speech before the reply ends | Keep one prior voice turn, prefill while idle, and send the first complete word to Piper. |

**발표자 메모.** 기존 네 번째 카드의 *Resource isolation*은 아래 각주로 옮긴다. *App and LLM share cores 4–7. The host voice worker uses cores 6–7.* 두 컨테이너가 같은 코어 집합을 쓰므로 서로 전용 코어를 확보한다는 표현은 부정확하다. 라이브 검출과 각도 판정, 손·발 상세 추정과 3D 보정의 실행 시점은 §3에 있다. [Compose](../exercise-agent-rubikpi/compose.yaml) · [음성 서비스](../exercise-agent-rubikpi/local/exercise-agent-voice@.service)

### 하단 카드 · Remeasured on Rubik Pi 3

새로 잰 값만 한 줄에 놓으려면 다음 다섯 개를 사용한다. 전체 3D 생성 시간을 보여줄 때는 §2의 새 스쿼트 실측에서 녹화 길이와 요청 후 대기 시간을 함께 옮긴다. 보정 오차에는 보관 결과임을 표시한다.

| 큰 숫자 | 영문 라벨 |
|---|---|
| **111.33 / 22.58 ms** | Pose call · balanced / realtime |
| **96.77 / 123.99 s** | 4-rep 3D replay · request to ready, sets 1 / 2 |
| **7.21 tok/s** | LLM decode · CPU |
| **5.48 s** | LLM request to first visible text |
| **0.99 / 0.95 µs** | Rep decision per angle · squat / push-up |

**하단 영문 각주**　*Pose: same static crop, 10 calls per mode. Replay: two distinct 4-rep sets (52.31 / 38.36 s of footage), one run per set. LLM: 152 prompt tokens, 66 generated, model loaded, empty prompt cache, median of 3 runs. Rep decision: recorded angles, CPU only.*

동일 이미지의 자세 추정 한 번, 4회 세트의 리플레이가 준비되기까지의 시간, LLM이 첫 글자를 내기까지의 시간은 각각 다른 구간이다. 이 값을 역수로 바꿔 실제 운동 FPS로 표시하거나, 첫 텍스트를 스피커에서 소리가 난 시간으로 표시하면 측정 의미가 달라진다.

### Evaluation & Results에 옮길 최적화 비교

보드 구성 슬라이드에는 위 다섯 카드를 유지한다. 평가 슬라이드에는 아래 첫 두 줄로 **어떤 변경이 같은 입력에서 얼마나 걸리는 시간을 줄였는지** 보여준다. 출력 길이 실험을 발표할 때만 세 번째 줄을 *Experiment*로 표시한다.

| Status | Slide text | Comparison |
|---|---|---|
| Implemented | **13.6% less time per balanced pose call** | 308.6 → 266.6 ms median · serial 3-thread CPU + HTP → parallel 4-thread CPU + HTP · identical keypoints and rep events on the tested frames |
| Implemented | **72.0% less transcription time** | 4.96 → 1.39 s median · duration-based Whisper context · identical transcripts in 10 paired runs |
| Experiment | **52.0% less time to generate the full reply text** | 15.22 → 7.31 s median · shorter instruction + 64-token cap · three matched prompts, one seed, LLM only |

**영문 발표 메모.** “We replayed the same push-up frames to compare pose implementations and the same five recordings to compare speech recognition. For the language model, a 64-token cap alone cut off five of six answers. With a 25-word instruction, all six finished naturally. The deployed limits are still 160 tokens during exercise and 320 otherwise.”

**출력 상한을 묻는 경우.** “We saw occasional slowdowns, but their position shifted even with identical output. We tested 64 tokens because it fit all six short answers.” 같은 320토큰 출력에서 가장 느린 32토큰 구간은 136→168번째와 281→313번째였다. [토큰별 실측](../reproduction/llm-token-arrivals.jsonl)

세 번째 줄의 시간은 시드 42의 세 질문을 비교한 값이고, 종료 여부는 시드 17과 42를 합친 여섯 답변에서 확인했다. 생성 속도는 약 7.3 tok/s였다. 기존 하단 카드의 7.21 tok/s와 5.48초는 입력 152·출력 66토큰을 고정한 별도 시험이다. 첫 가시 텍스트, 첫 PCM, 답변 텍스트 완료는 발표에서도 각각 구분한다. [단계별 근거와 시스템 설계](optimization-evidence.md) · [길이 실험 36회 원자료](../reproduction/llm-output-cap.jsonl)

## 2. 기존 수치 다섯 개의 판정과 측정 원자료

| 기존 카드 | 최종본에서 확인한 값 | PPT에서 수정할 부분 |
|---|---|---|
| **0.13 px** stereo reprojection RMS | 현재 배포 보정 파일에 **0.134550303 px**. 학습 24쌍의 stereo RMS이며 별도 6쌍의 정렬 후 수직 편차는 중앙값 0.0478 px, p95 0.1653 px. 실행 설정과 제출 시드는 같은 보정 ID `7e7498051957cf58`이다. 원래 30쌍의 코너 또는 사진이 없어 이번에 보정을 다시 풀지는 못했다. | 보관 수치를 남긴다면 *0.135 px · stored checkerboard calibration RMS (24 training pairs)*. 운동 관절이나 3D 깊이 정확도로 표기하면 안 된다. |
| **62 → 53 s** 3D replay per 4-rep set | 새 balanced 운동에서 요청부터 재생 가능까지 **96.77 s / 123.99 s**, 녹화 구간 52.31 / 38.36 s. 세트별 1회. | *4-rep 3D replay · request to ready (sets 1 / 2)*. 서로 다른 영상이고 첫 세트만 관측을 선처리하므로 화살표나 개선율을 넣지 않는다. |
| **7.1 tok/s** LLM generation | 새 보드 실행 3회 **7.263 / 7.207 / 7.195 tok/s**. 중앙값 **7.21 tok/s**. 서버가 보고한 decode 속도다. | 7.21로 교체. 입력 처리까지 합친 처리량으로 표기하지 않는다. |
| **10.0 s** first token | 같은 3회에서 요청 직전부터 공백이 아닌 첫 SSE 텍스트가 도착할 때까지 **5.518 / 5.455 / 5.479 s**. 중앙값 **5.48 s**. | *Request to first visible text*로 교체. 기존 실험의 프롬프트 원문·로드 상태가 없어 10.0 → 5.48을 최적화 배수로 제시하지 않는다. |
| **1.8 µs** rep decision per frame | 최종 판정 함수에 기록 각도를 입력한 결과 스쿼트 **0.994 µs**, 푸시업 **0.953 µs**. 반올림한 카드 값은 **0.99 / 0.95 µs**. | *Rep decision per angle*로 교체. 이미지 처리, 필터링과 관절각 계산은 타이머 밖이다. |

보정 근거는 [배포 보정 파일](../exercise-agent-rubikpi/seed-runtime/stereo_calibration.json)과 [보정 코드](../exercise-agent-rubikpi/payload/exercise_agent/stereo_calibration.py)다. 이전 세션의 리플레이 근거는 보드 세트 1 상태(보드 로컬 기록)와 세트 2 상태(보드 로컬 기록)다. 개인 운동 기록 링크는 측정한 보드 작업 폴더 기준이다.

### 새 스쿼트 실측 · 2026-12-02, balanced, 4회 × 2세트

앱에 저장된 세션 `059b594d692a42d590e8eb41bc997942`의 실측이다. 설정 휴식은 30초였다. 1세트는 사용자가 생성을 요청했고, 녹화만 돼 있던 2세트는 같은 앱에서 따로 생성했다. 두 세트 모두 완성된 리플레이의 중간 프레임을 앱에서 JPEG로 받아 디코드했다.

| 지표 | 세트 1 | 세트 2 |
|---|---:|---:|
| 카운트 · 목표 깊이 / 얕지만 인정 / 무효 | 2 / 2 / 4 | 4 / 0 / 0 |
| 유효한 각도 / 저장한 포즈 | 129 / 130 | 121 / 132 |
| 전체 포즈 갱신률 / 유효 각도 갱신률 | 2.46 / 2.44 Hz | 3.44 / 3.15 Hz |
| 유효 각도 사이 최장 공백 | 0.98 s | 1.47 s |
| 리플레이 대상 구간 길이 | 52.31 s | 38.36 s |
| 원본 이미지 → 추론 이미지 → 생성 프레임 | 742 → 522 → 1309 | 538 → 382 → 960 |
| 요청 → 재생 가능 | **96.77 s** | **123.99 s** |
| 워커 시작 전 준비 대기 | 30.85 s | 0.01 s |
| 워커 총 처리 | 65.12 s | 123.27 s |
| 워커 내 양안 관측 준비 | 0.00 s | 70.78 s |
| 이미지 추론 | 30.80 s | 22.43 s |
| 접지 피팅 | 23.08 s | 20.62 s |
| 시간축 메시 생성·투영 | 5.14 s | 3.48 s |
| 좌우 시각차 10 ms 이내 / 매칭된 쌍 · 시각차 절댓값 중앙값 | 181/181 · 6.76 ms | 181/181 · 7.00 ms |
| 3개 이상 유효 3D 관절이 있는 관측 프레임 | 0 | 0 |
| 최종 스테레오 깊이 보정 적용 | 미적용 | 미적용 |

1세트는 준비 대기 30.85초 후 워커가 선처리 관측을 재사용했다. 그래서 워커 내부의 관측 준비 시간이 0.00초다. 2세트는 요청 후 양안 관측을 계산했다. 표에서 워커 내부 단계는 워커 총 처리에 포함되며, 전체 시간은 요청 시점부터 잰다. 두 세트의 영상 길이와 입력이 달라 두 시간의 차이를 선처리 효과로 해석할 수 없다.

**관절 끊김과 횟수.** 원본 포즈를 최종 판정기에 다시 넣어 앱의 세트별 이벤트(인정 4·4회, 무효 4·0회)를 재현했다. 유효하지 않았던 총 12프레임 모두 선택한 쪽의 발목 신뢰도가 0.35 미만이었다. 세트 2에서는 세션 경과 114.80–116.28초 사이에 유효 각도가 1.47초 비었다. 세트 1에서 인정되지 않은 네 동작 중 세 개는 최저각이 137.2°, 137.8°, 140.7°로 최소 깊이 135°에 닿지 않았다. 나머지 하나는 128.0°까지 내려갔지만 판정기가 임계각 아래 0.12초 유지 조건을 확인하지 못했다. 수동으로 센 실제 반복수는 별도로 제공되지 않았다.

좌우 시각차와 깊이 품질은 각각 검사한다. 최종 몸통 보정에는 신뢰할 수 있는 3D 관절이 3개 이상인 관측 프레임이 적어도 18개 필요하다. 세트별 상태와 관측 파일에서 적용 여부를 확인했다. 운동 이벤트(보드 로컬 기록) · 1세트 생성 결과(보드 로컬 기록) · 2세트 생성 결과(보드 로컬 기록) · [깊이 채택 기준](../exercise-agent-rubikpi/payload/exercise_agent/instanthmr_stereo.py)

### 이전 세션 비교 자료 · 약 18초 길이의 4회 스쿼트

| 구간 | 세트 1 | 세트 2 | 해석 |
|---|---:|---:|---|
| 저장한 주 카메라 이미지 → 실제 추론 이미지 → 표시 프레임 | 254 → 181 → 451 | 249 → 177 → 445 | 추론은 약 10 Hz, 표시는 25 Hz 시간축 |
| 이미지 추론 | 10.72 s | 10.37 s | 영상 디코드·검출·백본·헤드 경로 |
| 접지 피팅 | 16.03 s | 14.53 s | 두 보관 기록에서 가장 긴 단계 |
| 시간축 메시 생성·투영 | 1.79 s | 1.62 s | 메시는 한 번 생성해 표시할 때 재사용 |
| 요청 측 전체 생성 | 31.14 s | 28.62 s | `total_generation_seconds`. 미리 수행한 작업은 별도 |

**오늘 다시 실행한 구간.** 세트 2의 저장된 445프레임 피팅 입력을 최종 접지 워커로 세 번 처리했다. 프로세스 시작부터 파일 저장·종료까지 **16.774 / 8.599 / 8.504 s**, 중앙값 **8.60 s**였다. 세 번 모두 출력 자세 파라미터와 보관 결과의 최대 절대차는 **0**이었다. 첫 회가 길어 세 값을 함께 남긴다. 세트 1의 저장된 메시를 균등 간격 25프레임으로 골라 현재 Adreno 렌더러에 전달한 결과 JPEG 반환까지 중앙값 **27.84 ms**, p95 **28.77 ms**였다. 모델 로드, 원본 이미지에서의 추론, 네트워크 전송, 브라우저 표시는 렌더 타이머 밖이다. [접지 워커](../exercise-agent-rubikpi/payload/exercise_agent/instanthmr_contact.py) · [렌더러](../exercise-agent-rubikpi/payload/exercise_agent/gpu_renderer.py)

**스테레오가 실제로 쓰였는가.** 세트 1 보관 관측 파일에서 후보 91쌍의 좌우 시간차 절댓값 중앙값은 **15.97 ms**였다. 직접 삼각측량에 필요한 10 ms 이내 쌍은 **0/91**이었고, 최종 상태에도 직접 스테레오 깊이 사용이 꺼져 있다. 이 세트의 3D 출력은 보드에서 만든 인체 모델 추정 결과다. 보정판의 작은 RMS와 움직이는 사람의 깊이 제약 채택률은 서로 다른 질문에 답한다. 세트 1 관측 요약(보드 로컬 기록) · [삼각측량 채택 조건](../exercise-agent-rubikpi/payload/exercise_agent/smplx_observations.py)

**운동 FPS와 카운팅.** 저장된 관절 기록의 첫 시각부터 마지막 시각까지 `(기록 수−1)/시간차`로 계산하면 스쿼트 두 세트는 **3.88 / 4.10 Hz**, 푸시업 한 세트는 **2.53 Hz**였다. 기존 운동에서 기록된 포즈의 갱신률이다. 같은 기록을 이번에 최종 `Movement`에 재입력해 **4 + 4회**, **3회**를 재현했다. 앱의 저장 횟수와 비교한 결과이며 사람이 정답을 라벨링한 정확도 실험은 별도로 필요하다. µs 단위의 반복 판정을 줄여도 관절 입력이 없는 프레임은 복구되지 않는다. [운동 관찰·기록 루프](../exercise-agent-rubikpi/payload/exercise_agent/engine.py) · [반복 판정](../exercise-agent-rubikpi/payload/exercise_agent/movement.py)

## 3. 기존 모델 표와 기술 카드에서 빠진 내용

### 모델·정밀도·연산 장치 대조

| 기존 행 | 확인 결과와 발표 시 구분할 점 |
|---|---|
| Person detection | **유지.** YOLOX-Tiny의 `detector_w8a8.bin`을 QNN HTP v68에서 실행한다. W8A8은 가중치/활성값 비트 수다. 매 프레임 전체 사람을 다시 검출하지 않는다. |
| Live 2D pose estimation | **3 → 4스레드.** balanced의 실제 생성 지점은 `PrecisionPose(root, threads=4)`다. FP32 RTMPose-L CPU 경로와 검증용 NPU가 겹쳐 실행된다. ORT의 일반 도우미 함수 기본값 3을 여기에 적용하면 틀린다. |
| Pose cross-check | **역할 확장.** HRNet-W32 W8A16은 balanced의 독립 검증기이자 realtime의 주 모델이다. 조건부 좌우 반전 재검증은 RTMPose-L로 수행한다. 반복수를 확정하는 것은 두 모델 다음의 CPU 상태 머신이다. |
| 3D body backbone | **유지.** InstantHMR medium fit1, W8A16 QNN HTP. 모델당 한 사람의 단일 크롭에서 특징을 얻고 변환된 특징을 CPU 헤드에 전달한다. |
| Fit head / body | **분리 표기.** 최종 ONNX 헤드의 `MatMulInteger` 연산 35개와 `DynamicQuantizeLinear` 28개를 확인했다. 선택된 선형층만 동적 INT8이며 출력·운동학은 부동소수점이다. 특징은 검증 시와 동일하게 FP16을 거쳐 FP32로 전달한다. MHR 기준 body는 ORT CPU FP32, 접촉·스테레오 피팅 워커는 PyTorch CPU다. |
| Skinning & render | **정밀도 범위 수정.** FP32는 OpenCL 스키닝에 해당한다. CPU가 관절 변환·정점 준비를 분담하고, GLES가 래스터화하며 프래그먼트 셰이더는 `mediump`다. 저장 정점 및 이미지 투영 좌표는 FP16, 관절 배열은 FP32다. |
| AI coach | **유지.** 실제 Compose는 Qwen3.5-2B Q5_K_M GGUF, CPU 생성 2·프롬프트 2스레드, GPU offload 0, 단일 슬롯, 문맥 창 4096이다. 디스크에 함께 있는 4B를 선택하지 않는다. 음성 상담의 직전 한 쌍 이력 제한과 모델의 최대 문맥 창은 다른 설정이다. |
| Speech in / out | **모델명·스레드 명시.** 통합 음성 경로는 영어 Whisper base.en q5_1, CPU 2스레드와 Piper VITS en_US-ryan-medium, ORT CPU intra/inter 1이다. Piper 그래프에서 부동소수점 초기화 텐서 363개가 FP32였다. 정수 인덱스·상수도 포함된다. Piper 미설치 시 구성된 Flite 대체 경로가 있다. |
| 기존 표에서 빠진 모델 | **RTMW whole-body**는 CPU FP32에서 얼굴·손·발을 포함한 COCO 133점을 얻는 리플레이 상세 관측 경로다. **PPHumanSeg**는 사용자 신체 등록 시의 실루엣용 FP32 모델로 ORT CPU 2스레드를 쓴다. 두 모델 모두 운동 중 매 프레임의 횟수 판정에 필요하지 않다. |

근거는 [최종 가속기 선택](../exercise-agent-rubikpi/payload/exercise_agent/accelerators.py), [가속기 구성](../exercise-agent-rubikpi/seed-runtime/accelerators.json), [InstantHMR 모델 명세](../exercise-agent-rubikpi/models/instanthmr/manifest.json), [3D 모델 실행](../exercise-agent-rubikpi/payload/exercise_agent/instanthmr_runtime.py), [RTMW](../exercise-agent-rubikpi/payload/exercise_agent/wholebody.py), [신체 등록](../exercise-agent-rubikpi/payload/exercise_agent/body_measure.py), [음성 세션](../stt_and_tts/exercise_voice.py)이다.

### 입력에서 출력까지 단계별 최적화

| 단계 | 실제로 줄이는 작업과 품질을 지키는 조건 | 구현 근거 |
|---|---|---|
| 1. 카메라 취득 | 프리뷰·운동·보정 등 수요에 따라 카메라를 깨운다. GStreamer JPEG appsink는 프레임 하나만 대기시키고 밀리면 오래된 프레임을 버린다. 카메라별 최신 번호·PTS·프레임 나이를 전달하고 앱은 중복 번호를 디코드하기 전에 거른다. 최근 48패킷은 매칭·녹화에 이용한다. | [카메라 서버](../exercise-agent-rubikpi/camera/camera.py) · [수신 버퍼](../exercise-agent-rubikpi/payload/exercise_agent/camera.py) |
| 2. 사람 검출·크롭 | W8A8 HTP 세션과 출력 버퍼를 재사용한다. 라이브에서는 약 0.6초마다 사람을 다시 검출하고 중간 프레임은 선택한 사람의 상자를 쓴다. 세션·화면 상태 변경 시 추적 상태를 초기화한다. | [NPU 런타임](../exercise-agent-rubikpi/payload/exercise_agent/npu.py) · [검출 주기](../exercise-agent-rubikpi/payload/exercise_agent/engine.py) |
| 3. 2D 포즈 | balanced는 입력 크기가 맞으면 한 번 계산한 크롭·정규화를 공유하고 CPU RTMPose와 HTP HRNet을 병렬 실행한다. 같은 프레임의 결과를 합친다. 양쪽 점수가 충분하면서 각도 차이 15° 초과 또는 관절 위치 차이가 크면 FP32 반전 추론을 추가한다. 재검증이 어긋난 관절은 점수를 내려 카운터에서 제외한다. realtime은 HTP 단독 경로다. | [병렬 검증·flip](../exercise-agent-rubikpi/payload/exercise_agent/precision.py) |
| 4. 각도·횟수 | 신뢰도·화면 경계·신체 방향을 확인하고 사용할 팔/다리를 선택한다. One Euro 필터 후 팔꿈치/무릎 각도와 시각만 상태 머신에 넣는다. 짧은 가림 동안 운동 진행은 보존하되 자세 유지 시간은 새 관측부터 센다. 근접한 두 실제 관측 사이에서만 임계각 통과 시각을 보간한다. 완료 이벤트에 LLM 지연이 개입하지 않는다. | [필터·판정 규칙](../exercise-agent-rubikpi/payload/exercise_agent/movement.py) |
| 5. 신체 등록·세트 녹화 | 등록할 때만 192×192 실루엣을 계산한다. 운동에서는 자세 결과와 원래 JPEG·양쪽 시각을 독립 저장해 재인코딩을 피한다. 중복 패킷·저장량 제한이 있다. 기본 InstantHMR 구성에서는 운동 중의 별도 whole-body 상세 워커를 끈다. 첫 세트의 관측은 선처리하고 후속 세트는 요청 시 준비한다. | [신체 측정](../exercise-agent-rubikpi/payload/exercise_agent/body_measure.py) · [녹화](../exercise-agent-rubikpi/payload/exercise_agent/replay_capture.py) · [워커 선택](../exercise-agent-rubikpi/payload/exercise_agent/engine.py) |
| 6. 휴식 중 선처리 | 선처리 대상은 **첫 번째 세트**다. 세트가 닫힌 뒤 휴식과 운동 종료 후에 관측을 준비한다. 휴식 종료 1.5초 전에는 새 작업을 양보한다. 라이브 추론과 선처리의 공유 잠금, 일시정지·상담 상태를 확인한다. 비싼 작업을 미리 해 리플레이 요청 후 대기를 줄이는 구조다. | [휴식 스케줄러](../exercise-agent-rubikpi/payload/exercise_agent/replay_prefetch.py) |
| 7. 스테레오·상세 관측 | 시각·세트·epoch로 쌍을 만들고 동작 변화가 큰 구간을 더 촘촘히 표본화한다. 좌우 뷰 병렬 처리, 주기적 검출, 키프레임의 RTMW·정밀 포즈, 중간 프레임의 광류 추적을 결합한다. 라이브 JPEG·모델·크롭이 일치할 때만 검출 상자와 관절 출력을 재사용한다. 세트 1에서 실제 NPU 결과 23회, CPU 결과 13회를 재사용했다. 캐시는 보정·관측 정책·코드·입력 기록의 식별값을 검증한다. | [관측](../exercise-agent-rubikpi/payload/exercise_agent/smplx_observations.py) · [샘플링](../exercise-agent-rubikpi/payload/exercise_agent/replay_speed.py) · [캐시 검증](../exercise-agent-rubikpi/payload/exercise_agent/replay_observation_cache.py) |
| 8. 3D 이미지 추론 | 보정 remap을 준비하고 balanced에서 연속 구간당 약 10 Hz로 이미지를 선택한다. 리플레이 검출 상자는 동일 구간에서 약 0.25초 재사용한다. 코어 4의 디코드·HTP 백본과 코어 5–7의 3스레드 CPU 헤드를 깊이 2 큐로 겹친다. 선택적 INT8을 적용하고 특징의 반올림을 유지한다. | [생산자·소비자](../exercise-agent-rubikpi/payload/exercise_agent/replay_pipeline.py) · [모델 실행](../exercise-agent-rubikpi/payload/exercise_agent/instanthmr_runtime.py) |
| 9. 시간축·접지·깊이 | 체형을 고정하고 자세·이동을 연속 구간 안에서만 평활화·25 Hz 보간한다. 세트 변경, 누락, 0.2초 초과 공백에서는 끊는다. 스쿼트 접지는 관련 정점 부분집합과 2스레드 워커를 사용하고 손실 개선이 정체되면 조기 종료할 수 있다. 조건이 맞으면 접지·스테레오가 워커를 공유한다. 동기화·신뢰도·재투영·검증 기준을 통과한 보정만 반영한다. | [재구성](../exercise-agent-rubikpi/payload/exercise_agent/instanthmr_worker.py) · [접지](../exercise-agent-rubikpi/payload/exercise_agent/instanthmr_contact.py) · [스테레오 보정](../exercise-agent-rubikpi/payload/exercise_agent/stereo_refinement.py) |
| 10. 메시·표시 | 같은 체형의 기준 메시와 변환 상수를 재사용한다. 중립 자세에서 ORT 기준과의 최대차가 1e−4 이내일 때 OpenCL FP32 스키닝을 16프레임 배치로 실행한다. 실패 시 기준 CPU body를 사용한다. 정점·투영 배열은 FP16 저장. 전용 EGL 스레드가 GLES 프레임을 렌더하고 CPU가 JPEG를 만든다. | [메시 캐시](../exercise-agent-rubikpi/payload/exercise_agent/mesh_acceleration.py) · [배치·검증](../exercise-agent-rubikpi/payload/exercise_agent/instanthmr_worker.py) · [GLES](../exercise-agent-rubikpi/payload/exercise_agent/gpu_renderer.py) |
| 11. 메모리·코어 관리 | ORT 스레드 수와 spin 대기를 제한한다. 이미지를 처리한 뒤 검출기·이미지 모델·remap을 해제하고 MHR body를 필요 시 로드한다. 출력 프레임 수로 필요한 시스템 가용 메모리를 추정한다(2560 MiB + 프레임 4개당 약 1 MiB, 상한 3072 MiB, 최대 35초 대기). LLM은 idle 25초 후 절전할 수 있다. 측정 당시 활성 swap은 0이었다. | [메모리 조건](../exercise-agent-rubikpi/payload/exercise_agent/replay_memory.py) · [Compose](../exercise-agent-rubikpi/compose.yaml) |
| 12. 음성 입력 | 녹음 중 Piper 워커를 준비하고 상담 모드에서는 LLM도 깨운다. 키를 놓으면 mono WAV를 영어 Whisper로 음성을 인식한다. 음성 길이에 맞춘 encoder context(384–1500), beam 3을 쓴다. 과도하게 길거나 같은 문구가 반복된 경우에만 원본 음성을 전체 문맥·타임스탬프로 다시 인식한다. | [STT](../stt_and_tts/stt.py) · [PTT 처리](../stt_and_tts/exercise_voice.py) |
| 13. LLM | Q5_K_M, 2스레드, 1슬롯을 사용한다. 음성 상담은 직전 질답 한 쌍을 선택하고 대기 중 확정된 프롬프트 접두사를 64토큰 단위로 미리 계산한다. 재생성 워커와 상담 상태를 확인하며 배치 사이에 슬롯을 양보한다. 단순 질문은 직접 답변을 스트리밍하고 도구·추론이 필요한 질문은 별도 경로로 처리한다. 최대 응답 길이는 운동 중 160토큰, 그 외 320토큰으로 둔다. | [이력 선택](../exercise-agent-rubikpi/payload/exercise_agent/chat_prompt.py) · [프롬프트 사전 계산](../exercise-agent-rubikpi/payload/exercise_agent/consult_prefill.py) · [응답 경로](../exercise-agent-rubikpi/payload/exercise_agent/coach.py) |
| 14. TTS·재생 | 스트리밍 응답에서 첫 완성 단어가 확정되는 즉시 Piper에 넘긴다. 이후에는 문장부호나 단어 묶음 경계에서 나눠 합성한다. 하나의 재생 스트림에 16비트 mono PCM을 쓴다. 첫 토큰 조각이 단어 일부면 경계까지 기다린다. | [텍스트 전달](../stt_and_tts/exercise_voice.py) · [음성 청크·PCM](../stt_and_tts/piper_worker.py) |
| 15. 사용자 화면·주변장치 | 브라우저 MJPEG는 페인팅 중 최신 대기 프레임만 남겨 표시 지연 누적을 줄인다. SPI LCD는 표시값이 바뀔 때만 다시 전송하며 카운트다운과 일반 상태의 폴링 간격을 다르게 둔다. 운동 숫자·시작 신호는 같은 세트 상태를 읽는다. 운동 음성 큐는 세트 상태가 바뀌었거나 5초가 지난 안내를 버리고, 횟수 안내 동안 배경음악을 낮춘다. | [MJPEG 표시](../exercise-agent-rubikpi/payload/web/mjpeg.js) · [LCD](../peripheral/lcd_status.py) · [안내 큐](../exercise-agent-rubikpi/payload/exercise_agent/app.py) |

## 4. 측정 조건과 재현 방법

보드는 장치 트리에서 `Thundercomm, Inc. RUBIK Pi 3`, GPU 드라이버에서 `Adreno (TM) 643`을 확인했다. 운영체제는 Ubuntu 24.04.5 LTS aarch64다. 기준 체크아웃은 `916c59b4`이며 **미커밋 최종 변경까지 포함한** 측정이다. 실제 CPU 추론 코드와 제출 사본의 `payload/exercise_agent` 소스를 대조했다. 현재 모델 파일의 SHA-256도 대조해 활성 Qwen 2B, InstantHMR 백본·선택적 INT8 헤드·기준 body가 각 명세와 일치함을 확인했다. 라이브 사용자의 동시 운동·음성 부하를 재생하지 않고 각 벤치마크를 순서대로 실행했다. [모델 식별값](../exercise-agent-rubikpi/llm-model-manifest.json) · [3D 가중치 식별값](../exercise-agent-rubikpi/models/instanthmr/manifest.json)

아래 예시는 배포를 마친 보드에서 실행한다. 작업 트리에서는 `exercise-agent-rubikpi`가 보이는 프로젝트 루트, 제출 사본에서는 `source code`를 현재 디렉터리로 둔다. 개인 세션 기록으로 한 실험은 해당 입력이 있는 보드에서 재현할 수 있다. 새 세션을 쓰면 ID와 측정값도 달라진다. [배포·실행 매뉴얼](board-manual.md)

### 4.1 준비와 2D 포즈

호스트에서 컨테이너와 같은 모델 경로 구조를 가리키는 임시 디렉터리를 만든다. 아래 절의 명령은 같은 Bash 셸을 사용한다.

```bash
B=$(realpath exercise-agent-rubikpi)
W=$(mktemp -d)
R="$W/runtime-root"
mkdir "$R"
ln -s "$B/state/runtime" "$R/runtime"
ln -s "$B/models" "$R/models"
for name in exercise_agent web vendor .venv .avatar-venv; do
    ln -s "$B/payload/$name" "$R/$name"
done
export PYTHONPATH="$B/payload"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
export LD_LIBRARY_PATH="$B/state/runtime/qnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ADSP_LIBRARY_PATH="$B/state/runtime/qnn/dsp"
bench=reproduction/compare_pose.py
test -f "$bench" || bench="submission/source code/$bench"
taskset -c 4-7 "$R/.venv/bin/python" "$bench" --root "$R"
```

공통 입력은 제출 웹 이미지 `squat-athlete.webp`를 720×480으로 리사이즈한 뒤 사용한 고정 상자 `[100, 10, 620, 475]`다. 모드별 1회 준비 실행 후 10회 측정하고 17개 관절의 모양과 유한성을 검사했다. balanced 범위 **104.43–129.17 ms**, realtime **22.22–23.37 ms**. 모델이 반환하는 호출 시간에 사람 검출·카메라·웹 화면은 포함되지 않는다. [실행 스크립트](../reproduction/compare_pose.py)

### 4.2 LLM 생성 및 첫 텍스트

측정 당시 앱과 분리한 로컬 포트에서 실제 배포 바이너리를 실행했다. 각 회마다 프로세스를 새로 띄워 health가 준비된 뒤 시작했다. 프로세스 시작·가중치 로딩은 제외했고, 세 회 모두 서버 타이밍의 `cache_n=0, prompt_n=152, predicted_n=66`을 확인했다. 아래 입력은 길이를 맞춘 고정 영어 프롬프트다. 66토큰 고정을 위해 EOS를 무시하므로 자연스러운 답변 길이 실험과 구분한다.

```bash
cat > "$W/llm_probe.py" <<'PY'
import time
import json
import sys
import requests

url = "http://127.0.0.1:18081"
for attempt in range(250):
    try:
        if requests.get(url + "/health", timeout=1).ok:
            break
    except requests.RequestException:
        pass
    time.sleep(.2)
else:
    sys.exit("Server did not become ready")

prompt = ("You are a fitness coach on a local device. Give a short practical tip "
          "for keeping both feet stable during a bodyweight squat. " * 12)
tokens = requests.post(url + "/tokenize", json={"content": prompt, "add_special": False}).json()["tokens"][:152]
body = dict(prompt=tokens, n_predict=66, temperature=0, seed=42, ignore_eos=True,
            cache_prompt=False, stream=True)
start = time.perf_counter()
first = None
with requests.post(url + "/completion", json=body, stream=True, timeout=180) as response:
    response.raise_for_status()
    for line in response.iter_lines(chunk_size=1):
        if not line.startswith(b"data: {"):
            continue
        item = json.loads(line[6:])
        if first is None and item.get("content", "").strip():
            first = time.perf_counter() - start
        if "timings" in item:
            t = item["timings"]
            assert (t["cache_n"], t["prompt_n"], t["predicted_n"]) == (0, 152, 66)
            print(round(first, 4), t["predicted_per_second"])
PY
# 사용하지 않는 로컬 포트 18081에서 실행한다.
for trial in 1 2 3; do
    taskset -c 4-7 "$R/runtime/llama-b12651/llama-server" \
        -m "$R/models/Qwen3.5-2B-Q5_K_M.gguf" --host 127.0.0.1 --port 18081 \
        -c 4096 -t 2 -tb 2 -np 1 -ngl 0 --jinja --reasoning off \
        --cors-origins localhost --poll 0 --n-predict 320 --sleep-idle-seconds 25 \
        > "$W/server-$trial.log" 2>&1 &
    server_pid=$!
    python3 "$W/llm_probe.py"
    kill "$server_pid"
    wait "$server_pid"
done
```

### 4.3 반복 판정

입력은 스쿼트 `d953532cdc964f7cab21fb1871730139`(70·72프레임), 푸시업 `7ad8907bcfbb4e868f090c6c4dd44c20`(39프레임)의 `state/data/poses/*.jsonl`이다. 세트마다 원래 운동 순서로 최종 필터·각도 코드를 한 번 통과시킨 뒤 `Counter.update`에 실제로 들어간 인수를 모았다. 다음에 타이머를 시작해 각도 판정만 반복했다. 단위는 **배치 경과시간 / 호출 수**이며 Python 루프와 세트당 카운터 초기화 비용을 포함한다. 스쿼트 배치 평균 범위는 0.992–0.997 µs, 푸시업은 0.950–0.955 µs였다.

```bash
taskset -c 4 "$R/.venv/bin/python" - "$B/state/data" <<'PY'
import itertools, json, statistics, sys, time
from pathlib import Path
import numpy as np
from exercise_agent.movement import Counter, Movement

data = Path(sys.argv[1])
for sid in ("d953532cdc964f7cab21fb1871730139", "7ad8907bcfbb4e868f090c6c4dd44c20"):
    info = json.loads((data/"sessions"/(sid+".json")).read_text())
    exercise = info["counter"]["rules"]["exercise"]
    rows = map(json.loads, (data/"poses"/(sid+".jsonl")).read_text().splitlines())
    groups = []
    for number, group in itertools.groupby(rows, key=lambda row: row["set"]):
        motion = Movement(exercise)
        original = motion.counter.update
        angles = []
        def capture(value, at, body_ok=True):
            angles.append((value, at))
            return original(value, at, body_ok)
        motion.counter.update = capture
        for row in group:
            motion.process(np.array(row["points"], np.float32), np.array(row["scores"], np.float32),
                           row["at"], row["size"][::-1])
        groups.append(angles)
        print(exercise, number, len(angles), motion.counter.total)
    def scan():
        for angles in groups:
            counter = Counter(exercise)
            for value, at in angles:
                counter.update(value, at)
    for _ in range(40):
        scan()
    batches = []
    for _ in range(7):
        begin = time.perf_counter_ns()
        for repeat in range(2000):
            scan()
        elapsed = time.perf_counter_ns() - begin
        batches.append(elapsed / (2000 * sum(map(len, groups))) / 1000)
    print("µs per angle", batches, statistics.median(batches))
PY
```

### 4.4 리플레이에서 새로 잰 두 구간

같은 입력으로 접지 워커를 세 번 별도 프로세스로 실행한다. `real` 시간을 기록하고, 결과는 임시 디렉터리에 쓴다.

```bash
sid=d953532cdc964f7cab21fb1871730139
A="$B/state/data/avatars/$sid"
for trial in 1 2 3; do
    time env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 taskset -c 4-7 \
        "$R/.avatar-venv/bin/python" -m exercise_agent.instanthmr_contact \
        --root "$R" --input "$A/set-2/contact-input.npz" --output "$W/contact-$trial.npz"
done
"$R/.venv/bin/python" - "$A/set-2/contact-output.npz" "$W"/contact-*.npz <<'PY'
import numpy as np, sys
with np.load(sys.argv[1]) as saved:
    for file in sys.argv[2:]:
        with np.load(file) as new:
            print(file, abs(new["params"] - saved["params"]).max())
PY

taskset -c 4-7 "$R/.venv/bin/python" - "$A/replay-instanthmr-v7.npz" <<'PY'
import sys, time, numpy as np
from exercise_agent.gpu_renderer import GpuRenderer
with np.load(sys.argv[1]) as data:
    vertices, faces, reliable = data["vertices"], data["faces"], data["reliable"]
renderer = GpuRenderer()
renderer.ready.result(12)
ms = []
for index in [0, *np.linspace(0, len(vertices)-1, 25, dtype=int)]:
    start = time.perf_counter()
    jpeg = renderer.render(vertices[index], faces, 0, 10, 1, bool(reliable[index]))
    ms.append(1000 * (time.perf_counter() - start))
    assert jpeg.startswith(b"\xff\xd8")
print(renderer.name, "median/p95 ms", np.percentile(ms[1:], [50, 95]))
PY
```

### 4.5 기존 두 지표를 동일 조건으로 다시 얻는 방법

**보정 RMS.** 현재 파일에는 행렬과 집계 결과가 보존돼 있다. 보드 보정 화면에서 8×6 내부 코너·75 mm 격자의 보정판을 안내 자세대로 30쌍 촬영하면 새 값을 얻을 수 있다. 원본 `00-corners.json`부터 `29-corners.json`이 있으면 아래처럼 현재 solver로 당시 입력도 다시 풀 수 있다. 앞 24쌍으로 내부 파라미터와 stereo RMS를 계산하고 뒤 6쌍으로 검증한다. 사진만 있는 경우 같은 코드의 `findChessboardCornersSB`와 좌우 코너 순서 정렬을 먼저 적용한다. [촬영·해결 코드](../exercise-agent-rubikpi/payload/exercise_agent/stereo_calibration.py)

```bash
# CORNERS_DIR은 한 번의 30쌍 촬영 결과가 들어 있는 디렉터리다.
"$R/.venv/bin/python" - "$CORNERS_DIR" <<'PY'
import json, sys, numpy as np
from pathlib import Path
from exercise_agent.stereo_calibration import solve
files = [Path(sys.argv[1])/f"{i:02d}-corners.json" for i in range(30)]
pairs = [[np.asarray(c, np.float32) for c in json.loads(f.read_text())["corners"]] for f in files]
print(solve(pairs)["metrics"])
PY
```

**4회 세트 전체 생성 시간과 prefetch 효과.** 동일한 원본 `camera0.mjpg`, `camera1.mjpg`, `index.jsonl`, 관절 기록, 보정 ID, 프로필이 필요하다. 일반 앱은 새 세션의 녹화를 읽어 세트별 전체 생성을 수행했다. 동일 첫 세트의 캐시 유무를 통제하는 A/B에는 읽을 수 있는 사본이 별도로 필요하다. 새 시험에서는 아래처럼 비교해야 한다.

1. 양쪽 카메라로 4회 스쿼트를 첫 번째 세트에 저장한다. 약 18초라는 길이뿐 아니라 동일 세트의 이미지·PTS·보정·모델을 두 실험에 사용한다. 동기화 조건을 만족한 스테레오 쌍이 충분한 세트를 고른다.
2. 같은 세션 사본 두 개를 준비한다. A에는 유효한 관측 캐시를 넣지 않고, B에는 같은 세트에서 선처리한 `board-observations.npz/json`을 넣는다. 양쪽 모두 기존 완성 리플레이와 피팅 결과가 없는 테스트 출력 위치를 쓴다. 프로필·`balanced`·부하·메모리 조건은 같게 둔다.
3. 각각 앱에서 같은 세트의 생성을 요청해 `ready`까지 잰다. 상태 파일의 `total_generation_seconds`, `stage_seconds.stereo_observations`, `stereo_observations.available/reused`, `source_frames`, `frames`를 기록한다. A는 관측을 새로 계산하고 B만 재사용했는지 확인한다. 동기화 부족으로 건너뛴 세트는 prefetch 효과 비교에서 제외한다.
4. A/B 순서를 번갈아 최소 3쌍 반복한다. B의 백그라운드 준비 시간과 요청 후 대기 시간을 따로 기록한다. 두 경로의 처리 프레임 수·최종 깊이 보정 적용 여부를 함께 보고한다. 측정이 끝나기 전에는 기존 화살표나 개선율을 다시 넣지 않는다. [리플레이 요청](../exercise-agent-rubikpi/payload/exercise_agent/avatar.py) · [관측 재사용 판단](../exercise-agent-rubikpi/payload/exercise_agent/instanthmr_geometry.py)
