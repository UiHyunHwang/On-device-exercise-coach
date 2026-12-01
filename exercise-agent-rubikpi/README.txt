Rubik Pi 운동 보조 시스템 전달 패키지
2026-11-29

대상: Rubik Pi 3, Ubuntu24.04 ARM64, CSI Camera Module3 두 대.
친구 AI 에이전트에게 AGENT_PROMPT.txt를 전달하세요.

빠른 설치
  sha256sum -c SHA256SUMS
  chmod +x setup-board.sh run.sh
  ./setup-board.sh
  sudo python3 install_camera.py
  ./run.sh run --rm --no-deps app .venv/bin/python deployment/smoke.py
  ./run.sh up -d
  ./run.sh ps

PC에서 접속
  ssh -L 18090:127.0.0.1:8090 <친구보드사용자>@<친구보드주소>
  브라우저: http://127.0.0.1:18090

구성
  image.tar                  검증한 ARM64 이미지. setup-board.sh에서 불러옵니다.
  Dockerfile, payload/       이미지 빌드 재료. Python 환경은 원본 ARM64 환경의 스냅샷입니다.
  models/                    현재 기능에 필요한 가중치. 구형 SMPL-X와 미사용 NPU 실험본 제외.
  seed-runtime/              앱 설정, llama 바이너리, QNN 런타임, 기존 스테레오 보정.
  calibration-archive/       원래 스테레오와 원래 장소 바닥 보정의 보관본.
  camera/                    호스트에서 실행할 Qualcomm 카메라 HTTP 브리지.
  licenses/                  QAIRT 라이선스와 고지. vendor 및 Python 배포물 고지도 보존.
  source-environment.json    원본 보드 OS와 CPU 구성, 보정 해시.
  source-packages.txt        원본 보드 설치 패키지 버전.
  validation.json            이 패키지의 실제 검증 결과와 한계.

설치 중 생성되는 항목
  hardware/                  친구 보드에서 추출하는 드라이버 라이브러리와 OpenCL ICD.
  compose.hardware.json      그 보드에 존재하는 GPU/NPU 장치 목록.
  state/                     실제 사용 중 변경되는 설정, 로그, 개인 운동 기록.
이 세 항목은 다른 보드로 복사하지 말고 목적지에서 생성합니다.

카메라를 그대로 가져갈 때
두 카메라의 상대 위치/각도/초점과 CSI 좌우 순서가 유지되면 스테레오 보정을 재사용할 수
있습니다. 지그를 분리하거나 방향을 바꾸면 재보정이 필요할 수 있습니다.
이동 후 체커보드 진단으로 재사용 여부를 확인하세요. 한 칸75mm, 내부 코너8x6입니다.
새 장소에서는 카메라 높이와 기울기가 바뀌므로 바닥 평면은 새로 측정하세요.
기존 바닥 보정은 보관만 하고 기본 활성화하지 않습니다.

실행 구조
호스트: Qualcomm cam-server + exercise-camera.service (8080)
Docker: LLM (8081, loopback) + 앱/운동/복기 (8090, 기본 loopback)
NPU: QNN HTP v68. GPU: Adreno GLES/OpenCL. CPU: 4-7, 총4개.
모든 연산은 보드에서 수행하며 PC/휴대폰은 화면 표시와 조작만 합니다.
Compose는 host network를 사용하므로 호스트의8080/8081/8090 포트가 충돌하면 안 됩니다.
카메라 서비스 설치는8080이 사용 중이면 멈추므로 기존 서비스를 먼저 확인하세요.
Qualcomm 드라이버와 cam-server는 Docker 이미지가 설치해 주지 않습니다.
같은 보드 OS 이미지/드라이버를 준비하고 source-packages.txt와 비교하세요.
Docker가 없으면 setup-board.sh는 Ubuntu 저장소의 docker.io와 docker-compose-v2를 설치합니다.

운영
  ./run.sh logs --tail=100 app
  ./run.sh logs --tail=100 llm
  ./run.sh down
  sudo systemctl stop exercise-camera
원래 사용자의 SSH키/계정/영상/대화/체형은 포함하지 않았습니다.
앱에는 로그인 기능이 없으므로 공개 인터넷에 노출하지 마세요.
UI의 스테레오 진단과 바닥 측정, 실제 운동 및 3D 복기까지 확인한 뒤 통합 완료로 판단하세요.
기존 실험의 복기 시간은 목적지 보드의 성능 보증이 아닙니다.

설치 공간
전달 tar와 압축 해제 폴더, Docker 레이어가 함께 존재하므로 최소25GB 이상의 여유를 권장합니다.
PC 공간이 부족하면 원본 보드에서 USB 저장장치 또는 친구 보드로 직접 복사하세요.

참고
Docker 장치/volume 설정: https://docs.docker.com/engine/containers/run/
Ubuntu 설치: https://docs.docker.com/engine/install/ubuntu/
