# Rubik Pi 3 운동 코치 구현 및 실행 매뉴얼

**완료 기준**은 새 Rubik Pi 3에서 두 카메라의 영상이 갱신되고, 한 세트의 반복 횟수가 웹과 LCD에 함께 표시되며, 보드의 마이크로 물은 질문에 스피커로 답하고, 방금 기록한 세트의 3D 리플레이를 재생하는 것이다. 순서대로 진행하면 장치 연결 문제와 모델·서버 문제를 시연 전에 구분할 수 있다. 보드 명령은 일반 사용자 `ubuntu`의 터미널에서 실행한다. PC에서 실행하는 명령은 별도로 표시했다.

## 1. 준비물과 설치 위치

| 준비물 | 이 프로젝트에 맞는 사양과 용도 |
|---|---|
| 연산 보드 | RUBIK Pi 3, QCS6490, ARM64, 보드용 Canonical Ubuntu 24.04. 참조 보드는 24.04.5 LTS, 커널 `6.8.0-1089-qcom`이다. 보드 전원 어댑터, 원격 설치를 위한 네트워크, 패키지 설치용 인터넷이 필요하다. |
| 카메라 | 표준 Camera Module 3(IMX708) 2개, 각 카메라에 맞는 Standard–Mini CSI 케이블 2개, 두 카메라를 한 위치에 고정할 지그. 보드 쪽 커넥터는 22핀이다. |
| 보정판 | 체스보드 **9×7칸**(내부 코너 8×6), 한 칸의 한 변 **75 mm**. 인쇄 후 실측해 축소 인쇄를 피하고 휘지 않는 판에 부착한다. |
| LCD | MSP2202 2.2인치 SPI TFT, ILI9341, 240×320, 점퍼선. 모듈의 VCC 허용 전압과 핀 실크를 확인한다. |
| 입출력 | 보드의 3.5 mm 잭에 연결할 4극 CTIA 헤드셋 마이크, 보드 출력용 헤드폰 또는 Bluetooth 스피커. 브라우저에는 키보드가 필요하다. |
| 저장 공간 | 소스 묶음 약 7 GiB와 Docker가 풀어 쓸 이미지, 촬영·재구성 공간을 확보한다. 설치 전 **20 GiB 이상 여유**를 권장한다. 녹화기는 디스크 잔여 공간이 3 GB 미만이면 영상 저장을 중단한다. |

제출 폴더의 `source code/` **내용**을 보드의 `/home/ubuntu/final_project/`에 둔다. 이 위치는 systemd 유닛과 제공된 음성 바이너리의 라이브러리 검색 경로에 사용된다. `source code/`를 한 단계 더 중첩하면 음성 소켓과 LCD 경로가 어긋난다. [제출 파일 안내](../README.md)

## 2. 전원을 분리하고 카메라와 LCD 연결

**CSI 카메라.** 보드 전원을 분리하고 CAM 커넥터 두 곳의 잠금쇠를 올린다. 보드 쪽 FPC의 접점이 보드 중앙을 향하도록 곧게 끼운 후 잠근다. 두 카메라가 같은 운동 공간을 보도록 가로로 고정한다. 관절을 측정할 몸의 옆면과 발·머리가 두 화면 안에 들어와야 한다. 나중에 카메라 한쪽을 잠시 가려 왼쪽 기준 영상인 채널 0과 보조 채널 1을 식별하고 지그에 표시한다. 지그가 바뀌면 7절에서 다시 보정한다. [제조사 CSI 연결 그림](https://www.thundercomm.com/rubik-pi-3/en/docs/rubik-pi-3-user-manual/1.0.0-u/peripherals-and-interfaces/csi/)

**SPI LCD.** 아래 가운데 열은 보드 **40핀 헤더의 물리 핀 번호**다. 보드의 1번 표식을 기준으로 같은 열은 1·3·5… 또는 2·4·6…으로 센다. 오른쪽 GPIO 번호는 Linux 칩 내부의 라인 오프셋이다. 프로젝트 드라이버는 DC에 26, RESET에 27을 전달한다. [실제 드라이버](../peripheral/lcd_display.py) · [MSP2202 데이터시트 3쪽](../peripheral/2.2inch_SPI_Module_datasheet.pdf)

| LCD 단자(모듈 핀) | Rubik Pi 3 물리 핀 | 용도 |
|---|---:|---|
| VCC (1) | **2** | 5 V 전원. 3.3~5 V 입력을 지원하는 MSP2202 기준 |
| GND (2) | **6** | 공통 접지 |
| CS (3) | **24** | SPI12 하드웨어 CS0 |
| RESET (4) | **18** | `/dev/gpiochip4` line 27 |
| DC/RS (5) | **16** | `/dev/gpiochip4` line 26, 명령/데이터 선택 |
| SDI/MOSI (6) | **19** | 보드 → LCD 데이터 |
| SCK (7) | **23** | SPI 클록 |
| LED (8) | **1** | 백라이트 3.3 V |
| SDO/MISO (9) | **21** | 읽기용. 화면 쓰기만 사용하는 이 데모에서는 생략 가능 |

데이터·제어 신호는 3.3 V다. 5 V는 이 모듈의 VCC에만 연결한다. SD 카드 단자는 사용하지 않는다. 소스의 `vs1003_output.py`는 과거의 독립 오디오 실험 드라이버이며 LCD와 핀 18을 공유한다. **통합 데모의 음성·음악 출력은 PipeWire**로 연결하므로 VS1003·LM386 배선을 추가할 필요가 없다.

선택적으로 기존 **VS1003B 단독 출력 실험**까지 재현할 때의 배선은 다음과 같다. LCD 상태 서비스를 중지하고 전원을 분리한 뒤 배선을 변경한다. VS1003B의 XRESET과 LCD RESET이 같은 핀이고 두 드라이버가 CS를 서로 다르게 제어하므로, 이 구성에서 두 드라이버를 동시에 실행하지 않는다.

| VS1003B P1 | 보드 물리 핀 | 신호 |
|---|---:|---|
| 1 / 4 | 26 / 37 | XCS(GPIO55) / XDCS(GPIO35) |
| 3 / 5 / 7 | 23 / 19 / 21 | SCLK / MOSI / MISO |
| 6 / 8 | 18 / 22 | XRESET(GPIO27) / DREQ(GPIO44) |
| 9·10 / 11·12 | 20 / 17 | GND / 3.3 V |

P3-1(MP3)은 LM386 입력, P3-2(AGND)는 증폭기 접지에 연결한다. LM386 전원은 5 V이며 증폭기 출력에 스피커를 연결한다. 헤드폰 GBUF는 접지로 사용하지 않는다. 이 선택 실험의 통신·오류 조건은 [VS1003B 드라이버](../peripheral/vs1003_output.py)에 있다.

## 3. Ubuntu와 보드 지원 패키지 준비

1. 새 보드에 OS가 없거나 다른 OS라면 PC에 Qualcomm Launcher를 설치한다. Development Kit에서 RUBIK Pi, OS에서 Ubuntu를 선택한다. Launcher 그림에 따라 보드를 EDL 모드로 연결하고 USB 펌웨어와 Ubuntu 이미지 플래시를 완료한다. 플래시는 대상 저장장치를 덮어쓰므로 기존 데이터가 필요한 보드는 먼저 백업한다. 이미 보드용 Ubuntu 24.04를 사용하는 경우 현재 설치에서 다음 단계로 진행한다. 첫 부팅 때 계정·암호와 네트워크를 설정하고 `hostname -I`로 보드 주소를 확인한다. [제조사 설치 절차](https://www.thundercomm.com/rubik-pi-3/en/docs/rubik-pi-3-user-manual/1.0.0-u/Update-Software/3.2.Flash-using-Qualcomm-Launcher/)
2. 보드의 터미널 또는 `ssh ubuntu@보드주소`에서 아래를 확인한다. 기종은 `Thundercomm, Inc. RUBIK Pi 3`, 아키텍처는 `aarch64`, OS 버전은 `24.04`여야 한다.

```bash
tr -d '\0' < /proc/device-tree/model; echo
uname -m; uname -r
cat /etc/os-release
df -h /home/ubuntu
```

3. **제출물 전송.** 새 보드에서 목적 경로가 비어 있는지 확인한다. 기존 프로젝트가 있으면 먼저 보존한다. Linux 또는 WSL PC의 `submission` 폴더에서 다음을 실행한다. 첫 줄의 예시 주소만 실제 보드 주소로 바꾼다. 이 방식은 숨김 파일·실행 권한·심볼릭 링크를 전달하며, PC에 설치한 Python 환경을 사용할 필요가 없다.

```bash
BOARD=192.168.1.42
ssh ubuntu@"$BOARD" 'mkdir -p /home/ubuntu/final_project'
set -o pipefail
tar -C 'source code' -cf - . | ssh ubuntu@"$BOARD" 'tar --no-same-owner -xpf - -C /home/ubuntu/final_project'
```

   USB로 옮기려면 PC에서 `tar -C 'source code' -cf rubikpi-source.tar .`로 묶고 보드의 빈 목적 디렉터리에서 `tar --no-same-owner -xpf /실제/경로/rubikpi-source.tar`를 실행한다. 단일 tar 파일은 4 GiB를 넘으므로 exFAT·ext4 등 큰 파일을 담을 수 있는 포맷을 쓴다. Git에서 추적되는 파일만 내보내면 모델과 숨김 런타임이 누락될 수 있다.

4. 보드에서 무결성을 확인한다. 아래 검사는 수만 개 파일을 읽으므로 완료될 때까지 기다린다. 성공하면 마지막 줄이 출력된다.

```bash
cd ~/final_project
sha256sum --quiet -c SHA256SUMS && echo 'Package verified'
```

5. Qualcomm BSP가 준비되어 있는지 `gst-inspect-1.0 qtiqmmfsrc`, `systemctl cat cam-server.service`, `dpkg -s qcom-adreno1 qcom-chicdk-qcm6490-rubikpi3`로 확인한다. **새 Ubuntu Server 이미지에 보드 패키지가 없는 경우** 보드에서 `bash ~/final_project/board-setup/install_ppa_pkgs.sh`를 일반 사용자로 실행한다. 공급사 스크립트가 PPA와 카메라·그래픽·오디오 패키지를 설치하고 재부팅한다. 재접속한 뒤 위 세 항목을 다시 확인한다. 이 버전의 스크립트는 Ubuntu Desktop 설치를 감지하면 종료한다. Desktop에서 위 항목이 누락된 경우 제조사의 지원 이미지와 PPA 설치 절차를 따르거나, 위에서 지정한 Server 이미지로 새 보드를 준비한다. [공급사 스크립트 원본](https://github.com/rubikpi-ai/rubikpi-script/tree/6cf4acf930ca79a4dfaeeccd9540e8d59971ed2b)

## 4. Docker, GPIO 권한과 호스트 의존성 설치

보드에서 다음을 실행한다. Docker 데몬은 시스템 서비스이고, 뒤의 음성·LCD·음악 서비스는 로그인한 `ubuntu` 사용자의 서비스다. `systemctl --user`는 해당 사용자 터미널에서 실행한다.

```bash
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-v2 curl lsof rsync \
  python3 python3-gi gir1.2-gstreamer-1.0 gstreamer1.0-tools gstreamer1.0-plugins-good \
  ffmpeg alsa-utils pulseaudio-utils pipewire-pulse wireplumber bluez libspa-0.2-bluetooth \
  fonts-dejavu-core openssh-server
sudo systemctl enable --now docker
sudo docker version
sudo docker compose version
bash ~/final_project/board-setup/setup-rubikpi-gpio.sh
```

마지막 스크립트는 `gpiod`, `python3-libgpiod`, `python3-spidev`, `python3-pil`을 설치하고 사용자를 `gpio`, `spi` 그룹에 추가한다. udev 규칙을 설치하고 문자 장치에 그룹 읽기·쓰기 권한을 부여한다. **로그아웃 후 다시 로그인**한다. 기존 데스크톱 로그인이나 사용자 서비스 관리자에 예전 그룹이 유지되면 한 번 재부팅한다. 드라이버는 libgpiod **1.x**의 `Chip.get_line` API를 쓴다. [권한 설정 스크립트](../board-setup/setup-rubikpi-gpio.sh) · [확인한 패키지 버전](../board-setup/reference-packages.tsv)

```bash
id -nG
ls -l /dev/gpiochip4 /dev/spidev12.0 /dev/dri/card0 /dev/dri/renderD128 /dev/fastrpc-cdsp
gpiodetect
/usr/bin/python3 -c 'import gpiod,spidev,PIL; assert hasattr(gpiod.Chip,"get_line")'
gst-inspect-1.0 qtiqmmfsrc >/dev/null && echo 'Camera plugin OK'
systemctl status cam-server.service --no-pager
```

LCD 서비스를 시작하기 전에 `python3 ~/final_project/peripheral/lcd_display.py`를 실행한다. 실물 패널에서 빨강·초록·파랑 후 여섯 색 막대와 `LCD TEST`가 보여야 한다. 코드는 `spi.open(12,0)`, mode 0, 1 MHz, 8 bit로 시작해 RGB565 픽셀을 보낸다. 장치 파일 자체가 없으면 udev 권한 변경만으로 생성되지 않는다. 보드용 커널/장치 트리인지 확인하고 `ls /sys/bus/spi/devices/`, `ls /sys/class/spidev/`에서 SPI12 CS0의 노출 여부를 확인한다. 참조 보드는 `spi12.0`에 spidev 드라이버가 연결되어 있다.

## 5. 마이크와 스피커를 앱 밖에서 먼저 확인

1. CTIA 헤드셋을 보드에 꽂고 아래를 실행한다. 이 검사 도구는 보드 기본 입력의 믹서 경로를 활성화한다. 3초간 말한 뒤 재생해 음량과 출력 장치를 확인한다. 검사 파일은 `/tmp`에 생성된다.

```bash
systemctl --user start pipewire.socket pipewire-pulse.socket wireplumber.service
pactl info
pactl list short sources
pactl list short sinks
cd ~/final_project
python3 peripheral/headset_mic_test.py --seconds 3 --output /tmp/rubik-mic.wav
paplay /tmp/rubik-mic.wav
```

2. Bluetooth 스피커를 쓸 경우 전원을 켜고 페어링 모드로 둔다. 보드에서 `sudo systemctl enable --now bluetooth`, 이어서 `bluetoothctl`을 실행한다. 내부에서 `power on`, `agent on`, `default-agent`, `scan on`을 입력한다. 스피커 이름 옆 실제 주소를 찾아 `pair 주소`, `trust 주소`, `connect 주소`, `scan off`, `quit` 순서로 실행한다. 이어서 `pactl list short sinks`의 해당 이름을 `pactl set-default-sink '실제_sink_이름'`에 넣고 `paplay /tmp/rubik-mic.wav`로 확인한다. 유선 출력을 사용하는 경우 해당 sink를 선택한다.
3. 통합 서비스는 기본적으로 보드의 `alsa_input.platform-sound.HiFi__hw_qcs6490rubikpi3_2__source`를 사용한다. 장치 이름이 다른 경우 6절에서 유닛을 연결한 뒤 `systemctl --user edit exercise-agent-voice@.service`의 `[Service]` 아래에 `Environment=AUDIO_SOURCE=실제_source_이름`을 설정한다. 필요하면 `Environment=AUDIO_SINK=실제_sink_이름`도 추가한다. 저장 후 `systemctl --user daemon-reload`를 실행하면 다음 음성 요청부터 적용된다. 독립 CLI의 `TTS_BACKEND` 설정과 운동 앱의 Piper 경로는 별개다.

## 6. Docker 이미지 로드, 카메라 설치, 앱 기동

**최초 1회.** 두 카메라와 LCD를 연결한 상태에서 다음을 실행한다. 기존 보드에서 서비스가 이미 실행 중이면 재설치 대신 아래의 일상 시작 명령을 사용한다.

```bash
cd ~/final_project/exercise-agent-rubikpi
bash deploy-local.sh
bash local/session.sh start
./run.sh ps
systemctl --user is-active exercise-agent-lcd.service exercise-agent-voice.socket exercise-agent-music.service exercise-agent-consult-prefill.service
curl -fsS http://127.0.0.1:8081/health
curl -fsS http://127.0.0.1:8090/health
```

`deploy-local.sh`는 8081·8090 포트 충돌을 확인한 뒤 `setup-board.sh`를 호출한다. 이 단계는 대상 보드의 Adreno·FastRPC 드라이버와 장치 목록으로 `hardware/`, `compose.hardware.json`을 생성하고, 최초에만 `seed-runtime/`을 `state/runtime/`으로 복사한다. 포함된 `image.tar`에서 ARM64 이미지를 로드하고 다이제스트를 점검한다. 앱의 Python 환경은 이미지 안에 있고, 모델은 `models/`에서 읽기 전용으로 마운트한다. 호스트에서 PyTorch·ONNX Runtime·QNN SDK를 pip로 다시 설치할 필요가 없다.

이어 카메라를 점유하는 다른 프로세스가 없는지 확인하고 `install_camera.py`가 호스트에 `exercise-camera.service`를 설치한다. 카메라 설정에서 `enableNCSService=FALSE`, `enableDualIFE=FALSE`를 적용하고 `cam-server`를 재시작한다. 두 1280×720 채널의 순번이 증가하면 컨테이너에서 실제 NPU·포즈·메시·GPU 스모크 테스트를 실행하고 `state/logs/board-smoke.log`에 남긴다. 끝으로 앱과 LLM 컨테이너를 시작한다. `session.sh start`는 LCD 준비 신호를 기다리고 음성 소켓·음악 서비스를 연결한다. 이후에는 시작과 종료에 다음 두 명령을 사용한다. [배포 스크립트](../exercise-agent-rubikpi/deploy-local.sh) · [서비스 구성](../exercise-agent-rubikpi/compose.yaml)

```bash
bash ~/final_project/exercise-agent-rubikpi/local/session.sh start
# 시연을 마친 뒤
bash ~/final_project/exercise-agent-rubikpi/local/session.sh stop
```

**브라우저 접속.** 보드 화면에서는 `http://127.0.0.1:8090/`을 연다. PC에서는 아래 SSH 연결을 열어 둔 채 PC 브라우저의 `http://127.0.0.1:18090/`을 연다. `/stereo`는 보정·진단 화면이다. 새 설치의 기본 접속에는 팀의 Tailscale 계정이나 고정 IP가 필요하지 않다.

```bash
# PC에서 BOARD를 3절과 같이 실제 주소로 설정
ssh -N -o ExitOnForwardFailure=yes -L 18090:127.0.0.1:8090 ubuntu@"$BOARD"
```

`./run.sh ps`에서 app·llm이 healthy이고 LCD·음악·음성 소켓이 active여야 한다. 대기 중 `/health`의 카메라가 `standby:true`, `live:false`일 수 있다. `/stereo`를 열고 두 채널의 사진과 순번이 갱신되는지 확인한다. 사용자 입력은 웹 8090, 카메라 브리지는 8080, 로컬 LLM은 8081이다.

## 7. 다른 지그에서 스테레오와 바닥 보정

1. `/stereo`에서 채널 0·1의 영상을 확인한다. 양쪽에 판 전체가 보이도록 한다. **카메라 상대 위치·각도·좌우 순서가 바뀐 경우** 새 보정을 만든다. 동일한 고정 지그를 옮겼다면 기존 보정으로 `Start calibration check`를 먼저 실행해 영상 오차를 확인할 수 있다.
2. `Prepare a new capture`가 필요한 상태라면 먼저 누른 뒤 `Start auto capture`를 누른다. 안내된 중앙·좌우·상하·거리·기울기마다 판을 약 2초간 정지한다. 30쌍 중 24쌍은 추정, 6쌍은 검증에 사용한다. 품질 검사를 통과한 결과는 `state/data/stereo_calibration/<촬영번호>/calibration.json`에 생성된다.
3. **새 결과를 활성화한다.** UI의 보정 완료는 결과 파일 생성 단계다. 엔진은 시작할 때 `state/runtime/stereo_calibration.json`을 읽으므로, 새 지그에서 방금 만든 파일을 선택해 다음과 같이 적용한다. 운동과 생성 작업을 마친 뒤 실행한다.

```bash
cd ~/final_project/exercise-agent-rubikpi
sudo find state/data/stereo_calibration -name calibration.json -printf '%T+ %p\n' | sort
# 출력에서 방금 측정한 실제 경로로 바꾼다.
CAL=state/data/stereo_calibration/촬영번호/calibration.json
sudo python3 - "$CAL" <<'PY'
import json, sys
from pathlib import Path
v = json.loads(Path(sys.argv[1]).read_bytes())
if v.get("quality_passed") is not True or v.get("image_size") != [1280, 720]:
    raise SystemExit("Calibration failed quality or resolution checks")
print(v["metrics"])
PY
```

   위 검사에 성공한 경우에만 다음을 실행한다. 설치 파일과 현재 파일의 SHA-256이 일치해야 한다. 재기동 후 `/api/stereo/status`의 `calibration.calibration_id`는 그 해시의 앞 16자리다.

```bash
sudo cp -p state/runtime/stereo_calibration.json "state/runtime/stereo-before-$(date +%s).json"
sudo install -m 0644 "$CAL" state/runtime/stereo_calibration.next
sudo mv state/runtime/stereo_calibration.next state/runtime/stereo_calibration.json
sudo sha256sum "$CAL" state/runtime/stereo_calibration.json
./run.sh restart app
# 앱이 다시 준비되면
curl -fsS http://127.0.0.1:8090/api/stereo/status | python3 -m json.tool
```

4. **새 장소에서 바닥을 측정한다.** 지그를 운동할 위치에 고정하고 평평한 운동 바닥에 판을 눕힌다. 양쪽 카메라가 판을 보는 상태에서 화면의 확인란을 선택하고 `Measure floor`를 누른다. 8개 관측을 받아 완료되면 판을 치운다. `/api/stereo/floor`의 phase와 `/api/stereo/status`의 floor_id를 확인한다. 실패하면 반사광·가림·보드 휨을 해결하고 다시 측정한다. 기존 장소의 `calibration-archive/floor_calibration.json`은 참고 기록이다.

## 8. 시연과 주요 결과 재현

| 단계 | 조작 | 확인할 출력 |
|---|---|---|
| 반복 측정 | 홈에서 Squat, Balanced를 고른다. 운동 설정에서 1세트, 2회, 휴식 0초를 입력하고 `Check starting position`을 누른다. 한 사람만 두 카메라에 옆모습 전신을 보이며 다리를 편다. 카운트다운 후 천천히 두 차례 내려갔다가 편다. | 시작 전에 횟수는 0이다. `Go` 이후 유효한 왕복마다 웹과 LCD 세트 횟수가 함께 증가하고 2회에서 요약으로 전환된다. 소리로 숫자와 세트 종료도 확인한다. |
| 휴식·다른 종목 | 2세트×2회, 휴식 10초로 다시 수행한다. Push-up에서도 같은 절차로 한쪽 어깨·팔꿈치·손목과 옆 몸통을 보인다. | 세트 1 종료 → 휴식 → 세트 2 준비 → 완료. 휴식 중 카운트가 증가하지 않고 다음 세트에서 세트 횟수가 0으로 시작한다. |
| 코치 대화 | 웹 입력란에서 벗어나 화면에 포커스를 두고 Space를 누른 채 보드 마이크에 “How many reps did I do?”라고 말한 뒤 뗀다. 영어로 짧게 묻는다. | 녹음 시작, 전사, 질문과 답변 표시, 보드 스피커의 영어 답변. 기록 질문의 횟수와 방금 완료한 요약을 비교한다. |
| 3D 리플레이 | 결과의 `3D replay`에서 기록된 세트를 선택하고 `Generate 3D replay`를 누른다. 처리 후 `Play`, `Right side`, 원본 영상 보기를 누른다. | 진행률이 `ready`가 되고 같은 세트의 메시가 시간에 따라 움직인다. 서버가 실제 스테레오 관측을 썼는지는 결과의 `stereo_body_used`로 확인한다. |
| 현장 평가 | 관찰자가 세트별 실제 횟수와 의도한 깊이, 가림 여부를 별도 기록한다. 세션 종료 후 앱 count/good/invalid와 비교한다. | 세트별 오차는 앱 count − 관찰 횟수다. 정확한 판정을 평가하려면 관찰 기록과 모델 기록을 함께 보존한다. |

**리플레이 생성 시 메모리 확인.** 리플레이 워커는 선택한 세트의 영상 길이를 보고 시작에 필요한 가용 RAM을 계산한다. 기준은 2,560 MiB에 예상 프레임당 256 KiB를 더하며 상한은 3,072 MiB다. 부족하면 최대 35초 기다린다. 생성이 끝나면 리플레이 상태 JSON의 `memory_preparation`에서 시작 당시 가용량과 적용 기준을 확인할 수 있다. 시간 초과 때는 `state/data/avatars/<세션>/worker.log`(2세트부터 `set-<번호>/worker.log`)에 기준과 마지막으로 관찰한 가용량이 MiB 단위로 기록된다.

**상담 대기 상태 확인.** `Ask the coach` 화면에 들어가면 `exercise-agent-consult-prefill.service`가 로컬 언어 모델에서 직전 질문·답변 한 쌍을 미리 처리한다. 아래 명령에 `Voice prompt ready`가 나타나면 준비된 상태에서 속도를 측정할 수 있다. 상담 화면에 들어가자마자 질문했을 때의 값도 별도로 기록한다. 화면이 상담 모드인 동안 준비된 모델을 메모리에 유지하므로 다른 모드로 옮기면 갱신이 멈추고 llama-server의 기본 유휴 절전이 적용된다.

```bash
journalctl --user -u exercise-agent-consult-prefill.service --since '5 minutes ago' -o cat
curl -fsS http://127.0.0.1:8090/api/chat/voice-state | python3 -c 'import json,sys; print(json.load(sys.stdin).get("voice_history_turns"))'
```

두 번째 명령의 출력이 `1`이면 음성 이력 한 쌍 설정이 적용돼 있다. 이전 앱을 실행 중인 보드에서는 준비 서비스가 그 앱의 이력 길이에 맞춘다. 소스를 갱신한 뒤 `cd ~/final_project/exercise-agent-rubikpi && ./run.sh restart app`으로 새 이력 설정을 적용할 수 있다.

**음성 응답 시간 확인.** 상담 화면에서 “Explain how a clock works in two sentences.”라고 물은 뒤, 보드에서 아래 명령을 실행한다. 운동 중의 부하를 비교하려면 같은 질문을 운동 화면에서도 반복한다.

```bash
journalctl --user -u 'exercise-agent-voice@*' --since '10 minutes ago' -o cat | grep 'Voice latency'
```

질문이 반복 전사되거나 600자를 넘으면 원래 녹음을 한 번 더 인식한다. 두 번째 결과도 사용할 수 없으면 화면에 다시 녹음하라는 안내가 뜬다. 이때는 Space를 누른 채 한 질문을 말한 뒤 뗀다.

각 값의 단위는 초다. `stt_s`는 Whisper 실행 시간, `coach_s`는 코치 요청 시작부터 최종 답변을 받을 때까지의 시간이다. `release_to_playback_s`는 보드가 Space 해제 신호를 받은 시점부터 첫 음성 데이터를 플레이어에 보내기 시작한 시점까지다. 스피커나 블루투스 버퍼의 지연은 따로 더해진다. `first_text_to_playback_s`는 코치의 첫 답변 텍스트를 워커로 전달하기 시작한 뒤 첫 PCM 데이터를 플레이어에 보내기까지 걸린 시간이다. 일반 음성 질문은 첫 단어부터 합성하므로 답변 생성과 재생 시간이 겹친다. 도구를 사용하는 답변은 조회가 끝난 뒤 읽는다.

**반복 가능한 파일 입력 시험.** 다음은 새 실험자나 마이크 없이 실행한다. 합성 각도 시험은 비전 추론 뒤의 반복 로직을, WAV 시험은 실제 Whisper 엔진을 검증한다.

```bash
cd ~/final_project
exercise-agent-rubikpi/payload/.venv/bin/python -B reproduction/check_counts.py
exercise-agent-rubikpi/payload/.venv/bin/python -B exercise-agent-rubikpi/tests/test_tracking_continuity.py -v
python3 -B -m unittest discover -s stt_and_tts/tests -v
STT_MODEL="$PWD/stt_and_tts/.runtime/models/ggml-base.en-q5_1.bin" \
  ./stt_and_tts/run.sh transcribe stt_and_tts/.runtime/whisper.cpp/samples/jfk.wav --json
python3 -B reproduction/summarize.py exercise-agent-rubikpi/state/data
```

두 운동 모두 `count=2 good=1 invalid=1 phase=complete`, 추적 연속성 테스트 4개와 음성 단위 테스트 15개 통과가 기대값이다. 11초 영어 샘플의 전사에는 “what your country can do for you”가 들어간다. 집계 결과는 새 보드에서 실제로 만든 세션과 준비된 리플레이 수에 따라 달라진다. 참조 결과는 [반복·리플레이 집계](../reproduction/reference-summary.json)와 [하드웨어 스모크 출력](../reproduction/board-inference.json)에 있다.

**발표 당일.** 공지의 10분은 설명과 시연을 합한 시간이다. 발표 전 HDMI 연결 및 브라우저 포커스를 확인하고, 새 보드에서 미리 한 세트를 생성해 리플레이를 준비한다. 현장에서는 2회 실시간 판정과 음성 응답을 보여 주고, 재구성 대기가 길면 준비한 리플레이를 재생한다. 공지에서 권장하는 백업 영상은 같은 경로의 성공 시연을 녹화해 준비한다.

### 각도가 간헐적으로 사라지거나 준비 자세에서 진행되지 않을 때

먼저 홈의 Tracking mode를 **Fast feedback**으로 바꿔 새 세트를 시작한다. 이 모드는 이미 포함된 HRNet W8A16을 Hexagon NPU에서 실행한다. Precise 모드는 RTMPose-L CPU 결과를 NPU로 교차 검증하므로 느린 프레임이 발생할 수 있다. 팔굽혀펴기는 가까운 쪽의 어깨·팔꿈치·손목과 엉덩이가 한 화면에 보이게 하고, 다른 사람이 몸과 겹치지 않게 한다. 시작 전 팔을 편 자세를 유지한 뒤 Go 표시를 보고 움직인다.

```bash
curl -fsS http://127.0.0.1:8090/api/state | python3 -c 'import json,sys; s=json.load(sys.stdin); print(s["quality"],s["pose_ms"],s["pose_age_ms"],s["people"],s["observation"].get("message"))'
```

`pose_ms`는 모델 실행 시간, `pose_age_ms`는 가장 최근 처리된 자세 프레임의 촬영 시점부터 경과한 시간이다. 각도 대신 대시가 자주 뜨면 두 수치와 관절 가림 메시지를 함께 본다. 수정된 카운터는 0.8초 이내의 짧은 관절 가림에서 이전에 **관측한** 깊이를 보존하고, 복귀 후 새 프레임으로 상단 유지 시간을 다시 확인한다. 더 긴 공백에서는 시작 자세를 다시 잡는다. 기존 설치에 업데이트하는 경우 운동 종료 후 새 코드와 `seed-runtime/accelerators.json`의 `realtime` 매핑을 활성 `state/runtime/accelerators.json`에 반영하고 앱을 재시작한다. 최초 설치는 6절에서 이 설정을 자동 복사한다.

운동과 리플레이 작업이 끝난 뒤 두 모드의 지연을 재측정하려면 아래 명령을 실행한다. 동일한 입력 이미지에서 각 모드를 한 번 예열한 뒤 10회씩 측정한다. 정밀 모드 병렬화 전에 기록한 참조 보드의 정밀/빠른 모드 중앙값은 146.18/22.52 ms였다. [측정 원자료](../reproduction/pose-latency.json)

```bash
cd ~/final_project/exercise-agent-rubikpi
./run.sh exec -T app .venv/bin/python - < ../reproduction/compare_pose.py
```

## 9. 증상별 복구

| 증상 | 확인할 위치와 조치 |
|---|---|
| Docker 앱이 ready가 되지 않음 | `cd ~/final_project/exercise-agent-rubikpi`에서 `./run.sh ps`, `./run.sh logs --tail=100 llm app` 확인. 8081 health, 2B GGUF 경로, 체크섬, CPU 4~7, `/dev/fastrpc-cdsp`를 확인한다. 포트 충돌은 `sudo ss -ltnp`로 소유자를 식별한다. |
| 카메라가 한 대만 표시됨 | 두 리본 케이블·채널 순서를 확인한 뒤 `journalctl -u cam-server -u exercise-camera -n 80`을 확인한다. `/var/cache/camera/camxoverridesettings.txt`의 두 플래그가 FALSE인지, 다른 촬영 프로세스가 점유하는지 점검한다. |
| LCD permission denied / busy / 빈 화면 | 재로그인 후 gpio·spi 그룹과 장치 권한을 확인한다. 단독 패턴을 다시 띄울 때는 `systemctl --user stop exercise-agent-lcd.service`로 점유를 해제하고, 검사 후 `systemctl --user start exercise-agent-lcd.service`로 복귀한다. 빛만 켜지면 DC16, RESET18, CS24와 MOSI를 재확인한다. |
| 녹음 503 또는 인식 실패 | `systemctl --user status exercise-agent-voice.socket`, `journalctl --user -u 'exercise-agent-voice@*' -n 60`, `ls -l ~/final_project/exercise-agent-rubikpi/state/runtime/voice.sock`를 확인한다. 소켓이 있으면 5절 마이크 녹음과 8절 파일 입력 인식을 따로 시험한다. |
| 음악이나 답변이 들리지 않음 | `pactl get-default-sink`와 `paplay`를 확인한다. 답변 재생 중 `pactl list sink-inputs`에서 `Exercise Coach` 스트림의 음량과 sink 번호를 확인한다. 음악은 첫 `Go` 이후에 시작한다. `sounds/` 음원과 `journalctl --user -u exercise-agent-music.service -n 40`를 확인한다. |
| 3D 생성 요청 거부 또는 깊이 미사용 | 운동을 종료하고 대화가 끝난 뒤 기록된 세트를 선택한다. `replay_images/<sid>/index.jsonl`, `poses/<sid>.jsonl`, 여유 공간을 확인한다. 진행·오류는 `state/data/avatars/<sid>/status.json`, `worker.log`에 있다. 2세트부터 `set-2/` 등 하위 폴더를 본다. 깊이 미사용이면 보정 ID, 두 채널 촬영, 시간 대응과 피사체 가림을 점검한다. |

기준 보드에서 실제 모델·카메라·GPU 검사와 파일 입력 실험을 수행했다. 다른 보드의 재플래시부터 실물 배선·마이크·최종 시연까지의 인수 확인은 위 단계의 출력 및 패널·소리 관찰로 마친다.
