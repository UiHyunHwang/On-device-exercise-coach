# 모델·자료·런타임 출처

- **InstantHMR v1.1 + MHR:** [공식 코드](https://github.com/Naturalpad-studio/InstantHMR), commit `6b187eada5cf1deac6a2eaa1a85edcad7bfba660`. [공개 가중치](https://huggingface.co/momolesang/InstantHMR), revision `fcde80ffe1181c946ef99251484c80083e8faede`. 원본 Python 코드와 라이선스는 `vendor/InstantHMR`에 보존한다. 이번 medium 연구 모델은 저장소의 SAM License 및 비상업 조건을 따른다. 배포본은 W8A16 QNN 백본, 일부 선형층을 INT8로 양자화한 CPU 자세 헤드와 모바일 MHR ONNX를 사용한다. 공개 모바일 구현은 큰 pose-corrective 네트워크를 생략한다. 배포 파일 SHA256은 보드의 `models/instanthmr/manifest.json`에 있다.

- **RTMPose-M/L/X, YOLOX-Tiny HumanArt:** [OpenMMLab MMPose RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose). 공식 ONNX SDK 배포 파일을 사용한다. 저장소 Apache-2.0. 정확한 모델 URL과 파일 SHA256은 `models/manifest.json`.
- **HRNet-W32:** [Microsoft HRNet](https://github.com/microsoft/human-pose-estimation.pytorch). 기존 Assignment 2의 공개 사전학습 가중치를 strict 로드해 ONNX FP32로 내보냈다. 학습 결과를 새로 만들었다고 주장하지 않는다.
- **전처리 참고:** [rtmlib](https://github.com/Tau-J/rtmlib), Apache-2.0. 실제 전처리는 다운로드한 각 SDK의 `pipeline.json` 계약을 확인했다. 런타임은 프로젝트의 가벼운 ONNX Runtime 래퍼다.
- **Qwen3.5-2B:** [원 모델](https://huggingface.co/Qwen/Qwen3.5-2B), Apache-2.0. 재사용한 GGUF는 [Unsloth 배포본](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF), revision `f6d5376be1edb4d416d56da11e5397a961aca8ae`, Q5_K_M. Qwen 공식 GGUF로 표시하지 않는다.
- **llama.cpp:** [b12651](https://github.com/ggml-org/llama.cpp/releases/tag/b12651), MIT, 기존 ARM64 바이너리 재사용.
- **Qualcomm QAIRT/QNN 2.36.1:** 사용자가 수업용으로 설치한 SDK. SDK 자체를 새로 배포하지 않으며, 런타임·헤더에 적용되는 Qualcomm 약관을 따른다. 배포 설정은 YOLOX-Tiny, HRNet-W32, InstantHMR 백본에 QNN HTP를 사용한다.
- **COCO 2017:** [COCO 데이터셋](https://cocodataset.org/#download). 기존 `val2017` 이미지와 person keypoint annotation 재사용. 이미지별 원 출처의 이용 조건을 따른다.
- **공개 운동 영상:** [Pexels 스쿼트 영상](https://www.pexels.com/video/8837221/), [Pexels 팔굽혀펴기 영상](https://www.pexels.com/video/4964649/). 파일 URL·SHA256은 `evidence/video_sources.json`. 다운로드 주소는 공개 [rep-counter 예제](https://github.com/yelaman1x9/rep-counter)에서 확인했으나 해당 저장소의 다운로드 스크립트는 실행하지 않았다. 외부 저장소의 횟수 주장을 정답으로 그대로 사용하지 않고 프레임을 확인했다.

상담 자료는 2026-11-24에 확인한 다음 1차 출처를 짧게 한국어로 요약했다. 의료 문서 전체를 복제하거나 사용자의 자료를 외부에 업로드하지 않는다.

- [NHS — Strength exercises](https://www.nhs.uk/live-well/exercise/strength-exercises/)
- [NHS — Strength and flexibility](https://www.nhs.uk/live-well/exercise/how-to-improve-strength-flexibility/)
- [Mayo Clinic — Weight training technique](https://www.mayoclinic.org/healthy-lifestyle/fitness/in-depth/weight-training/art-20045842?p=1&pg=1)
- [NASM — Push-Up](https://www.nasm.org/resource-center/exercise-library/push-up)
- [NIDDK — Staying Active at Any Size](https://www.niddk.nih.gov/health-information/weight-management/staying-active-at-any-size)

- **RTMW whole-body:** OpenMMLab 공식 `rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122` ONNX SDK. COCO-WholeBody 133점 좌표를 복기용으로 별도 추적한다. 기존 RTMPose-L 운동 판정은 유지한다. 전처리는 배포 ZIP의 `pipeline.json`을 따른다. 출처: https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose . 보드 `models/rtmw_wholebody/provenance.json`에 다운로드 URL과 SHA256을 기록한다.
