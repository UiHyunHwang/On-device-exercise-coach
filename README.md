# On-device Exercise Coach

An exercise coach for squats and push-ups that runs entirely on one RUBIK Pi 3. No cloud service is used.

- **During a set:** it counts reps and checks depth from joint angles.
- **After a set:** you can rotate a 3D replay of the set to review your form.
- **Any time:** ask a question aloud, for example "How many reps did I do?". The board reads the count from your latest set and answers in English speech.

[![Watch the exercise coach demo](docs/demo/preview.jpg)](docs/demo/workout-coach.mp4)

**[Watch the demo · 1 min 46 sec · 1080p MP4](docs/demo/workout-coach.mp4)**

## Board and accelerators
![Picture of our built system](docs/KakaoTalk_20261203_192605360.png)
| Component | Hardware | Role |
|:---:|:---:|:---:|
| Board | Thundercomm&nbsp;RUBIK&nbsp;Pi&nbsp;3<br>Qualcomm&nbsp;QCS6490 | Exercise&nbsp;server<br>Web&nbsp;UI&nbsp;and&nbsp;voice&nbsp;services |
| CPU | Kryo&nbsp;670<br>8&nbsp;cores | Precision&nbsp;pose&nbsp;and&nbsp;rep&nbsp;scoring<br>3D&nbsp;pose&nbsp;head&nbsp;and&nbsp;voice&nbsp;models |
| NPU | Hexagon&nbsp;HTP&nbsp;v68<br>QNN&nbsp;runtime | Person&nbsp;detection<br>Pose&nbsp;checks&nbsp;and&nbsp;3D&nbsp;features |
| GPU | Adreno&nbsp;643<br>OpenCL&nbsp;/&nbsp;OpenGL&nbsp;ES | Mesh&nbsp;skinning<br>Replay&nbsp;rendering |
| Memory&nbsp;and&nbsp;storage | 8&nbsp;GB&nbsp;LPDDR4x<br>128&nbsp;GB&nbsp;UFS&nbsp;2.2 | Models,&nbsp;set&nbsp;videos&nbsp;and&nbsp;meshes |
| Input&nbsp;and&nbsp;output | Dual&nbsp;IMX708&nbsp;CSI&nbsp;cameras<br>2.2″&nbsp;SPI&nbsp;LCD<br>Headset&nbsp;mic&nbsp;and&nbsp;audio&nbsp;out | 1280×720&nbsp;capture<br>Rep&nbsp;display&nbsp;and&nbsp;voice&nbsp;Q&A |

- **OS:** Ubuntu 24.04.5 LTS (ARM64).
- **CPU cores:**
  - 4× Cortex-A78: one at 2.7 GHz and three at 2.4 GHz.
  - 4× Cortex-A55 at 1.9 GHz.
- **AI performance:** the manufacturer rates the QCS6490 platform at 12 TOPS.
- **Board smoke test:**
  - The left and right cameras delivered 12.88 and 13.06 fps.
  - The Adreno GPU rendered an 18,439-vertex mesh.

Manufacturer specifications · [Board test results](reproduction/board-inference.json)

## How the coach works

![Three left-to-right pipelines for live rep counting, 3D replay from recorded video and joints, and spoken answers from set records or Qwen.](docs/pipeline.svg)

### 1. Live coaching (during a set)

1. **Detect the person.** YOLOX-Tiny runs on the NPU (HTP).
2. **Estimate the pose.** There are two modes.
   - **Fast mode:** HRNet-W32 runs alone on the NPU.
   - **Precision mode:** RTMPose-L runs on the CPU and HRNet-W32 runs on the NPU, in parallel on the same crop. RTMPose-L gives the result and HRNet checks it.
     - If the two models disagree, RTMPose-L is run again on a horizontally flipped crop.
     - Joints that still disagree are discarded for that frame.
3. **Count reps.** The joint angle is measured at the knee for squats and at the elbow for push-ups.
   - A state machine counts one rep only after the joint goes down, reaches the bottom and comes back up.
   - Each phase has to hold for a short time, so a single noisy frame cannot add a rep.

[Pose inference](exercise-agent-rubikpi/payload/exercise_agent/precision.py) · [Rep counting](exercise-agent-rubikpi/payload/exercise_agent/movement.py)

### 2. 3D replay (after a set)

A separate worker builds the replay from the video and joint data recorded for the set. Much of this work is done during rest.

1. **Estimate the 3D body.** InstantHMR estimates 3D joint rotations and body shape from each frame.
2. **Correct the depth with stereo.**
   - This is applied only to joints that pass two checks: the left and right frames were captured close enough in time, and the joint matches between the two views.
   - Otherwise the single-camera (monocular) estimate is kept.
3. **Build and draw the mesh.** The body mesh is posed on the GPU and rendered with OpenGL ES.

[3D worker](exercise-agent-rubikpi/payload/exercise_agent/instanthmr_worker.py)

### 3. Voice coaching

1. **Speech to text:** Whisper transcribes the question.
2. **Answer:**
   - Rep-count questions are answered directly from the recorded set, without the language model.
   - Other coaching questions are answered by Qwen3.5-2B, running on the board.
3. **Text to speech:** Piper reads the answer aloud.

## Optimization and on-board measurements

Every number below was measured on the board. Each row is the median of its experiment, or a single measurement where stated. The person-detection and pose-verification rows change both the device (CPU → NPU) and the model graph, so their speed-ups are not from quantization alone.

| Stage | Baseline | Optimized |
|:---:|:---:|:---:|
| Person&nbsp;detection | 442.4&nbsp;ms | **12.8&nbsp;ms** |
| Pose&nbsp;verification | 956.7&nbsp;ms | **21.0&nbsp;ms** |
| Precision&nbsp;pose | 308.6&nbsp;ms | **266.6&nbsp;ms** |
| 3D&nbsp;inference | 223.25&nbsp;ms | **55.64&nbsp;ms** |
| Speech&nbsp;recognition | 2.32&nbsp;s | **1.85&nbsp;s** |
| Language&nbsp;model | 186.16&nbsp;s | **5.97&nbsp;s** |
| Speech&nbsp;synthesis | 381.75&nbsp;ms | **225.78&nbsp;ms** |

### Vision and movement

- **Person detection (YOLOX-Tiny, CPU → W8A8 on the NPU)**
  - On eight COCO8-pose images, both versions detected 14 of 21 people.
  - Neither version produced a false positive.
- **Pose verification (HRNet-W32, FP32 on the CPU → W8A16 on the NPU)**
  - With ground-truth person boxes, PCK@0.1 was 93.27% (FP32) and 92.79% (W8A16).
  - We did not confirm that the two graphs use identical weights.
- **Precision pose (RTMPose-L + HRNet-W32)**
  - The two models now run in parallel with four CPU threads, instead of one after the other with three.
  - Over two runs of 42 push-up timestamps, p95 latency fell from 384.0 to 359.6 ms.
  - Joint coordinates and rep events were the same as before.
  - We also tried a calibrated INT8 RTMPose-L. It was faster, but PCK dropped from 88.79% to 42.24% on four validation images, so precision mode keeps FP32.
- **Rep scoring**
  - The state machine needs only a joint angle and a timestamp.
  - One update takes **0.99 µs for squats** and **0.95 µs for push-ups**.
  - In two recorded squat sets, valid angle updates arrived at 2.44 and 3.15 Hz.
- **3D inference (InstantHMR)**
  - The original CPU graph was compared with a W8A16 NPU backbone plus a selectively quantized INT8 CPU head.
  - The test used 13 shared crops and excludes the MHR body-mesh stage.
  - The head alone fell from 80.32 to 36.85 ms.
- **3D rendering**
  - Reusing the mesh and rasterizing on the Adreno GPU with OpenGL ES took **27.84 ms** per frame, including the JPEG output.
  - This was measured over 25 saved mesh frames (p95 28.77 ms).

### Speech and language

- **Speech recognition (Whisper base.en → Q5_1)**
  - Both versions had a 3.60% word error rate.
  - The test used seven English WAV files, each run twice.
- **Language model (Qwen3.5-2B, BF16 → Q5_K_M)**
  - With 96 input tokens and 16 generated tokens, generation speed rose from 0.33 to 6.37 tokens/s.
  - BF16 was run once and Q5_K_M three times.
- **Speech synthesis (Piper Ryan voice → quantized)**
  - Both voices synthesized the same three coaching sentences.
  - The timing includes writing the WAV file.

[Per-model results (CSV)](submission/quantization-results/summary.csv) · [Benchmark inputs and methods](submission/quantization-results/methods.txt)

### Time to the first spoken answer

| Change | Result |
|:---|:---|
| Shorter Whisper input context for short questions | Transcription time went from 4.96 to 1.39 s on the same five WAV files. All ten transcript pairs matched. |
| Keep only the latest question and answer in the prompt | Time from releasing the talk key to the first audio went from 20.27 to 8.07 s. |
| Precompute the shared prompt while idle | That time went down further to **2.84 s**. The precomputation itself took 8.61 s, done before the question was asked. |

Each condition used the same question once.

[Voice optimization measurements](docs/optimization-evidence.md)

### Full-set replay

- The coach processes observations during rest.
- It releases the vision model before loading the mesh model, so the two never occupy memory at the same time.
- Building replays for seven completed sets took 41.12–153.95 s, with a median of **61.88 s**.
- In all seven sets, the body estimates were monocular: no stereo depth correction was applied.

[Per-set frame counts and timings](reproduction/reference-summary.json)

## Run and verify

### What you need

- **The offline deployment bundle.** A fresh board needs it. It contains the model weights, QNN contexts and libraries, the ARM64 container image, and the voice runtime.
- **This repository.** It contains the application source, model specifications, setup scripts, benchmarks and the demo video.
- **Install location.** Install the project at /home/ubuntu/final_project on the board.

[Setup, wiring and calibration manual](docs/board-manual.md) · [Model sources](exercise-agent-rubikpi/payload/THIRD_PARTY.md)

### Start a session

On a deployed board, run this from the repository root:

1
bash exercise-agent-rubikpi/local/session.sh start

1. Open http://<board-IP>:8090 in a browser.
2. Choose an exercise.
3. When you are done, run the same script with stop.

### Check rep counting without cameras

Run this from the repository root:


1
python3 reproduction/check_counts.py
