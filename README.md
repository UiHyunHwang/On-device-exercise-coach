# On-device Exercise Coach

A single RUBIK Pi 3 coaches squats and push-ups. It uses joint angles to count reps and assess depth during a set. Afterward, you can rotate a 3D replay to inspect your form. Ask “How many reps did I do?” and the board reads the count from your latest set and answers aloud in English.

[![Watch the exercise coach demo](docs/demo/preview.jpg)](docs/demo/workout-coach.mp4)

**[Watch the demo · 1 min 46 sec · 1080p MP4](docs/demo/workout-coach.mp4)**

## Board and accelerators

| Component | Hardware | Role |
|:---:|:---:|:---:|
| Board | Thundercomm&nbsp;RUBIK&nbsp;Pi&nbsp;3<br>Qualcomm&nbsp;QCS6490 | Exercise&nbsp;server<br>Web&nbsp;UI&nbsp;and&nbsp;voice&nbsp;services |
| CPU | Kryo&nbsp;670<br>8&nbsp;cores | Precision&nbsp;pose&nbsp;and&nbsp;rep&nbsp;scoring<br>3D&nbsp;pose&nbsp;head&nbsp;and&nbsp;voice&nbsp;models |
| NPU | Hexagon&nbsp;HTP&nbsp;v68<br>QNN&nbsp;runtime | Person&nbsp;detection<br>Pose&nbsp;checks&nbsp;and&nbsp;3D&nbsp;features |
| GPU | Adreno&nbsp;643<br>OpenCL&nbsp;/&nbsp;OpenGL&nbsp;ES | Mesh&nbsp;skinning<br>Replay&nbsp;rendering |
| Memory&nbsp;and&nbsp;storage | 8&nbsp;GB&nbsp;LPDDR4x<br>128&nbsp;GB&nbsp;UFS&nbsp;2.2 | Models,&nbsp;set&nbsp;videos&nbsp;and&nbsp;meshes |
| Input&nbsp;and&nbsp;output | Dual&nbsp;IMX708&nbsp;CSI&nbsp;cameras<br>2.2″&nbsp;SPI&nbsp;LCD<br>Headset&nbsp;mic&nbsp;and&nbsp;audio&nbsp;out | 1280×720&nbsp;capture<br>Rep&nbsp;display&nbsp;and&nbsp;voice&nbsp;Q&A |

The board runs Ubuntu 24.04.5 LTS on ARM64. The CPU has four Cortex-A78 cores (one at 2.7 GHz and three at 2.4 GHz) and four Cortex-A55 cores at 1.9 GHz. The manufacturer rates the QCS6490 platform at 12 TOPS. In the board smoke test, the left and right cameras delivered 12.88 and 13.06 fps respectively, and the Adreno rendered an 18,439-vertex mesh. [Manufacturer specifications](https://www.thundercomm.com/rubik-pi-3/en/docs/rubik-pi-3-user-manual/1.1.2/get-started/) · [Board test results](reproduction/board-inference.json)

## How the coach works

![Three left-to-right pipelines for live rep counting, 3D replay from recorded video and joints, and spoken answers from set records or Qwen.](docs/pipeline.svg)

**Live coaching.** YOLOX-Tiny detects the person on the HTP. Fast mode estimates pose with HRNet on the HTP. Precision mode runs RTMPose-L on the CPU and HRNet on the HTP in parallel on the same crop. If their estimates diverge, it checks a horizontally flipped crop. The rep counter tracks knee angles for squats and elbow angles for push-ups. It counts one rep when the joint moves through descent, bottom and return. [Pose inference](exercise-agent-rubikpi/payload/exercise_agent/precision.py) · [Rep counting](exercise-agent-rubikpi/payload/exercise_agent/movement.py)

**3D replay.** A separate worker reads the video and joint observations recorded for each set. It applies stereo depth correction only to joints that pass both the left/right frame timing check and the correspondence check. [3D worker](exercise-agent-rubikpi/payload/exercise_agent/instanthmr_worker.py)

**Voice coaching.** Whisper transcribes the question. For rep counts, the coach looks up the recorded set. For general coaching questions, Qwen3.5-2B generates an answer. Piper reads the answer aloud.

## Optimization and on-board measurements

Each row reports the median or the stated single measurement for its experiment. The detection and HRNet comparisons change both the execution device and the inference graph.

| Stage | Baseline | Optimized |
|:---:|:---:|:---:|
| Person&nbsp;detection | 442.4&nbsp;ms | **12.8&nbsp;ms** |
| Pose&nbsp;verification | 956.7&nbsp;ms | **21.0&nbsp;ms** |
| Precision&nbsp;pose | 308.6&nbsp;ms | **266.6&nbsp;ms** |
| 3D&nbsp;inference | 223.25&nbsp;ms | **55.64&nbsp;ms** |
| Speech&nbsp;recognition | 2.32&nbsp;s | **1.85&nbsp;s** |
| Language&nbsp;model | 186.16&nbsp;s | **5.97&nbsp;s** |
| Speech&nbsp;synthesis | 381.75&nbsp;ms | **225.78&nbsp;ms** |

**Vision and movement**

- **Person detection.** On eight COCO8-pose images, the public YOLOX-Tiny CPU path and the W8A8 HTP path each detected 14 of 21 people with zero false positives.
- **Pose verification.** Given ground-truth person boxes, HRNet-W32 scored 93.27% PCK@0.1 with the public FP32 CPU graph and 92.79% with the W8A16 HTP graph. Weight equivalence was unverified.
- **Precision pose.** Running RTMPose-L and HRNet in parallel with four CPU threads replaced serial execution with three. Across two runs of 42 push-up timestamps, p95 latency fell from 384.0 to 359.6 ms. Joint coordinates and rep events matched. A calibrated INT8 RTMPose-L candidate ran faster, but PCK dropped from 88.79% to 42.24% on four validation images, so precision mode uses FP32.
- **Rep scoring.** The state machine takes only a joint angle and its timestamp. One update took **0.99 µs for squats** and **0.95 µs for push-ups**. Across two recorded squat sets, valid angle updates arrived at 2.44 and 3.15 Hz respectively.
- **3D inference.** The InstantHMR CPU graph was compared with a W8A16 HTP backbone and a selectively quantized INT8 CPU head on 13 shared crops, excluding the MHR body stage. Head latency alone fell from 80.32 to 36.85 ms.
- **3D rendering.** Reusing the mesh and rasterizing on Adreno with OpenGL ES took **27.84 ms** through JPEG return across 25 saved mesh frames (p95 28.77 ms).

**Speech and language**

- **Speech recognition.** Whisper base.en and its Q5_1 variant each had a 3.60% word error rate on seven English WAV files tested twice.
- **Language model.** With 96 input tokens and 16 generated tokens, Qwen3.5-2B generation speed rose from 0.33 to 6.37 tokens/s. BF16 ran once and Q5_K_M ran three times.
- **Speech synthesis.** The original Piper Ryan voice and its quantized counterpart synthesized three coaching sentences. Timing includes writing the WAV file.

[Per-model results (CSV)](submission/quantization-results/summary.csv) · [Benchmark inputs and methods](submission/quantization-results/methods.txt)

**Time to the first spoken response.** Shortening Whisper’s input context for brief utterances reduced transcription time from 4.96 to 1.39 s on the same five WAV files. All ten paired transcripts matched. For voice coaching, keeping only the latest question and answer reduced the time from key release to first audio from 20.27 to 8.07 s. Precomputing the shared prompt while idle brought it down to **2.84 s**. Each condition used the same question once. The final condition used 8.61 s of preparation before the question. [Voice optimization measurements](docs/optimization-evidence.md)

**Full-set replay.** The coach processes observations during rest and releases the vision model before loading the mesh model to reduce memory overlap. Generating replays for seven completed sets took 41.12–153.95 s, with a median of **61.88 s**. All seven used monocular body estimates. [Per-set frame counts and timings](reproduction/reference-summary.json)

## Run and verify

A fresh board needs the offline deployment bundle, which supplies the weights, QNN contexts and libraries, ARM64 container image, and voice runtime. This repository contains the application source, model specifications, setup scripts, benchmarks, and demo video. Install the project at `/home/ubuntu/final_project` on the board. [Setup, wiring and calibration manual](docs/board-manual.md) · [Model sources](exercise-agent-rubikpi/payload/THIRD_PARTY.md)

On a deployed board, start a session from the repository root.

```bash
bash exercise-agent-rubikpi/local/session.sh start
```

Open `http://<board-IP>:8090` in a browser and choose an exercise. To end the session, run the same script with `stop`.

To verify rep counting without cameras, run this from the repository root.

```bash
python3 reproduction/check_counts.py
```
