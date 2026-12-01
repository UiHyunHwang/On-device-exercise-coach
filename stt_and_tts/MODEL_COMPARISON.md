# STT model comparison (RUBIK Pi 3)

Date: 2026-11-25

All new measurements used the same four retained 16 kHz mono WAV files (34
reference words), Cortex-A78 CPU affinity 6-7, and at most two of the board's
eight logical CPUs. Model loading is excluded from interaction latency.

## CPU-compliant candidates

| Candidate | Stateful online | Threads | Peak board CPU | Key-up finalization | First partial* | RAM | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whisper base.en-q5, ctx 192 | No | 2 | 25% | 448 ms avg | none | 108 MB | 0 semantic |
| Zipformer English 20M | Yes | 1 | 12.5% | 38 ms avg | 0.6-2.0 s | 105 MB | 15/34 |
| Zipformer English 2023-06-26 | Yes | 1 | 12.5% | 77 ms avg | 0.6 s | 162 MB | 3/34 after `Rubik Pi` bias |
| X-ASR 160 ms INT8 | Yes | 1 | 12.5% | 199 ms avg | 0.6 s | 307 MB | 0/34 |
| **X-ASR 480 ms INT8** | **Yes** | **1** | **12.5%** | **119 ms avg** | **1.0 s** | **304 MB** | **0/34** |
| X-ASR 960 ms INT8 | Yes | 1 | 12.5% | about 170 ms** | 1.0 s | about 304 MB | 0/34** |
| X-ASR 1920 ms INT8 | Yes | 1 | 12.5% | about 150 ms** | 2.0 s | about 304 MB | 0/34** |

\* Audio position at which the first non-empty partial appeared on the `quick`
sample. It is not key-up latency.

\** These variants required 1.6 seconds of synthetic zero padding to flush the
last word. Padding is computed immediately and is not a real-time sleep. Neither
beat the 480 ms model in this workload.

Whisper says `7.30` where the reference says `seven thirty`; the mechanical WER
counter reports two token errors, but the meaning is identical, so it is counted
as semantically correct above.

## Previously measured but over the CPU limit

| Candidate | Key-up STT | Peak board CPU | Result |
|---|---:|---:|---|
| Whisper base.en, full context, 8 threads | 3426 ms | up to 100% | Baseline only |
| Tuned Whisper base.en-q5, 4 A78 threads | 312 ms median | 50% | Fast and accurate, but violates the 30% requirement |

## Architecture choices

### Pure X-ASR 480 ms

- Best measured balance for this push-to-talk interaction.
- Audio is decoded continuously while SPACE is held; key-up only flushes right
  context and retrieves the final text.
- One inference thread gives a 12.5% theoretical peak and about 1.8% average
  whole-board CPU over real-time audio in this suite.
- Accurate on all retained samples, adds punctuation, and needs no network.
- Costs about 304 MB resident RAM and produces its first partial later than the
  160 ms variant.

### Pure X-ASR 160 ms

- Partial text begins about 0.4 seconds sooner than X-ASR 480 ms.
- Also accurate on all retained samples.
- Uses roughly twice the inference work and takes about 80 ms longer to finalize
  after key-up on this ARM board.
- Prefer only when live partial captions matter more than release-to-response.

### Pure Whisper base.en-q5

- Best-established English accuracy of the tested local models, with prompt
  support and only about 108 MB RAM.
- It is not stateful streaming: it must process the utterance after key-up.
- Rolling snapshots re-run overlapping audio and can leave an in-flight request
  at key-up, so they waste CPU without guaranteeing lower final latency.

### X-ASR 480 ms plus Whisper fallback

- Uses X-ASR for the normal 119 ms path and can run Whisper when the online result
  is empty or explicitly judged uncertain.
- Highest robustness option, but RAM rises to roughly 412 MB and a fallback adds
  about 430-460 ms.
- Confidence scores are not calibrated probabilities; a fixed threshold can
  trigger unnecessary fallbacks. A user-selectable or carefully evaluated rule
  is safer than assuming one threshold is universally correct.

## Recommendation

Use **pure X-ASR 480 ms, INT8, one thread** if release-to-TTS speed is the main
goal. Use **X-ASR 480 ms + Whisper fallback** if recognition reliability on new,
noisy microphone data is worth occasional half-second responses. Keep the saved
Whisper baseline for regression testing either way.

Raw results are stored in:

- `.runtime/benchmark/results-online-models-tail800.json`
- `.runtime/benchmark/results-online-long-chunks-tail800.json`
- `.runtime/benchmark/results-whisper-cpu30-final.json`
