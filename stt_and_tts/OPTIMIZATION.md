# Push-to-talk latency optimization

All measurements below used WAV files already stored on the RUBIK Pi. No new
user recording was required during optimization.

## Preserved baseline

The pre-optimization source and last runtime artifacts are stored in
`baselines/ptt-base-20261125.tar.gz`. It is also runnable with:

```bash
./stt_and_tts/run.sh ptt --profile base
```

Measured real-device baseline for `I'm fine thank you and you`:

| Stage | Time |
|---|---:|
| Audio finalization | 6.2 ms |
| STT (`base.en`, full context, 8 threads) | 3426.2 ms |
| TTS file generation | 1158.3 ms |
| Stop to playback launch | 4593.0 ms |

## Selected fast profile

- Quantized `base.en-q5_1` model
- Resident Whisper server; model loading is outside the interaction path
- Four inference threads pinned to Cortex-A78 cores 4-7
- Explicit ARMv8.2 FP16 and dot-product build
- Dynamic audio context, minimum 256 and scaled with utterance duration
- Greedy `best_of=1`, no fallback decoding, fixed English language
- Input is captured directly as 16 kHz mono PCM, so no resampling is needed
- Edge TTS MP3 chunks are decoded and sent to PipeWire as they arrive

Measured on the same real microphone WAV:

| Stage | Time |
|---|---:|
| STT | 348.8 ms |
| TTS first audio chunk | 615.0 ms |
| Estimated stop to first TTS audio | 963.8 ms |

The transcript stayed exactly `I'm fine thank you and you`.

Ten consecutive STT runs on the same microphone WAV had a 312.3 ms median and
a 354.4 ms maximum; all ten transcripts matched exactly.

## Rejected alternatives

| Candidate | Result |
|---|---|
| `tiny.en-q5_1`, full context | About 1.5 s; slower than tuned base-q5 |
| `tiny.en-q5_1`, reduced context | Repeated/hallucinated phrases; rejected |
| 5-8 threads | A55 cores join the workload and synchronization makes inference slower |
| A55 cores 0-3 | 1.6-2.5 s on the suite versus 0.44 s on A78 cores |

Benchmark JSON files and the four-WAV suite are retained under
`.runtime/benchmark/`.
