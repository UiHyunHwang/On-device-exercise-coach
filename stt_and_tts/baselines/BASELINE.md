# Push-to-talk baseline

Saved: 2026-11-25 UTC

This baseline preserves the first browser push-to-talk implementation before
latency optimization. The complete source and last runtime artifacts are in
`ptt-base-20261125.tar.gz`.

## Runtime configuration

- Model: `ggml-base.en.bin` (unquantized English Whisper base)
- Threads: 8
- Audio context: default/full
- Model lifecycle: resident `whisper-server`
- TTS: Edge `en-US-JennyNeural`

## Measured hardware result

Last utterance: `I'm fine thank you and you`

- Recording: 2.608 s
- Audio finalization: 6.2 ms
- STT: 3426.2 ms
- TTS generation: 1158.3 ms
- Stop received to playback launch: 4593.0 ms

An earlier utterance in the same run measured 2855.2 ms STT and 1258.2 ms
TTS. The baseline implementation remains selectable as the `base` profile in
the optimized program.
