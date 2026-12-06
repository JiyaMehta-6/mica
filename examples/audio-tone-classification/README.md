# Audio Tone Classification Example

A raw-audio pipeline: synthetic tone bursts are windowed, transformed to the
frequency domain, reduced to band energies and classified by a nearest-centroid
model. It demonstrates the preprocessing and evaluation chain, not a speech
system.

## Pipeline

```text
make_tone_clips (0.25 s at 4 kHz, 3 classes, 180 clips)
  -> Hann window
  -> rFFT, keep 0-2 kHz
  -> 32 log-spaced magnitude-band energies
  -> log1p
  -> standardise using training statistics
  -> nearest class centroid
  -> accuracy, macro F1, confusion matrix
```

The classifier is deliberately simple so every step is inspectable. The split is
stratified by `train_test_split_arrays` with a fixed seed.

## Run

```bash
python examples/audio-tone-classification/run.py
```

Writes `results.json` next to the script. Runtime is under a second.

## Result

Measured 2026-12-06, desktop, Python 3.14.7.

| Metric | Value |
|---|---:|
| Clips | 180 (135 train / 45 test) |
| Clip length | 1,000 samples |
| Features | 32 log band energies |
| Accuracy | 1.000 |
| Macro F1 | 1.000 |

Confusion matrix (rows = true, columns = predicted):

```text
            low  mid  high
low          14    0     0
mid           0   15     0
high          0    0    16
```

## What this shows

- The synthetic low/mid/high classes separate cleanly in log band energy after
  standardisation, and the preprocessing plus metric code is consistent.

## What this does not show

- **The classes are synthetic tones**, not speech, music or environmental audio.
  There is no noise robustness, reverberation, streaming or real-microphone test.
- Perfect accuracy reflects well-separated synthetic frequencies. It is not an
  audio benchmark.
- No quantisation, microcontroller deployment or latency/energy measurement.
- Desktop only.
