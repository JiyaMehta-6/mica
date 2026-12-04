# MFCC from Scratch

## Objective

Implement MFCC extraction from explicit frame, FFT, mel-filterbank, log and DCT
steps, then validate the implementation against a direct DFT and an explicit
cosine-sum DCT. A nearest-centroid check confirms that the features separate the
three synthetic tone classes.

## Background

An MFCC front end turns a waveform into a small time-frequency description:

1. split the signal into overlapping frames,
2. multiply each frame by a window,
3. take the power spectrum,
4. integrate the spectrum with triangular filters spaced on the mel scale,
5. take the logarithm of each band energy,
6. apply a DCT-II and keep the low-order coefficients.

The mel scale is used because pitch perception is roughly logarithmic. The DCT
decorrelates the log-band energies and concentrates information in the first
coefficients. This implementation uses the HTK mel formula,
`mel = 2595 · log10(1 + f/700)`, unit-peak triangular filters and an orthonormal
DCT-II. No liftering, delta features or cepstral mean normalisation is applied;
those are separate pipeline choices and are documented as absent.

## Method

| Item | Value |
|---|---|
| Data | Committed `tone-clips`, 24 clips, 3 classes × 8 |
| Sample rate | 4,000 Hz |
| Clip length | 1,000 samples (250 ms) |
| Frame / hop | 256 / 128 samples (64 ms / 32 ms) |
| FFT size | 256 |
| Mel filters | 26, 0–2,000 Hz |
| MFCC coefficients | 13 |
| Final frame | zero-padded (`pad_end`) |
| Validation | direct complex DFT and explicit cosine-sum DCT |
| Seed | 2026 |

The vectorised path uses `numpy.fft.rfft`, a matrix mel bank and a matrix DCT.
The direct path recomputes the spectrum with an explicit `exp(-2πi kn/N)` basis
and the DCT with an explicit cosine sum. Both use the same framing and the same
mel band geometry; the comparison therefore validates the transforms, not a
second definition of the mel scale. The filter matrices themselves are compared
separately.

## How to run

```bash
python -m mica run input-preprocessing --experiment mfcc-from-scratch
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and `results/figures/mfcc-heatmap.png`.

## Results

Measured 2026-12-04, run `20261204T105636Z-397ced9e`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Check | Max absolute difference |
|---|---:|
| FFT vs direct DFT power spectrum | 1.36e-12 |
| Matrix DCT vs cosine-sum DCT | 0.0 |
| Library mel filters vs direct filters | 0.0 |
| Full vectorised MFCC vs direct MFCC | 3.59e-13 |

Each clip produces **7 frames × 13 coefficients = 91 values**. The validation
threshold of 1e-9 passes.

Nearest-centroid classification on the mean MFCC over time:

| Metric | Value |
|---|---:|
| Accuracy | 1.000 (24/24) |
| Mean within-class distance to centroid | 0.688 |
| Minimum between-class centroid distance | 15.59 |
| Separation ratio (between / within) | 22.64 |

Observations:

- **The FFT and DCT implementations agree with direct transforms to machine
  precision.** The residual 1e-12 in the FFT comparison is expected from
  different summation orders, not an algorithmic difference.
- **The direct validation shares the mel geometry.** It is not an independent
  MFCC library. What it does establish is that the transform code and matrix
  construction are correct for this band layout; it does not establish that the
  band layout matches a particular speech front end.
- **Seven frames cover a 250 ms clip.** With a 128-sample hop there are six
  complete frames plus one zero-padded final frame. That final frame is mostly
  padding and should not be treated as a full-energy observation in later
  statistics.
- **The classes separate by a wide margin on this probe.** The smallest
  between-class centroid distance is 22.6× the mean within-class scatter. The
  tones are well separated by construction; this is a sanity check, not evidence
  of speech recognition performance.
- **The first coefficient is the DC term.** It carries overall log energy and is
  usually the largest coefficient; the heatmap shows this immediately.

## Limitations

- **Synthetic tones only.** Three tone classes with noise and fades are not
  speech, music or environmental audio. No real corpus was used.
- The mel band geometry and window are one valid choice, not the only one.
  Librosa, Kaldi, HTK and CMSIS-DSP differ in area normalisation, mel formula,
  window periodicity and DCT scaling; coefficients are not interchangeable
  without matching all of them.
- No pre-emphasis, cepstral mean/variance normalisation, delta or delta-delta
  features, or liftering. A production front end usually adds several of these.
- The implementation is float64 on a desktop. A fixed-point MFCC has separate
  scaling, saturation and rounding decisions and is not measured here.
- Nearest-centroid on mean MFCC is a weak classifier chosen to check feature
  separation. It is not compared with a trained acoustic model.
- The 4 kHz sample rate gives a 2 kHz band. Speech front ends commonly use
  8–16 kHz and more mel filters.

## References

1. Davis and Mermelstein, *Comparison of Parametric Representations for
   Monosyllabic Word Recognition*, IEEE TASSP 1980 (MFCC).
2. Huang et al., *Spoken Language Processing*, chapters on mel-scale cepstral
   features.
3. Young et al., *HTK Book*, mel filterbank and MFCC configuration.
4. MICA [`src/mica/preprocessing.py`](../../../src/mica/preprocessing.py)
   (framing, mel bank, DCT and MFCC).
5. MICA [`shared/synthetic-data`](../../../shared/synthetic-data/) (tone
   generator and manifest).
