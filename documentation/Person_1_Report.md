# RF signal classification with a fine-tuned VLM

## Dataset methodology

The study asks whether adapting a vision-language model improves recognition of three digital modulation schemes from IQ scatter plots. We generated 300 synthetic examples, 100 each for binary phase-shift keying (BPSK), quadrature phase-shift keying (QPSK) and 16-state quadrature amplitude modulation (16-QAM). Each image represents a distinct sequence of 256 independently sampled, equiprobable symbols. With 16-QAM, this gives 16 observations per ideal point on average.

## Signal generation

NumPy generated separate symbol and noise streams for each signal using seed 20261226 and the signal index. BPSK used real points ±1. QPSK used all sign combinations of (±1 ± j)/√2. For square 16-QAM, each component took values in {−3, −1, 1, 3}/√10. Each constellation has unit expected symbol energy. We retained natural variation in the energy of individual sequences.

For target SNR s in dB, each complex sample was x + n, where x is a clean symbol and n has independent, zero-mean Gaussian components of variance 10^(−s/10)/2. The five levels from 6 to 18 dB in 3 dB steps span diffuse to compact clusters. Every class used the same channel conditions.

## Image representation

Matplotlib rendered a single 384 × 384 RGB PNG per sequence with equal scales from −2.5 to 2.5 on both axes. The renderer fixed marker size, color, opacity and background and hid axes, titles and text. Randomized assignment to anonymous filenames removed ordering cues. The visual input retains cluster geometry but discards temporal order.

## Dataset distribution

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| BPSK | 70 | 15 | 15 | 100 |
| QPSK | 70 | 15 | 15 | 100 |
| 16-QAM | 70 | 15 | 15 | 100 |
| Total | 210 | 45 | 45 | 300 |

Each class at each SNR contributes 14 training, three validation and three test examples. Each source contributes exactly one image. Only training records include a supervised target in the model manifest. The metadata table retains the ground truth for scoring.

## Quality assurance

All 300 files decoded successfully and matched their expected dimensions, paths, split assignments and pixel-level reconstructions. The audit found 300 distinct source IDs, clean sequences, file hashes and decoded images. All 76,800 sampled points fell within the plot limits. Repeating generation in a fresh directory reproduced all 300 PNGs byte for byte.

Pooled empirical SNRs were 6.00, 9.02, 12.07, 14.96 and 18.03 dB, respectively. The largest absolute I/Q noise correlation was 0.01017. Checks of component means, variances and lag-one correlations passed. Visual review of one training image per class and SNR found consistent formatting without visible labels. At 6 dB, adjacent 16-QAM clusters overlapped substantially.

## Evaluation methodology

The pretrained zero-shot model and the validation-selected fine-tuned model will receive the same 45 held-out images and fixed instruction under matched inference settings. The evaluator matches predictions to metadata by sample ID and rejects missing, duplicate or unexpected IDs. A response must equal one allowed class after trimming surrounding whitespace and ignoring case, and agree with the submitted label. Other responses count as errors in an additional confusion-matrix column.

We will report accuracy and the unweighted means of precision, recall and F1 across the three true classes. Undefined ratios are set to zero. Class-specific scores, paired predictions, confusion matrices and selected examples will distinguish visual confusions from invalid text outputs. SNR-specific accuracy is descriptive because each level contains only nine test images.

## Limitations

The simulation assumes synchronized symbol-rate samples and additive white Gaussian noise. It omits fading, hardware distortion, carrier offsets and real acquisition conditions. The three-class task has no unknown-signal category. Performance on this small, balanced synthetic distribution cannot establish field reliability. A larger independent evaluation using measured captures grouped by recording session would test generalization.

## Evaluation status

Pending both prediction files. The synthetic software fixtures provide no evidence of model performance.
