# Person 1 verification record

## Scope

The two files supplied in the original documentation folder were team work divisions. The earlier plan calls 450 images a recommendation. The optimized plan specifies 300 and assigns evaluation to Person 1. This delivery follows the explicit 300-image brief and optimized plan. There was no separate professor rubric in that folder. The original PDFs remain outside the delivery archives.

## Dataset checks

The [saved audit](../results/validation.json) records the measured results. The dataset was generated with Python 3.13.7 on Windows using seed 20261226. All 300 source IDs, clean signal sequences, decoded images and PNG file hashes were unique. All paths, split assignments and manifest fields matched the seeded plan. Each image opened as RGB at 384 × 384, contained no ancillary metadata and matched a new scatter-only rendering. No symbol centers fell outside the axes.

| Nominal dB | Measured dB | Noise power | I/Q correlation | Train / validation / test |
|---:|---:|---:|---:|---:|
| 6 | 5.9952 | 0.251623 | 0.00939 | 42 / 9 / 9 |
| 9 | 9.0208 | 0.124965 | 0.00103 | 42 / 9 / 9 |
| 12 | 12.0728 | 0.062179 | 0.01017 | 42 / 9 / 9 |
| 15 | 14.9628 | 0.031890 | 0.00241 | 42 / 9 / 9 |
| 18 | 18.0259 | 0.015742 | 0.00706 | 42 / 9 / 9 |

For each level, the audit pools 15,360 symbols across 60 images. Empirical SNR differed from target by at most 0.0728 dB (threshold 0.25). For standardized noise on each axis, absolute mean was below 0.04 and variance differed from one by less than 0.06. Absolute I/Q and lag-one correlations were below 0.04. These are finite-sample sanity checks. The independent normal draws and variance scaling are specified in the generator.

The [training comparison](../examples/constellations.png) was inspected across all 15 class and SNR combinations. No visible labels, axes, overlays or style changes appeared in the image panels. BPSK remained bimodal. QPSK had four groups. The 16-QAM grid became progressively more distinct as noise decreased. The sheet's labels are external annotations.

An independent run into an empty destination matched all 305 generated and audited files byte for byte. The sorted RGB SHA-256 was `72cf4d528a3a6f88f38fee3746ecea1adae3dd691cc2fa6fa4df28ebd1582e57`.

## Software checks

Eight automated tests passed with `python -m unittest discover -s tests -v`. They cover dataset replay, expected noise scaling, overwrite protection, schema and ID coverage, invalid responses, fixture arithmetic, all-invalid output and a temporary full-size end-to-end comparison. The nine-row demo uses invented responses on training IDs and a reversed row order. Its first confusion matrix is checked against hand-computed counts. The second run exercises the same scoring code. Real model performance remains pending.

## Next steps

Person 2 supplies both test CSV files with the agreed raw text, plus the model and decoding settings. Person 1 can then run the commands in the [README](../README.md), review invalid outputs and paired errors, and update the report with measured results and limitations. Keep the test set out of checkpoint and prompt selection.
