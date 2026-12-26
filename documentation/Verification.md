# Person 1 compliance checklist and verification record

**Decision on 27 December 2026.** The dataset is ready to submit and the evaluation software is ready to run. The evaluation and report still require real predictions, an error review and final results. The current package is a Person 1 handoff. The group must also demonstrate the working application.

The controlling source is the professor’s *RF Signal Classification with a Fine-Tuned VLM* (`RF_VLM_Classification.pdf`, pp. 1–2, sections 1–8). The optimized division assigns dataset preparation and evaluation to Person 1. The percentages below are group assessment weights, not grades awarded. The original brief and role plans are external references and are excluded from the ZIPs.

## Grading checklist

| Criterion | Weight | Evidence and remaining work |
|---|---:|---|
| Dataset and image preparation | 20% | **Ready.** Task 1 checks below passed. |
| Pretrained baseline | 10% | **Partial.** Fixed prompt, 45-ID template and scoring code are ready. Person 2 must save real zero-shot responses before adaptation. Person 1 must report accuracy, macro F1 and the matrix or class scores. |
| VLM fine-tuning | 25% | **Person 2.** The training interface is ready. The group still needs a run on one pretrained model with LoRA or QLoRA where supported, validation monitoring, settings and compute limits, training and inference code, and saved adapter or model. |
| Evaluation and report | 20% | **Partial.** Methods, limitations and tested scoring pipeline are ready. Both real prediction sets, measured comparison, example review and error analysis remain outstanding. |
| Web application | 25% | **Person 3.** The app sample is available. The group must demonstrate live fine-tuned inference, include source and setup instructions, and provide screenshots or a short demo. |

### Dataset and scope • sections 1–4, 6 and 8

- [x] Exactly BPSK, QPSK and 16-QAM with 100 images each. The professor allows approximately 300–500 total. Neither 450 images nor TorchSig is mandatory. NumPy is listed under the suggested tools.
- [x] One representation throughout. The [generator](../scripts/generate_dataset.py) draws synthetic IQ, adds noise and uses a common scatter renderer. The [comparison sheet](../examples/constellations.png) contains only training examples with external annotations.
- [x] Labels and source assignments are recorded in the [metadata](../metadata/metadata.csv). No correct class name is printed on an input. The [README](../README.md) documents counts, commands, design choices and reproduction.
- [x] All three splits are fixed. Each class has 70 training, 15 validation and 15 test images. Each source appears exactly once. The 70/15/15 ratio is the team choice and matches the brief’s example.
- [x] The [manifest](../metadata/dataset_manifest.jsonl) provides an image path and the same short instruction for every ID. Only the 210 training records contain a target. The [Colab handoff](Person_2_Colab.md) loads the RGB image and supplies that target as the supervised answer.

### Baseline, adaptation and evidence • Tasks 2–3, sections 5, 7 and 8

- [x] The fixed prompt appears in the manifest, README and [report](Person_1_Report.md). The [export helper](Person_2_Colab.ipynb) preserves each raw response and maps unusable replies to `INVALID`.
- [x] The [evaluator](../scripts/evaluate_models.py) checks both ID sets, scores against the metadata, retains invalid responses as errors and generates paired outcomes, class metrics, confusion matrices and representative examples. The test fixture checks software behavior only.
- [ ] Obtain `baseline.csv` and `finetuned.csv` from Person 2. Confirm the same pretrained model revision, test IDs, prompt, image processing and decoding settings. Verify the zero-shot pass preceded training, results were sealed during development, and only training and validation informed model choices. ID checks cannot verify training history.
- [ ] Run the [evaluation commands](../README.md) after the final adapter is frozen. Include both accuracy and macro F1 values, confusion matrices and a few correct and incorrect cases from `evaluation.md` in the group report. Preserve the raw files and settings.
- [ ] Use `paired.csv` and the response logs to discuss recurring errors, corrections and regressions. Distinguish wrong classes from output-format failures. Describe observable patterns and avoid treating generated explanations as verified technical evidence. Report any empty category honestly. Retain the simulation and sample-size limitations.

### App handoff • Task 4 and section 7

- [x] [sample_029.png](../dataset/train/sample_029.png) is a 384 × 384 RGB training image (16-QAM at 18 dB). Supply only the PNG to the interface. Its known class is for checking the demo, never for replacing the model’s response.
- [ ] Person 3 must show at least one single-image upload and button-triggered prediction in a working app with the saved fine-tuned model. Show the actual class and any explanation returned. Handle invalid images and inference failures. A local app is acceptable. A notebook alone is insufficient.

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

Ten automated tests passed with `python -m unittest discover -s tests -v`. They cover dataset replay, expected noise scaling, overwrite protection, schema and ID coverage, invalid responses, fixture arithmetic, all-invalid output, representative gallery selection, paired outcome counts and a temporary full-size end-to-end comparison. The nine-row demo uses invented responses on training IDs and a reversed row order. Its first confusion matrix is checked against hand-computed counts. The second run exercises the same scoring code. Real model performance remains pending.

## Audit changes

The earlier notes relied on the team plans. This review checked the professor’s brief directly. We kept the dataset, split, prompt and scoring rule unchanged. The handoff now specifies the live demo sample, test-only protocol, model settings and compute record. The report and guide clarify the limits of generated explanations. The evaluator now records paired changes and samples different confusion-matrix cells before repeating a pair. This reduces the risk of a gallery dominated by whichever examples happened to come first.
